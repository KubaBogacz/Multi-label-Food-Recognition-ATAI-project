"""Dataset class for recipe image + ingredient labels using processed data."""
import os
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms
import config


class ProcessedRecipeDataset(Dataset):
    """Loads images and multi-hot ingredient labels from processed arrays."""

    def __init__(self, split='train', transform=None, use_pruned=True):
        self.split = split
        self.transform = transform

        # Load ids and labels
        with open(config.PROCESSED_IMAGE_IDS, 'r') as f:
            self.image_ids = [line.strip() for line in f if line.strip()]

        labels_path = config.PROCESSED_LABELS if (use_pruned and os.path.exists(config.PROCESSED_LABELS)) else config.PROCESSED_LABELS_FULL
        self.labels = np.load(labels_path, mmap_mode='r')

        # Ensure ids and labels align in length
        n_ids = len(self.image_ids)
        n_labels = self.labels.shape[0]
        if n_ids != n_labels:
            n = min(n_ids, n_labels)
            print(f"Warning: image_ids ({n_ids}) and labels ({n_labels}) mismatch; truncating to {n}")
            self.image_ids = self.image_ids[:n]
            self.labels = self.labels[:n]
        else:
            n = n_ids

        # Drop entries whose image file is invalid or missing (e.g., names with '?')
        valid_indices = []
        skipped = 0
        for i, image_id in enumerate(self.image_ids[:n]):
            img_path = os.path.join(config.RAW_IMAGES_DIR, f"{image_id}.jpg")
            if "?" in image_id or not os.path.exists(img_path):
                skipped += 1
                continue
            valid_indices.append(i)

        if skipped:
            print(f"Warning: skipped {skipped} entries with invalid/missing image files (e.g., containing '?')")

        # Build deterministic splits from valid indices
        indices = np.array(valid_indices, dtype=int)
        rng = np.random.default_rng(config.SPLIT_SEED)
        rng.shuffle(indices)

        # Use the number of valid items when computing split sizes
        n_valid = len(indices)
        train_cut = int(n_valid * config.TRAIN_RATIO)
        val_cut = train_cut + int(n_valid * config.VAL_RATIO)

        split_map = {
            'train': indices[:train_cut],
            'val': indices[train_cut:val_cut],
            'test': indices[val_cut:]
        }

        if split not in split_map:
            raise ValueError(f"Unknown split {split}. Expected one of train/val/test")

        self.indices = split_map[split]
        print(f"Loaded {len(self.indices)} samples for {split} split (total {n_valid})")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        image_id = self.image_ids[real_idx]
        label_vec = self.labels[real_idx].astype(np.float32)

        img_path = os.path.join(config.RAW_IMAGES_DIR, f"{image_id}.jpg")
        try:
            from PIL import ImageFile
            ImageFile.LOAD_TRUNCATED_IMAGES = True
            image = Image.open(img_path).convert('RGB')
        except Exception as exc:  # Gracefully handle missing/corrupt files
            print(f"Warning: Failed to load image {img_path}: {exc}")
            image = Image.new('RGB', (config.IMAGE_SIZE, config.IMAGE_SIZE), color=(0, 0, 0))

        if self.transform:
            image = self.transform(image)

        return {
            'image': image,
            'ingredient_labels': torch.tensor(label_vec, dtype=torch.float32),
            'image_path': img_path
        }


def get_transforms(split='train'):
    """Data augmentation pipeline for images."""
    if split == 'train':
        return transforms.Compose([
            transforms.RandomResizedCrop(config.IMAGE_SIZE, scale=config.RANDOM_RESIZED_CROP_SCALE),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(config.RANDOM_ROTATION),
            transforms.ColorJitter(
                brightness=config.RANDOM_BRIGHTNESS,
                contrast=config.RANDOM_CONTRAST,
                hue=config.RANDOM_HUE
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(config.IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


def get_dataloader(split='train', batch_size=None, shuffle=None):
    """Return dataloader for processed recipe dataset.

    When `config.USE_WEIGHTED_SAMPLER` is True and split=='train', use a
    WeightedRandomSampler to prioritize samples containing rare ingredients.
    """
    from torch.utils.data import WeightedRandomSampler

    batch_size = batch_size or config.BATCH_SIZE
    if shuffle is None:
        shuffle = (split == 'train')

    dataset = ProcessedRecipeDataset(split=split, transform=get_transforms(split))

    sampler = None
    if split == 'train' and config.USE_WEIGHTED_SAMPLER:
        # Compute class weights using effective number of samples
        labels_subset = dataset.labels[dataset.indices]
        pos_counts = labels_subset.sum(axis=0)
        beta = config.SAMPLER_BETA
        effective_num = 1.0 - np.power(beta, pos_counts)
        class_weights = (1.0 - beta) / np.clip(effective_num, 1e-6, None)

        # Sample weights are mean of class weights present in the sample
        sample_weights = []
        for idx in dataset.indices:
            lw = dataset.labels[idx]
            present = lw > 0
            if present.any():
                w = class_weights[present].mean()
            else:
                w = 1.0
            sample_weights.append(float(w))

        sample_weights = torch.tensor(sample_weights, dtype=torch.double)
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
        shuffle = False  # don't shuffle when using sampler

    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=config.NUM_WORKERS,
        pin_memory=True
    )
