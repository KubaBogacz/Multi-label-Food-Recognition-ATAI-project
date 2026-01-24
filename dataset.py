"""Dataset class for ISIA Food200 multi-label classification"""
import os
import random
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
import config


class ISIAFoodDataset(Dataset):
    """ISIA Food200 Dataset with multi-label ingredient classification"""
    
    def __init__(self, split='train', transform=None, allergen_augment=False):
        """
        Args:
            split (str): 'train', 'val', or 'test'
            transform: Optional transform to be applied on images
            allergen_augment: Whether to apply extra augmentations to allergen images
        """
        self.split = split
        self.images_dir = config.IMAGES_DIR
        self.transform = transform
        self.allergen_augment = allergen_augment and (split == 'train')
        
        # Load data paths and labels
        if split == 'train':
            data_file = config.TRAIN_FILE
        elif split == 'val':
            data_file = config.VAL_FILE
        else:
            data_file = config.TEST_FILE
        
        # Load image paths and class labels
        self.data = []
        with open(data_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 2:
                    img_path, class_id = parts
                    self.data.append((img_path, int(class_id)))
        self.data = self._apply_split_limit(self.data, split)
        
        self.class_ingredients = self._load_class_ingredients()
        self.class_names = self._load_class_names()
        self.ingredient_names = self._load_ingredient_names()
        
        # Precompute which classes contain critical allergens
        self._precompute_allergen_classes()
        
        print(f"Loaded {len(self.data)} images for {split} split")
        if self.allergen_augment:
            print(f"  → Allergen augmentation ENABLED for {len(self.allergen_class_ids)} allergen-containing classes")

    def _apply_split_limit(self, entries, split):
        """Optionally limit how many samples are loaded for a split"""
        limit_attr = f"{split.upper()}_SAMPLE_LIMIT"
        limit = getattr(config, limit_attr, None)
        if limit is None:
            return entries

        limited = entries[:limit]
        print(f"  → {split} split limited to {len(limited)} / {len(entries)} samples")
        return limited
    
    def _load_class_ingredients(self):
        """Load multi-label ingredient annotations for each food class"""
        class_ingredients = {}
        with open(config.CLASS_INGREDIENT, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) > 1:
                    class_name = parts[0]
                    # Convert ingredient labels from strings to integers
                    ingredients = [int(x) for x in parts[1:]]
                    class_ingredients[class_name] = np.array(ingredients, dtype=np.float32)
        return class_ingredients
    
    def _load_class_names(self):
        """Load class ID to name mapping"""
        class_names = {}
        with open(config.CLASS_LIST, 'r') as f:
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) == 2:
                    name, class_id = parts
                    class_names[int(class_id)] = name
        return class_names
    
    def _load_ingredient_names(self):
        """Load ingredient ID to name mapping"""
        ingredient_names = {}
        with open(config.INGREDIENT_LIST, 'r') as f:
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) == 2:
                    ing_id, name = parts
                    ingredient_names[int(ing_id)] = name
        return ingredient_names
    
    def _precompute_allergen_classes(self):
        """Precompute which food classes contain critical allergens"""
        self.allergen_class_ids = set()
        critical_ids = set(config.CRITICAL_ALLERGEN_IDS.keys()) if hasattr(config, 'CRITICAL_ALLERGEN_IDS') else set()
        
        if not critical_ids:
            return
            
        for class_name, ingredients in self.class_ingredients.items():
            # Check if any critical allergen is present (ingredient label = 1)
            for allergen_id in critical_ids:
                if allergen_id < len(ingredients) and ingredients[allergen_id] == 1:
                    # Find the class ID for this class name
                    for cid, cname in self.class_names.items():
                        if cname == class_name:
                            self.allergen_class_ids.add(cid)
                            break
                    break
    
    def _apply_allergen_augmentation(self, image):
        """Apply aggressive augmentations to allergen-containing images
        
        Simulates "kitchen stress tests":
        - Gaussian blur (out-of-focus photos)
        - Brightness/contrast shifts (bad lighting)
        """
        # Only apply extra augmentations with some probability
        if random.random() > config.ALLERGEN_AUG_EXTRA_PROB:
            return image
        
        # Random Gaussian blur (simulates out-of-focus)
        if random.random() < config.ALLERGEN_AUG_BLUR_PROBABILITY:
            blur_radius = random.uniform(*config.ALLERGEN_AUG_BLUR_RADIUS)
            image = image.filter(ImageFilter.GaussianBlur(radius=blur_radius))
        
        # Random brightness adjustment (simulates bad lighting)
        brightness_factor = random.uniform(*config.ALLERGEN_AUG_BRIGHTNESS_RANGE)
        image = TF.adjust_brightness(image, brightness_factor)
        
        # Random contrast adjustment
        contrast_factor = random.uniform(*config.ALLERGEN_AUG_CONTRAST_RANGE)
        image = TF.adjust_contrast(image, contrast_factor)
        
        return image
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        img_path, class_id = self.data[idx]
        
        # Load image with error handling for corrupted files
        full_path = os.path.join(self.images_dir, img_path)
        try:
            from PIL import ImageFile
            ImageFile.LOAD_TRUNCATED_IMAGES = True
            image = Image.open(full_path).convert('RGB')
        except Exception as e:
            print(f"Warning: Failed to load image {img_path}: {e}")
            # Return a black image as fallback
            image = Image.new('RGB', (224, 224), color=(0, 0, 0))
        
        # Apply allergen-specific augmentations BEFORE standard transforms
        # This is done on PIL image before ToTensor()
        if self.allergen_augment and class_id in self.allergen_class_ids:
            image = self._apply_allergen_augmentation(image)
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        
        # Get ingredient labels for this class
        class_name = self.class_names[class_id]
        ingredient_labels = self.class_ingredients[class_name]
        
        return {
            'image': image,
            'class_id': torch.tensor(class_id, dtype=torch.long),
            'ingredient_labels': torch.tensor(ingredient_labels, dtype=torch.float32),
            'image_path': img_path
        }


def get_transforms(split='train'):
    """Get data transforms for training or validation"""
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
    else:
        return transforms.Compose([
            transforms.Resize(256),  # Resize slightly larger then crop
            transforms.CenterCrop(config.IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])


def get_dataloader(split='train', batch_size=None, shuffle=None, allergen_augment=None):
    """Get DataLoader for specified split
    
    Args:
        split: 'train', 'val', or 'test'
        batch_size: Batch size (default from config)
        shuffle: Whether to shuffle data
        allergen_augment: Enable extra augmentations for allergen images (default: True for train)
    """
    if batch_size is None:
        batch_size = config.BATCH_SIZE
    
    if shuffle is None:
        shuffle = (split == 'train')
    
    # Enable allergen augmentation by default for training if config allows
    if allergen_augment is None:
        allergen_augment = (split == 'train') and getattr(config, 'ALLERGEN_AUGMENTATION_ENABLED', False)
    
    dataset = ISIAFoodDataset(
        split=split,
        transform=get_transforms(split),
        allergen_augment=allergen_augment
    )
    
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=config.NUM_WORKERS,
        pin_memory=True
    )
    
    return dataloader
