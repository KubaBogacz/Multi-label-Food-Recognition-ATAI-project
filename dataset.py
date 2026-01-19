"""Dataset class for ISIA Food200 multi-label classification"""
import os
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms
import config


class ISIAFoodDataset(Dataset):
    """ISIA Food200 Dataset with multi-label ingredient classification"""
    
    def __init__(self, split='train', transform=None):
        """
        Args:
            split (str): 'train', 'val', or 'test'
            transform: Optional transform to be applied on images
        """
        self.split = split
        self.images_dir = config.IMAGES_DIR
        self.transform = transform
        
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
        
        self.class_ingredients = self._load_class_ingredients()
        self.class_names = self._load_class_names()
        self.ingredient_names = self._load_ingredient_names()
        
        print(f"Loaded {len(self.data)} images for {split} split")
    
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
            transforms.Resize(256), # Resize slightly larger then crop
            transforms.CenterCrop(config.IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])


def get_dataloader(split='train', batch_size=None, shuffle=None):
    """Get DataLoader for specified split"""
    if batch_size is None:
        batch_size = config.BATCH_SIZE
    
    if shuffle is None:
        shuffle = (split == 'train')
    
    dataset = ISIAFoodDataset(
        split=split,
        transform=get_transforms(split)
    )
    
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=config.NUM_WORKERS,
        pin_memory=True
    )
    
    return dataloader
