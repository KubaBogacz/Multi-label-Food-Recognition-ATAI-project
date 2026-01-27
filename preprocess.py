"""Data preprocessing utilities and exploratory data analysis"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from collections import Counter
import config


def load_metadata():
    """Load and parse all metadata files"""
    metadata = {}
    
    # Load class list
    classes = {}
    with open(config.CLASS_LIST, 'r') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) == 2:
                name, class_id = parts
                classes[int(class_id)] = name
    metadata['classes'] = classes
    
    # Load ingredient list
    ingredients = {}
    with open(config.INGREDIENT_LIST, 'r') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) == 2:
                ing_id, name = parts
                ingredients[int(ing_id)] = name
    metadata['ingredients'] = ingredients
    
    # Load class-ingredient mapping
    class_ingredients = {}
    with open(config.CLASS_INGREDIENT, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) > 1:
                class_name = parts[0]
                ing_labels = [int(x) for x in parts[1:]]
                class_ingredients[class_name] = ing_labels
    metadata['class_ingredients'] = class_ingredients
    
    # Load split information
    for split in ['train', 'val', 'test']:
        file_map = {
            'train': config.TRAIN_FILE,
            'val': config.VAL_FILE,
            'test': config.TEST_FILE
        }
        split_data = []
        with open(file_map[split], 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 2:
                    img_path, class_id = parts
                    split_data.append({
                        'path': img_path,
                        'class_id': int(class_id),
                        'class_name': classes[int(class_id)]
                    })
        metadata[split] = pd.DataFrame(split_data)
    
    return metadata


def analyze_dataset(metadata):
    """Perform exploratory data analysis"""
    print("="*70)
    print("ISIA Food200 Dataset Analysis")
    print("="*70)
    
    # Basic statistics
    print(f"\nNumber of classes: {len(metadata['classes'])}")
    print(f"Number of ingredients: {len(metadata['ingredients'])}")
    print(f"\nDataset splits:")
    print(f"  Training samples:   {len(metadata['train']):>7}")
    print(f"  Validation samples: {len(metadata['val']):>7}")
    print(f"  Test samples:       {len(metadata['test']):>7}")
    print(f"  Total samples:      {len(metadata['train']) + len(metadata['val']) + len(metadata['test']):>7}")
    
    # Class distribution
    print("\n" + "="*70)
    print("Class Distribution")
    print("="*70)
    
    for split in ['train', 'val', 'test']:
        class_counts = metadata[split]['class_name'].value_counts()
        print(f"\n{split.capitalize()} set:")
        print(f"  Min samples per class: {class_counts.min()}")
        print(f"  Max samples per class: {class_counts.max()}")
        print(f"  Mean samples per class: {class_counts.mean():.2f}")
        print(f"  Std samples per class: {class_counts.std():.2f}")
    
    # Ingredient statistics
    print("\n" + "="*70)
    print("Ingredient Statistics")
    print("="*70)
    print(f"Total unique ingredients in vocabulary: {len(metadata['ingredients'])}")
    
    ingredient_counts = []
    for class_name, ing_labels in metadata['class_ingredients'].items():
        num_ingredients = sum(ing_labels)
        ingredient_counts.append(num_ingredients)
    
    print(f"Average ingredients per food class: {np.mean(ingredient_counts):.2f}")
    print(f"Min ingredients per food class: {np.min(ingredient_counts)}")
    print(f"Max ingredients per food class: {np.max(ingredient_counts)}")
    
    # Most common ingredients
    all_ingredient_ids = []
    for ing_labels in metadata['class_ingredients'].values():
        all_ingredient_ids.extend([i for i, label in enumerate(ing_labels) if label == 1])
    
    ingredient_freq = Counter(all_ingredient_ids)
    print(f"\nTotal unique ingredients used across all classes: {len(ingredient_freq)}")
    print(f"\nTop 10 most common ingredients:")
    for ing_id, count in ingredient_freq.most_common(10):
        ing_name = metadata['ingredients'].get(ing_id, f"Unknown (ID: {ing_id})")
        print(f"  {ing_name}: {count} food classes")
    
    return ingredient_freq


def check_image_integrity(metadata, sample_size=100):
    """Check if images can be loaded properly"""
    print("\n" + "="*70)
    print("Image Integrity Check")
    print("="*70)
    
    errors = []
    image_sizes = []
    
    # Sample images from training set
    sample_paths = metadata['train']['path'].sample(min(sample_size, len(metadata['train'])))
    
    for img_path in sample_paths:
        full_path = os.path.join(config.IMAGES_DIR, img_path)
        try:
            img = Image.open(full_path)
            image_sizes.append(img.size)
            img.close()
        except Exception as e:
            errors.append((img_path, str(e)))
    
    if errors:
        print(f"\nFound {len(errors)} errors:")
        for path, error in errors[:5]:  # Show first 5 errors
            print(f"  {path}: {error}")
    else:
        print(f"\nAll {len(sample_paths)} sampled images loaded successfully!")
    
    # Image size statistics
    if image_sizes:
        widths, heights = zip(*image_sizes)
        print(f"\nImage size statistics:")
        print(f"  Width:  min={min(widths)}, max={max(widths)}, mean={np.mean(widths):.0f}")
        print(f"  Height: min={min(heights)}, max={max(heights)}, mean={np.mean(heights):.0f}")
    else:
        print("\nNo images were successfully loaded, so image size statistics cannot be computed.")
    return len(errors) == 0


def visualize_class_distribution(metadata, save_path=None):
    """Visualize class distribution across splits"""
    if save_path is None:
        import config
        save_path = os.path.join(config.PLOTS_DIR, 'class_distribution.png')
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    
    for idx, split in enumerate(['train', 'val', 'test']):
        class_counts = metadata[split]['class_name'].value_counts().sort_values()
        
        ax = axes[idx]
        ax.barh(range(len(class_counts)), class_counts.values)
        ax.set_xlabel('Number of Images')
        ax.set_title(f'{split.capitalize()} Set Distribution')
        ax.set_ylabel('Food Class')
        ax.set_yticks([])  # Too many classes to show labels
        ax.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\nSaved class distribution plot to: {save_path}")
    plt.close()


def visualize_ingredient_frequency(ingredient_freq, metadata, top_n=30, 
                                   save_path=None):
    """Visualize most common ingredients"""
    if save_path is None:
        import config
        save_path = os.path.join(config.PLOTS_DIR, 'ingredient_frequency.png')
    top_ingredients = ingredient_freq.most_common(top_n)
    
    names = [metadata['ingredients'].get(ing_id, f"Unknown (ID: {ing_id})") for ing_id, _ in top_ingredients]
    counts = [count for _, count in top_ingredients]
    
    plt.figure(figsize=(12, 8))
    plt.barh(range(len(names)), counts)
    plt.yticks(range(len(names)), names)
    plt.xlabel('Number of Food Classes')
    plt.title(f'Top {top_n} Most Common Ingredients')
    plt.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Saved ingredient frequency plot to: {save_path}")
    plt.close()


def main():
    """Run preprocessing and analysis"""
    print("Loading metadata...")
    metadata = load_metadata()
    
    print("\nAnalyzing dataset...")
    ingredient_freq = analyze_dataset(metadata)
    
    print("\nChecking image integrity...")
    check_image_integrity(metadata)
    
    print("\nGenerating visualizations...")
    visualize_class_distribution(metadata)
    visualize_ingredient_frequency(ingredient_freq, metadata)
    
    print("\n" + "="*70)
    print("Preprocessing and analysis complete!")
    print("="*70)


if __name__ == '__main__':
    main()
