"""Enhanced evaluation with detailed dataset distribution and per-ingredient metrics"""
import os
import json
import torch
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from datetime import datetime

import config
from dataset import get_dataloader
from model import get_model


def analyze_dataset_distribution(split='train'):
    """Analyze and visualize dataset imbalance"""
    print(f"\n{'='*80}")
    print(f"DATASET DISTRIBUTION ANALYSIS - {split.upper()}")
    print(f"{'='*80}")
    
    dataloader = get_dataloader(split, batch_size=config.BATCH_SIZE, shuffle=False)
    dataset = dataloader.dataset
    
    all_labels = []
    samples_per_image = []
    
    for batch in tqdm(dataloader, desc=f"Collecting {split} labels"):
        labels = batch['ingredient_labels'].numpy()
        all_labels.append(labels)
        samples_per_image.append(labels.sum(axis=1))
    
    all_labels = np.vstack(all_labels)
    samples_per_image = np.concatenate(samples_per_image)
    
    # Ingredient statistics
    ingredient_counts = all_labels.sum(axis=0)
    total_samples = all_labels.shape[0]
    num_ingredients = all_labels.shape[1]
    
    print(f"\nTotal images: {total_samples}")
    print(f"Total ingredients: {num_ingredients}")
    print(f"Total positive labels: {int(ingredient_counts.sum())}")
    print(f"Average ingredients per image: {samples_per_image.mean():.2f} ± {samples_per_image.std():.2f}")
    print(f"Min ingredients per image: {samples_per_image.min()}")
    print(f"Max ingredients per image: {samples_per_image.max()}")
    
    # Ingredient imbalance
    print(f"\nIngredient frequency (class imbalance):")
    print(f"  Rarest ingredient: {ingredient_counts.min():.0f} samples")
    print(f"  Most common ingredient: {ingredient_counts.max():.0f} samples")
    print(f"  Imbalance ratio (max/min): {ingredient_counts.max() / (ingredient_counts.min() + 1e-6):.1f}x")
    print(f"  Mean frequency: {ingredient_counts.mean():.1f} samples")
    print(f"  Median frequency: {np.median(ingredient_counts):.1f} samples")
    
    # Categorize by frequency
    rare_threshold = np.percentile(ingredient_counts, 25)
    common_threshold = np.percentile(ingredient_counts, 75)
    
    rare_mask = ingredient_counts <= rare_threshold
    common_mask = ingredient_counts >= common_threshold
    
    print(f"\nIngredient categories:")
    print(f"  Rare (bottom 25%): {rare_mask.sum()} ingredients, avg {ingredient_counts[rare_mask].mean():.0f} samples")
    print(f"  Common (top 25%): {common_mask.sum()} ingredients, avg {ingredient_counts[common_mask].mean():.0f} samples")
    
    return all_labels, ingredient_counts, samples_per_image, rare_mask, common_mask


def evaluate_model_detailed(model_path, split='test', device='cuda', thresholds_path=None):
    """Detailed evaluation with per-ingredient metrics"""
    print(f"\n{'='*80}")
    print(f"MODEL EVALUATION - {split.upper()}")
    print(f"{'='*80}")
    
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    backbone = checkpoint.get('backbone', 'resnet50')
    model = get_model(backbone=backbone, pretrained=False, device=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    dataloader = get_dataloader(split, batch_size=config.BATCH_SIZE, shuffle=False)
    dataset = dataloader.dataset

    all_preds = []
    all_targets = []

    print(f"\nEvaluating on {len(dataset)} samples...")
    with torch.no_grad():
        for batch in tqdm(dataloader, desc='Evaluating'):
            images = batch['image'].to(device)
            labels = batch['ingredient_labels'].cpu().numpy()
            output = model(images)
            preds = torch.sigmoid(output).cpu().numpy()
            all_preds.append(preds)
            all_targets.append(labels)

    all_preds = np.vstack(all_preds)
    all_targets = np.vstack(all_targets)
    
    # Load or compute thresholds
    per_class_thresholds = None
    if thresholds_path and os.path.exists(thresholds_path):
        with open(thresholds_path, 'r') as f:
            data = json.load(f)
        per_class_thresholds = np.array(data.get('thresholds'), dtype=float)
        threshold_desc = 'per-class tuned'
    else:
        per_class_thresholds = np.full(all_preds.shape[1], 0.2)
        threshold_desc = 'global=0.2'
    
    # Apply thresholds
    pred_binary = (all_preds > per_class_thresholds).astype(int)
    
    # Overall metrics
    tp = np.sum(pred_binary * all_targets)
    fp = np.sum(pred_binary * (1 - all_targets))
    fn = np.sum((1 - pred_binary) * all_targets)
    tn = np.sum((1 - pred_binary) * (1 - all_targets))
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    
    print(f"\nOVERALL METRICS:")
    print(f"  Accuracy:  {100 * accuracy:.2f}%")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1-Score:  {f1:.4f}")
    print(f"  Thresholds: {threshold_desc}")
    
    # Per-ingredient metrics
    print(f"\n{'='*80}")
    print(f"PER-INGREDIENT METRICS (Top 20)")
    print(f"{'='*80}")
    
    per_ingredient_metrics = []
    for ing_id in range(all_targets.shape[1]):
        y = all_targets[:, ing_id]
        yhat = pred_binary[:, ing_id]
        
        tp_i = np.sum(yhat * y)
        fp_i = np.sum(yhat * (1 - y))
        fn_i = np.sum((1 - yhat) * y)
        
        prec_i = tp_i / (tp_i + fp_i) if (tp_i + fp_i) > 0 else 0
        rec_i = tp_i / (tp_i + fn_i) if (tp_i + fn_i) > 0 else 0
        f1_i = 2 * prec_i * rec_i / (prec_i + rec_i) if (prec_i + rec_i) > 0 else 0
        
        freq = y.sum()
        per_ingredient_metrics.append({
            'id': ing_id,
            'frequency': freq,
            'precision': prec_i,
            'recall': rec_i,
            'f1': f1_i
        })
    
    # Sort by frequency (descending)
    per_ingredient_metrics.sort(key=lambda x: x['frequency'], reverse=True)
    
    print(f"\n{'ID':<5} {'Frequency':<12} {'Precision':<12} {'Recall':<12} {'F1':<10}")
    print("-" * 52)
    for metric in per_ingredient_metrics[:20]:
        print(f"{metric['id']:<5} {int(metric['frequency']):<12} {metric['precision']:<12.4f} {metric['recall']:<12.4f} {metric['f1']:<10.4f}")
    
    # Performance by ingredient frequency
    print(f"\n{'='*80}")
    print(f"PERFORMANCE BY INGREDIENT FREQUENCY")
    print(f"{'='*80}")
    
    freq_array = np.array([m['frequency'] for m in per_ingredient_metrics])
    rare_threshold = np.percentile(freq_array, 25)
    common_threshold = np.percentile(freq_array, 75)
    
    rare_ids = [m['id'] for m in per_ingredient_metrics if m['frequency'] <= rare_threshold]
    common_ids = [m['id'] for m in per_ingredient_metrics if m['frequency'] >= common_threshold]
    
    # Rare ingredients metrics
    if rare_ids:
        rare_targets = all_targets[:, rare_ids]
        rare_preds = pred_binary[:, rare_ids]
        rare_tp = np.sum(rare_preds * rare_targets)
        rare_fp = np.sum(rare_preds * (1 - rare_targets))
        rare_fn = np.sum((1 - rare_preds) * rare_targets)
        rare_prec = rare_tp / (rare_tp + rare_fp) if (rare_tp + rare_fp) > 0 else 0
        rare_rec = rare_tp / (rare_tp + rare_fn) if (rare_tp + rare_fn) > 0 else 0
        rare_f1 = 2 * rare_prec * rare_rec / (rare_prec + rare_rec) if (rare_prec + rare_rec) > 0 else 0
        print(f"\nRARE INGREDIENTS (bottom 25%, n={len(rare_ids)}):")
        print(f"  Precision: {rare_prec:.4f}, Recall: {rare_rec:.4f}, F1: {rare_f1:.4f}")
    
    # Common ingredients metrics
    if common_ids:
        common_targets = all_targets[:, common_ids]
        common_preds = pred_binary[:, common_ids]
        common_tp = np.sum(common_preds * common_targets)
        common_fp = np.sum(common_preds * (1 - common_targets))
        common_fn = np.sum((1 - common_preds) * common_targets)
        common_prec = common_tp / (common_tp + common_fp) if (common_tp + common_fp) > 0 else 0
        common_rec = common_tp / (common_tp + common_fn) if (common_tp + common_fn) > 0 else 0
        common_f1 = 2 * common_prec * common_rec / (common_prec + common_rec) if (common_prec + common_rec) > 0 else 0
        print(f"\nCOMMON INGREDIENTS (top 25%, n={len(common_ids)}):")
        print(f"  Precision: {common_prec:.4f}, Recall: {common_rec:.4f}, F1: {common_f1:.4f}")
    
    return {
        'overall': {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1
        },
        'per_ingredient': per_ingredient_metrics,
        'predictions': all_preds,
        'targets': all_targets
    }


def plot_distributions(train_labels, ingredient_counts, samples_per_image):
    """Create visualization of dataset distributions"""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Ingredient frequency distribution
    axes[0, 0].hist(ingredient_counts, bins=50, edgecolor='black', alpha=0.7)
    axes[0, 0].set_title('Ingredient Frequency Distribution', fontsize=12, fontweight='bold')
    axes[0, 0].set_xlabel('Number of Samples')
    axes[0, 0].set_ylabel('Number of Ingredients')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Ingredients per image distribution
    axes[0, 1].hist(samples_per_image, bins=30, edgecolor='black', alpha=0.7)
    axes[0, 1].set_title('Ingredients per Image Distribution', fontsize=12, fontweight='bold')
    axes[0, 1].set_xlabel('Number of Ingredients per Image')
    axes[0, 1].set_ylabel('Number of Images')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Top 20 ingredients by frequency
    top_20_ids = np.argsort(ingredient_counts)[-20:][::-1]
    top_20_counts = ingredient_counts[top_20_ids]
    axes[1, 0].barh(range(len(top_20_ids)), top_20_counts, color='steelblue')
    axes[1, 0].set_yticks(range(len(top_20_ids)))
    axes[1, 0].set_yticklabels([f'Ing {int(i)}' for i in top_20_ids])
    axes[1, 0].set_title('Top 20 Most Common Ingredients', fontsize=12, fontweight='bold')
    axes[1, 0].set_xlabel('Frequency')
    axes[1, 0].invert_yaxis()
    axes[1, 0].grid(True, alpha=0.3, axis='x')
    
    # Bottom 20 ingredients by frequency
    bottom_20_ids = np.argsort(ingredient_counts)[:20]
    bottom_20_counts = ingredient_counts[bottom_20_ids]
    axes[1, 1].barh(range(len(bottom_20_ids)), bottom_20_counts, color='coral')
    axes[1, 1].set_yticks(range(len(bottom_20_ids)))
    axes[1, 1].set_yticklabels([f'Ing {int(i)}' for i in bottom_20_ids])
    axes[1, 1].set_title('Top 20 Rarest Ingredients', fontsize=12, fontweight='bold')
    axes[1, 1].set_xlabel('Frequency')
    axes[1, 1].invert_yaxis()
    axes[1, 1].grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    plt.savefig('dataset_distribution_analysis.png', dpi=150, bbox_inches='tight')
    print(f"\nSaved distribution plot to: dataset_distribution_analysis.png")
    plt.show()


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Enhanced evaluation with distribution analysis')
    parser.add_argument('--model', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--split', type=str, default='test', choices=['train', 'val', 'test'], help='Dataset split')
    parser.add_argument('--thresholds', type=str, default=None, help='Path to thresholds JSON')
    parser.add_argument('--plot', action='store_true', help='Generate distribution plots')
    
    args = parser.parse_args()
    
    # Analyze training data distribution
    train_labels, ingredient_counts, samples_per_image, rare_mask, common_mask = analyze_dataset_distribution('train')
    
    # Evaluate on specified split
    results = evaluate_model_detailed(args.model, split=args.split, thresholds_path=args.thresholds)
    
    # Optional: plot distributions
    if args.plot:
        plot_distributions(train_labels, ingredient_counts, samples_per_image)
