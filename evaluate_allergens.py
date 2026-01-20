"""Allergen-focused Safety Evaluation Script

Based on WAVES benchmark logic - prioritizing safety metrics:
- TPR (True Positive Rate) = Recall = Detecting dangerous allergens
- FNR (False Negative Rate) = Missing dangerous allergens (CRITICAL SAFETY METRIC)
- FPR (False Positive Rate) = Safe foods flagged as dangerous (inconvenience cost)

Goal: Achieve 100% TPR (zero False Negatives) for allergen detection
"""
import os
import json
from datetime import datetime
import torch
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc

import config
from dataset import get_dataloader, ISIAFoodDataset
from model import get_model


# Define allergen categories and their ingredient IDs
ALLERGEN_CATEGORIES = {
    'Nut/Peanut': {
        73: 'Peanuts',
        75: 'Pecans', 
        167: 'Almond powder',
        178: 'Ground almond',
        177: 'Peanut butter',
        259: 'Almonds',
        287: 'Roasted peanuts',
        51: 'Nuts',
        106: 'Chopped nuts'
    },
    'Shellfish': {
        34: 'Crab', 
        87: 'Clams', 
        89: 'Prawn', 
        181: 'Scallop', 
        231: 'Lobsters', 
        276: 'Shrimp', 
        314: 'Cuttlefish',
        114: 'Cockle',
        207: 'Sea urchin',
        135: 'Seafood'
    },
    'Fish': {
        1: 'Mackerel', 
        88: 'Fish', 
        94: 'Fish paste', 
        69: 'Fish heads', 
        132: 'Salmon', 
        221: 'Tuna', 
        214: 'Anago',
        315: 'Sardine',
        296: 'Anchovies'
    },
    'Dairy': {
        3: 'Milk', 
        98: 'Cheese', 
        224: 'Butter', 
        301: 'Cream', 
        90: 'Ice cream',
        2: 'Mascarpone',
        192: 'Cream cheese',
        168: 'Feta cheese',
        137: 'Asiago cheese',
        100: 'Skim ricotta cheese',
        121: 'Cheese curds',
        306: 'Whipped cream',
        316: 'Thickened cream',
        300: 'Clotted cream'
    },
    'Eggs': {
        65: 'Egg', 
        39: 'Egg white', 
        198: 'Egg yolks'
    },
    'Gluten/Wheat': {
        267: 'Wheat', 
        96: 'Durum wheat', 
        211: 'Wheat starch',
        76: 'Flour',
        79: 'Bread',
        161: 'Noodles',
        272: 'Pasta',
        70: 'Dough'
    },
    'Soy': {
        284: 'Soy', 
        317: 'Soy sauce',
        281: 'Tofu'
    }
}

# Flatten all allergen IDs
ALL_ALLERGEN_IDS = set()
for category, allergens in ALLERGEN_CATEGORIES.items():
    ALL_ALLERGEN_IDS.update(allergens.keys())


def compute_allergen_metrics(preds, targets, allergen_ids, threshold=0.5):
    """Compute safety metrics for specific allergen IDs
    
    Returns:
        dict with TP, FP, TN, FN, TPR, FPR, FNR, Precision, Recall, F1
    """
    # Extract only allergen columns
    allergen_preds = preds[:, list(allergen_ids)]
    allergen_targets = targets[:, list(allergen_ids)]
    
    # Binarize predictions
    allergen_preds_binary = (allergen_preds > threshold).astype(int)
    
    # Compute confusion matrix components
    tp = np.sum(allergen_preds_binary * allergen_targets)
    fp = np.sum(allergen_preds_binary * (1 - allergen_targets))
    fn = np.sum((1 - allergen_preds_binary) * allergen_targets)
    tn = np.sum((1 - allergen_preds_binary) * (1 - allergen_targets))
    
    # Safety metrics
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 1.0  # Recall / Sensitivity
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (tp + fn) if (tp + fn) > 0 else 0.0  # CRITICAL: Miss rate
    
    # Standard metrics
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tpr
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0.0
    
    return {
        'TP': int(tp),
        'FP': int(fp),
        'TN': int(tn),
        'FN': int(fn),  # CRITICAL: Dangerous foods labeled as safe
        'TPR': tpr,      # True Positive Rate (Recall) - Detection rate
        'FPR': fpr,      # False Positive Rate - Safe foods flagged as dangerous
        'FNR': fnr,      # False Negative Rate - MISSED ALLERGENS (DANGER!)
        'Precision': precision,
        'Recall': recall,
        'F1': f1,
        'Accuracy': accuracy,
        'Total_Positives': int(tp + fn),  # Total actual allergen instances
        'Total_Negatives': int(tn + fp)   # Total actual safe instances
    }


def compute_per_ingredient_metrics(preds, targets, ingredient_ids, ingredient_names, threshold=0.5):
    """Compute metrics for each individual allergen ingredient"""
    results = {}
    
    for ing_id in ingredient_ids:
        if ing_id >= preds.shape[1]:
            continue
            
        ing_preds = (preds[:, ing_id] > threshold).astype(int)
        ing_targets = targets[:, ing_id].astype(int)
        
        tp = np.sum(ing_preds * ing_targets)
        fp = np.sum(ing_preds * (1 - ing_targets))
        fn = np.sum((1 - ing_preds) * ing_targets)
        tn = np.sum((1 - ing_preds) * (1 - ing_targets))
        
        total_pos = tp + fn
        
        if total_pos > 0:  # Only include ingredients that appear in dataset
            tpr = tp / total_pos
            fnr = fn / total_pos
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            
            results[ing_id] = {
                'name': ingredient_names.get(ing_id, f'Unknown_{ing_id}'),
                'TP': int(tp),
                'FN': int(fn),
                'FP': int(fp),
                'TN': int(tn),
                'Total_Instances': int(total_pos),
                'TPR': tpr,
                'FNR': fnr,
                'Precision': precision
            }
    
    return results


def find_threshold_for_target_tpr(preds, targets, allergen_ids, target_tpr=1.0):
    """Find the threshold that achieves target TPR (e.g., 100% detection)
    
    Returns the threshold and corresponding FPR (cost of safety)
    """
    allergen_preds = preds[:, list(allergen_ids)]
    allergen_targets = targets[:, list(allergen_ids)]
    
    # Try different thresholds
    thresholds = np.arange(0.01, 1.0, 0.01)
    results = []
    
    for thresh in thresholds:
        preds_binary = (allergen_preds > thresh).astype(int)
        
        tp = np.sum(preds_binary * allergen_targets)
        fp = np.sum(preds_binary * (1 - allergen_targets))
        fn = np.sum((1 - preds_binary) * allergen_targets)
        tn = np.sum((1 - preds_binary) * (1 - allergen_targets))
        
        tpr = tp / (tp + fn) if (tp + fn) > 0 else 1.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        
        results.append({
            'threshold': thresh,
            'TPR': tpr,
            'FPR': fpr,
            'FN': fn
        })
    
    # Find threshold that achieves target TPR
    for r in results:
        if r['TPR'] >= target_tpr:
            return r
    
    # If 100% TPR not achievable, return the best we can get
    best = max(results, key=lambda x: x['TPR'])
    return best


def compute_roc_data(preds, targets, allergen_ids):
    """Compute ROC curve data for allergens
    
    Returns:
        dict with FPR, TPR arrays and AUC score
    """
    allergen_preds = preds[:, list(allergen_ids)].flatten()
    allergen_targets = targets[:, list(allergen_ids)].flatten()
    
    fpr, tpr, thresholds = roc_curve(allergen_targets, allergen_preds)
    roc_auc = auc(fpr, tpr)
    
    return {
        'fpr': fpr,
        'tpr': tpr,
        'thresholds': thresholds,
        'auc': roc_auc
    }


def plot_roc_curves(preds, targets, output_dir, model_name="Model"):
    """Plot ROC curves for overall and per-category allergen detection"""
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Plot 1: Overall ROC curve
    ax1 = axes[0]
    overall_roc = compute_roc_data(preds, targets, ALL_ALLERGEN_IDS)
    ax1.plot(overall_roc['fpr'], overall_roc['tpr'], 'b-', linewidth=2, 
             label=f'Overall Allergens (AUC = {overall_roc["auc"]:.3f})')
    ax1.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
    ax1.set_xlabel('False Positive Rate (FPR)', fontsize=12)
    ax1.set_ylabel('True Positive Rate (TPR)', fontsize=12)
    ax1.set_title('ROC Curve - Overall Allergen Detection', fontsize=14)
    ax1.legend(loc='lower right')
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim([0, 1])
    ax1.set_ylim([0, 1.05])
    
    # Add safety zone annotation
    ax1.axhline(y=0.95, color='r', linestyle='--', alpha=0.5, label='95% TPR Target')
    ax1.axhline(y=1.0, color='g', linestyle='--', alpha=0.5, label='100% TPR (Perfect)')
    
    # Plot 2: Per-category ROC curves
    ax2 = axes[1]
    colors = plt.cm.tab10(np.linspace(0, 1, len(ALLERGEN_CATEGORIES)))
    
    for idx, (category, allergen_dict) in enumerate(ALLERGEN_CATEGORIES.items()):
        allergen_ids = set(allergen_dict.keys())
        # Check if any of these allergens exist in predictions
        valid_ids = [i for i in allergen_ids if i < preds.shape[1]]
        if not valid_ids:
            continue
            
        try:
            cat_roc = compute_roc_data(preds, targets, valid_ids)
            ax2.plot(cat_roc['fpr'], cat_roc['tpr'], color=colors[idx], linewidth=2,
                    label=f'{category} (AUC={cat_roc["auc"]:.2f})')
        except:
            continue
    
    ax2.plot([0, 1], [0, 1], 'k--', linewidth=1)
    ax2.set_xlabel('False Positive Rate (FPR)', fontsize=12)
    ax2.set_ylabel('True Positive Rate (TPR)', fontsize=12)
    ax2.set_title('ROC Curves - Per Allergen Category', fontsize=14)
    ax2.legend(loc='lower right', fontsize=9)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim([0, 1])
    ax2.set_ylim([0, 1.05])
    
    plt.tight_layout()
    
    # Save plot
    plot_path = os.path.join(output_dir, f'roc_curves_{model_name}.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    return plot_path, overall_roc['auc']


def plot_category_comparison(category_results, output_dir, model_name="Model"):
    """Plot bar chart comparing TPR and FNR across allergen categories"""
    
    categories = list(category_results.keys())
    tpr_values = [category_results[c]['TPR'] * 100 for c in categories]
    fnr_values = [category_results[c]['FNR'] * 100 for c in categories]
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(len(categories))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, tpr_values, width, label='TPR (Detection Rate)', color='green', alpha=0.8)
    bars2 = ax.bar(x + width/2, fnr_values, width, label='FNR (Miss Rate) ⚠️', color='red', alpha=0.8)
    
    ax.set_xlabel('Allergen Category', fontsize=12)
    ax.set_ylabel('Percentage (%)', fontsize=12)
    ax.set_title(f'Allergen Detection Performance by Category - {model_name}', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, rotation=45, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar, val in zip(bars1, tpr_values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                f'{val:.1f}%', ha='center', va='bottom', fontsize=9)
    for bar, val in zip(bars2, fnr_values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{val:.1f}%', ha='center', va='bottom', fontsize=9, color='red')
    
    # Add target lines
    ax.axhline(y=100, color='green', linestyle='--', alpha=0.5, linewidth=1)
    ax.axhline(y=0, color='red', linestyle='--', alpha=0.5, linewidth=1)
    ax.text(len(categories)-0.5, 100, 'Target TPR', fontsize=10, color='green', va='bottom')
    ax.text(len(categories)-0.5, 2, 'Target FNR', fontsize=10, color='red', va='bottom')
    
    ax.set_ylim([0, 110])
    
    plt.tight_layout()
    
    plot_path = os.path.join(output_dir, f'category_comparison_{model_name}.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    return plot_path


def plot_threshold_analysis(preds, targets, output_dir, model_name="Model"):
    """Plot TPR vs FPR with ROC curve and Detection Threshold vs FPR"""
    
    allergen_preds = preds[:, list(ALL_ALLERGEN_IDS)]
    allergen_targets = targets[:, list(ALL_ALLERGEN_IDS)]
    
    thresholds = np.arange(0.01, 0.99, 0.01)
    tpr_list = []
    fpr_list = []
    
    for thresh in thresholds:
        preds_binary = (allergen_preds > thresh).astype(int)
        
        tp = np.sum(preds_binary * allergen_targets)
        fp = np.sum(preds_binary * (1 - allergen_targets))
        fn = np.sum((1 - preds_binary) * allergen_targets)
        tn = np.sum((1 - preds_binary) * (1 - allergen_targets))
        
        tpr = tp / (tp + fn) if (tp + fn) > 0 else 1.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        
        tpr_list.append(tpr * 100)
        fpr_list.append(fpr * 100)
    
    # Compute ROC curve data
    overall_roc = compute_roc_data(preds, targets, ALL_ALLERGEN_IDS)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot 1: TPR vs FPR with ROC Curve
    ax1 = axes[0]
    # ROC curve (sklearn computed)
    ax1.plot(overall_roc['fpr'] * 100, overall_roc['tpr'] * 100, 'b-', linewidth=2, 
             label=f'ROC Curve (AUC = {overall_roc["auc"]:.3f})')
    # TPR vs FPR scatter from threshold sweep
    ax1.scatter(fpr_list, tpr_list, c=thresholds, cmap='viridis', s=20, alpha=0.7, label='Threshold Points')
    # Random classifier line
    ax1.plot([0, 100], [0, 100], 'k--', linewidth=1, label='Random Classifier')
    # Safety target lines
    ax1.axhline(y=95, color='orange', linestyle='--', alpha=0.6, linewidth=1.5, label='95% TPR Target')
    ax1.axhline(y=100, color='green', linestyle='--', alpha=0.6, linewidth=1.5, label='100% TPR (Perfect)')
    
    # Mark the 0.5 threshold point
    idx_05 = int(0.5 / 0.01) - 1
    if idx_05 < len(fpr_list):
        ax1.scatter([fpr_list[idx_05]], [tpr_list[idx_05]], c='red', s=100, marker='*', 
                   zorder=5, label=f'Threshold=0.5')
        ax1.annotate(f'T=0.5\n({fpr_list[idx_05]:.1f}%, {tpr_list[idx_05]:.1f}%)', 
                    xy=(fpr_list[idx_05], tpr_list[idx_05]), 
                    xytext=(fpr_list[idx_05]+10, tpr_list[idx_05]-10),
                    arrowprops=dict(arrowstyle='->', color='red'),
                    fontsize=9, color='red')
    
    ax1.set_xlabel('False Positive Rate (%)', fontsize=12)
    ax1.set_ylabel('True Positive Rate (%)', fontsize=12)
    ax1.set_title('TPR vs FPR with ROC Curve', fontsize=14)
    ax1.legend(loc='lower right', fontsize=9)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim([0, 100])
    ax1.set_ylim([0, 105])
    
    # Add colorbar for threshold values
    sm = plt.cm.ScalarMappable(cmap='viridis', norm=plt.Normalize(vmin=0.01, vmax=0.99))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax1, shrink=0.8)
    cbar.set_label('Threshold', fontsize=10)
    
    # Plot 2: Detection Threshold vs FPR
    ax2 = axes[1]
    ax2.plot(thresholds, fpr_list, 'r-', linewidth=2, label='FPR (False Alarm Rate)')
    ax2.axvline(x=0.5, color='blue', linestyle='--', alpha=0.5, label='Default Threshold (0.5)')
    ax2.axhline(y=5, color='orange', linestyle='--', alpha=0.5, label='5% FPR Target')
    ax2.axhline(y=10, color='yellow', linestyle='--', alpha=0.5, label='10% FPR Target')
    
    # Fill area below curve
    ax2.fill_between(thresholds, fpr_list, alpha=0.3, color='red')
    
    ax2.set_xlabel('Detection Threshold', fontsize=12)
    ax2.set_ylabel('False Positive Rate (%)', fontsize=12)
    ax2.set_title('Detection Threshold vs FPR', fontsize=14)
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim([0, 1])
    ax2.set_ylim([0, max(fpr_list) * 1.1 if fpr_list else 100])
    
    # Mark key thresholds
    if idx_05 < len(fpr_list):
        ax2.annotate(f'At 0.5: {fpr_list[idx_05]:.1f}% FPR', 
                    xy=(0.5, fpr_list[idx_05]), xytext=(0.6, fpr_list[idx_05] + 5),
                    arrowprops=dict(arrowstyle='->', color='blue'),
                    fontsize=10, color='blue')
    
    plt.tight_layout()
    
    plot_path = os.path.join(output_dir, f'threshold_analysis_{model_name}.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    return plot_path


def evaluate_allergen_safety(model_path, split='test', device='cuda', output_dir=None):
    """Main allergen safety evaluation function"""
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load model
    print(f"\nLoading model from: {model_path}")
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    
    backbone = checkpoint.get('backbone', 'resnet50')
    model = get_model(backbone=backbone, pretrained=False, device=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # Load test data
    print(f"\nLoading {split} dataset...")
    dataloader = get_dataloader(split, batch_size=config.BATCH_SIZE, shuffle=False)
    dataset = dataloader.dataset
    
    # Collect predictions
    all_ingredient_preds = []
    all_ingredient_targets = []
    
    print(f"\nEvaluating on {len(dataset)} samples...")
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            images = batch['image'].to(device)
            ingredient_labels = batch['ingredient_labels'].cpu().numpy()
            
            # Forward pass
            _, ingredient_output = model(images)
            ingredient_probs = torch.sigmoid(ingredient_output).cpu().numpy()
            
            all_ingredient_preds.append(ingredient_probs)
            all_ingredient_targets.append(ingredient_labels)
    
    # Stack arrays
    all_ingredient_preds = np.vstack(all_ingredient_preds)
    all_ingredient_targets = np.vstack(all_ingredient_targets)
    
    # === ALLERGEN SAFETY REPORT ===
    print("\n" + "="*80)
    print("🚨 ALLERGEN SAFETY EVALUATION REPORT 🚨")
    print("="*80)
    
    output_lines = []
    output_lines.append("="*80)
    output_lines.append("ALLERGEN SAFETY EVALUATION REPORT")
    output_lines.append("="*80)
    output_lines.append(f"Model: {os.path.basename(model_path)}")
    output_lines.append(f"Split: {split}")
    output_lines.append(f"Samples: {len(dataset)}")
    output_lines.append(f"Threshold: 0.5 (default)")
    output_lines.append("")
    
    # Overall allergen metrics
    print("\n📊 OVERALL ALLERGEN DETECTION (All Categories Combined)")
    print("-"*60)
    
    overall_metrics = compute_allergen_metrics(
        all_ingredient_preds, 
        all_ingredient_targets, 
        ALL_ALLERGEN_IDS
    )
    
    output_lines.append("OVERALL ALLERGEN DETECTION METRICS:")
    output_lines.append("-"*40)
    
    print(f"  Total Allergen Instances: {overall_metrics['Total_Positives']}")
    print(f"  ✅ True Positives (Correctly Detected):  {overall_metrics['TP']}")
    print(f"  ❌ FALSE NEGATIVES (MISSED ALLERGENS):   {overall_metrics['FN']} ⚠️ SAFETY CRITICAL")
    print(f"  ⚡ False Positives (False Alarms):       {overall_metrics['FP']}")
    print(f"  ✅ True Negatives (Correctly Safe):     {overall_metrics['TN']}")
    print()
    print(f"  🎯 TPR (Recall/Sensitivity): {100*overall_metrics['TPR']:.2f}%")
    print(f"  🚨 FNR (Miss Rate):          {100*overall_metrics['FNR']:.2f}% ← MUST BE 0% FOR SAFETY")
    print(f"  📊 FPR (False Alarm Rate):   {100*overall_metrics['FPR']:.2f}%")
    print(f"  📊 Precision:                {100*overall_metrics['Precision']:.2f}%")
    print(f"  📊 F1-Score:                 {overall_metrics['F1']:.4f}")
    
    output_lines.append(f"Total Allergen Instances: {overall_metrics['Total_Positives']}")
    output_lines.append(f"True Positives (Detected):     {overall_metrics['TP']}")
    output_lines.append(f"FALSE NEGATIVES (MISSED):      {overall_metrics['FN']} *** SAFETY CRITICAL ***")
    output_lines.append(f"False Positives (False Alarm): {overall_metrics['FP']}")
    output_lines.append(f"True Negatives (Correct Safe): {overall_metrics['TN']}")
    output_lines.append(f"")
    output_lines.append(f"TPR (Recall):    {100*overall_metrics['TPR']:.2f}%")
    output_lines.append(f"FNR (Miss Rate): {100*overall_metrics['FNR']:.2f}% <-- CRITICAL SAFETY METRIC")
    output_lines.append(f"FPR:             {100*overall_metrics['FPR']:.2f}%")
    output_lines.append(f"Precision:       {100*overall_metrics['Precision']:.2f}%")
    output_lines.append(f"F1-Score:        {overall_metrics['F1']:.4f}")
    output_lines.append("")
    
    # Per-category metrics
    print("\n\n📋 PER-CATEGORY ALLERGEN METRICS")
    print("="*80)
    
    output_lines.append("\nPER-CATEGORY ALLERGEN METRICS:")
    output_lines.append("="*60)
    
    category_results = {}
    
    for category, allergen_dict in ALLERGEN_CATEGORIES.items():
        allergen_ids = set(allergen_dict.keys())
        metrics = compute_allergen_metrics(
            all_ingredient_preds, 
            all_ingredient_targets, 
            allergen_ids
        )
        
        if metrics['Total_Positives'] > 0:  # Only show categories present in dataset
            category_results[category] = metrics
            
            safety_status = "✅ SAFE" if metrics['FN'] == 0 else "⚠️ DANGER"
            
            print(f"\n🏷️  {category.upper()} {safety_status}")
            print(f"    Instances: {metrics['Total_Positives']} | "
                  f"TP: {metrics['TP']} | FN: {metrics['FN']} | "
                  f"TPR: {100*metrics['TPR']:.1f}% | FNR: {100*metrics['FNR']:.1f}%")
            
            output_lines.append(f"\n{category.upper()}:")
            output_lines.append(f"  Instances: {metrics['Total_Positives']}")
            output_lines.append(f"  TP: {metrics['TP']} | FN: {metrics['FN']}")
            output_lines.append(f"  TPR: {100*metrics['TPR']:.2f}% | FNR: {100*metrics['FNR']:.2f}%")
    
    # Per-ingredient breakdown
    print("\n\n🔬 PER-INGREDIENT DETAILED ANALYSIS")
    print("="*80)
    
    output_lines.append("\n\nPER-INGREDIENT DETAILED ANALYSIS:")
    output_lines.append("="*60)
    
    ingredient_names = dataset.ingredient_names
    per_ing_results = compute_per_ingredient_metrics(
        all_ingredient_preds,
        all_ingredient_targets,
        ALL_ALLERGEN_IDS,
        ingredient_names
    )
    
    # Sort by FNR (most dangerous first)
    sorted_ingredients = sorted(
        per_ing_results.items(), 
        key=lambda x: (x[1]['FN'], -x[1]['Total_Instances']), 
        reverse=True
    )
    
    print("\n🚨 MOST DANGEROUS (Highest False Negatives):")
    print("-"*60)
    output_lines.append("\nMOST DANGEROUS (Highest False Negatives):")
    
    for ing_id, data in sorted_ingredients[:10]:
        if data['FN'] > 0:
            print(f"  ❌ {data['name']}: FN={data['FN']}/{data['Total_Instances']} "
                  f"(TPR={100*data['TPR']:.1f}%, FNR={100*data['FNR']:.1f}%)")
            output_lines.append(f"  {data['name']}: FN={data['FN']}/{data['Total_Instances']} "
                              f"(TPR={100*data['TPR']:.1f}%, FNR={100*data['FNR']:.1f}%)")
    
    print("\n✅ SAFEST (Zero False Negatives):")
    print("-"*60)
    output_lines.append("\nSAFEST (Zero False Negatives):")
    
    safe_count = 0
    for ing_id, data in sorted_ingredients:
        if data['FN'] == 0 and data['Total_Instances'] > 0:
            safe_count += 1
            if safe_count <= 10:
                print(f"  ✅ {data['name']}: {data['TP']}/{data['Total_Instances']} detected "
                      f"(TPR=100%, Precision={100*data['Precision']:.1f}%)")
                output_lines.append(f"  {data['name']}: {data['TP']}/{data['Total_Instances']} detected (100% TPR)")
    
    # Threshold analysis for 100% TPR
    print("\n\n🎯 THRESHOLD ANALYSIS FOR 100% TPR")
    print("="*80)
    
    output_lines.append("\n\nTHRESHOLD ANALYSIS FOR 100% TPR:")
    output_lines.append("="*60)
    
    threshold_result = find_threshold_for_target_tpr(
        all_ingredient_preds, 
        all_ingredient_targets, 
        ALL_ALLERGEN_IDS,
        target_tpr=1.0
    )
    
    if threshold_result['TPR'] >= 1.0:
        print(f"  ✅ 100% TPR achievable at threshold: {threshold_result['threshold']:.2f}")
        print(f"     Cost (FPR at 100% TPR): {100*threshold_result['FPR']:.2f}%")
        output_lines.append(f"100% TPR achievable at threshold: {threshold_result['threshold']:.2f}")
        output_lines.append(f"Cost (FPR at 100% TPR): {100*threshold_result['FPR']:.2f}%")
    else:
        print(f"  ⚠️ 100% TPR NOT achievable with current model")
        print(f"     Best achievable: TPR={100*threshold_result['TPR']:.2f}% at threshold {threshold_result['threshold']:.2f}")
        print(f"     Remaining False Negatives: {threshold_result['FN']}")
        output_lines.append(f"100% TPR NOT achievable")
        output_lines.append(f"Best: TPR={100*threshold_result['TPR']:.2f}% at threshold {threshold_result['threshold']:.2f}")
        output_lines.append(f"Remaining FN: {threshold_result['FN']}")
    
    # Summary
    print("\n\n" + "="*80)
    print("📊 SAFETY SUMMARY")
    print("="*80)
    
    total_fn = overall_metrics['FN']
    if total_fn == 0:
        print("\n  🎉 PERFECT SAFETY: Zero allergens missed!")
        output_lines.append("\nPERFECT SAFETY: Zero allergens missed!")
    else:
        print(f"\n  ⚠️ WARNING: {total_fn} allergen instances were MISSED")
        print(f"     This could cause {total_fn} potential allergic reactions!")
        output_lines.append(f"\nWARNING: {total_fn} allergen instances MISSED")
    
    print(f"\n  Current TPR: {100*overall_metrics['TPR']:.2f}%")
    print(f"  Target TPR:  100.00%")
    print(f"  Gap:         {100*(1-overall_metrics['TPR']):.2f}%")
    
    output_lines.append(f"\nCurrent TPR: {100*overall_metrics['TPR']:.2f}%")
    output_lines.append(f"Target TPR:  100.00%")
    output_lines.append(f"Gap:         {100*(1-overall_metrics['TPR']):.2f}%")
    
    # Save results to experiments folder (alongside experiment_log.ipynb)
    if output_dir is None:
        output_dir = os.path.join(config.BASE_DIR, 'experiments', 'allergen_safety')
    os.makedirs(output_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    model_name = os.path.basename(model_path).replace('.pth', '')
    
    # Generate plots
    print("\n\n📈 GENERATING VISUALIZATION PLOTS...")
    print("="*80)
    
    overall_auc = None
    try:
        # ROC Curves
        roc_path, overall_auc = plot_roc_curves(
            all_ingredient_preds, all_ingredient_targets, 
            output_dir, model_name
        )
        print(f"  ✅ ROC Curves saved: {roc_path}")
        print(f"     Overall AUC: {overall_auc:.4f}")
        
        # Category Comparison Bar Chart
        if category_results:
            cat_path = plot_category_comparison(category_results, output_dir, model_name)
            print(f"  ✅ Category Comparison saved: {cat_path}")
        
        # Threshold Analysis
        thresh_path = plot_threshold_analysis(
            all_ingredient_preds, all_ingredient_targets,
            output_dir, model_name
        )
        print(f"  ✅ Threshold Analysis saved: {thresh_path}")
        
    except Exception as e:
        print(f"  ⚠️ Warning: Could not generate some plots: {e}")
    
    # Save text log
    log_file = os.path.join(output_dir, f'allergen_safety_{timestamp}.txt')
    with open(log_file, 'w') as f:
        f.write("\n".join(output_lines))
    
    # Save JSON
    json_file = os.path.join(output_dir, f'allergen_safety_{timestamp}.json')
    json_data = {
        'model': model_path,
        'split': split,
        'timestamp': timestamp,
        'overall_metrics': overall_metrics,
        'overall_auc': overall_auc,
        'category_metrics': category_results,
        'per_ingredient_metrics': {
            str(k): v for k, v in per_ing_results.items()
        },
        'threshold_for_100_tpr': threshold_result
    }
    with open(json_file, 'w') as f:
        json.dump(json_data, f, indent=2)
    
    print(f"\n\n📁 Results saved to:")
    print(f"  Text: {log_file}")
    print(f"  JSON: {json_file}")
    print(f"  Plots: {output_dir}/")
    
    return {
        'overall': overall_metrics,
        'overall_auc': overall_auc,
        'categories': category_results,
        'per_ingredient': per_ing_results,
        'threshold_100_tpr': threshold_result
    }


def evaluate_multiple_thresholds(model_path, thresholds=[0.1, 0.2, 0.3, 0.4, 0.5], 
                                  split='test', device='cuda'):
    """Evaluate allergen detection at multiple thresholds and compare results"""
    
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load model
    print(f"\nLoading model from: {model_path}")
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    
    backbone = checkpoint.get('backbone', 'resnet50')
    model = get_model(backbone=backbone, pretrained=False, device=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # Load test data
    print(f"\nLoading {split} dataset...")
    dataloader = get_dataloader(split, batch_size=config.BATCH_SIZE, shuffle=False)
    dataset = dataloader.dataset
    
    # Collect predictions (only once!)
    all_ingredient_preds = []
    all_ingredient_targets = []
    
    print(f"\nCollecting predictions on {len(dataset)} samples...")
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            images = batch['image'].to(device)
            ingredient_labels = batch['ingredient_labels'].cpu().numpy()
            
            _, ingredient_output = model(images)
            ingredient_probs = torch.sigmoid(ingredient_output).cpu().numpy()
            
            all_ingredient_preds.append(ingredient_probs)
            all_ingredient_targets.append(ingredient_labels)
    
    all_ingredient_preds = np.vstack(all_ingredient_preds)
    all_ingredient_targets = np.vstack(all_ingredient_targets)
    
    # Evaluate at each threshold
    print("\n" + "="*80)
    print("🔬 MULTI-THRESHOLD ANALYSIS")
    print("="*80)
    
    results = []
    
    print(f"\n{'Threshold':<12} {'TPR':<10} {'FNR':<10} {'FPR':<10} {'Precision':<12} {'FN Count':<10}")
    print("-"*70)
    
    for thresh in thresholds:
        metrics = compute_allergen_metrics(
            all_ingredient_preds, 
            all_ingredient_targets, 
            ALL_ALLERGEN_IDS,
            threshold=thresh
        )
        
        results.append({
            'threshold': thresh,
            **metrics
        })
        
        print(f"{thresh:<12.2f} {100*metrics['TPR']:<10.2f} {100*metrics['FNR']:<10.2f} "
              f"{100*metrics['FPR']:<10.2f} {100*metrics['Precision']:<12.2f} {metrics['FN']:<10}")
    
    # Generate comparison plot - save to experiments folder
    output_dir = os.path.join(config.BASE_DIR, 'experiments', 'allergen_safety')
    os.makedirs(output_dir, exist_ok=True)
    
    model_name = os.path.basename(model_path).replace('.pth', '')
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    thresh_vals = [r['threshold'] for r in results]
    tpr_vals = [r['TPR'] * 100 for r in results]
    fnr_vals = [r['FNR'] * 100 for r in results]
    fpr_vals = [r['FPR'] * 100 for r in results]
    fn_vals = [r['FN'] for r in results]
    
    # Plot 1: TPR vs Threshold
    ax1 = axes[0, 0]
    ax1.plot(thresh_vals, tpr_vals, 'go-', linewidth=2, markersize=10, label='TPR')
    ax1.axhline(y=100, color='green', linestyle='--', alpha=0.5)
    ax1.set_xlabel('Threshold', fontsize=12)
    ax1.set_ylabel('TPR (%)', fontsize=12)
    ax1.set_title('True Positive Rate (Detection Rate)', fontsize=14)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim([min(tpr_vals)-5, 105])
    for i, (t, v) in enumerate(zip(thresh_vals, tpr_vals)):
        ax1.annotate(f'{v:.1f}%', (t, v), textcoords="offset points", xytext=(0,10), ha='center')
    
    # Plot 2: FNR vs Threshold
    ax2 = axes[0, 1]
    ax2.plot(thresh_vals, fnr_vals, 'ro-', linewidth=2, markersize=10, label='FNR')
    ax2.axhline(y=0, color='green', linestyle='--', alpha=0.5, label='Target: 0%')
    ax2.set_xlabel('Threshold', fontsize=12)
    ax2.set_ylabel('FNR (%)', fontsize=12)
    ax2.set_title('False Negative Rate (Miss Rate) ⚠️', fontsize=14)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim([-2, max(fnr_vals)+5])
    for i, (t, v) in enumerate(zip(thresh_vals, fnr_vals)):
        ax2.annotate(f'{v:.1f}%', (t, v), textcoords="offset points", xytext=(0,10), ha='center')
    
    # Plot 3: False Negatives Count vs Threshold
    ax3 = axes[1, 0]
    bars = ax3.bar(thresh_vals, fn_vals, width=0.05, color='red', alpha=0.7)
    ax3.set_xlabel('Threshold', fontsize=12)
    ax3.set_ylabel('Missed Allergens (Count)', fontsize=12)
    ax3.set_title('Number of Missed Allergens (False Negatives) ⚠️', fontsize=14)
    ax3.grid(True, alpha=0.3, axis='y')
    for bar, val in zip(bars, fn_vals):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20, 
                f'{int(val)}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # Plot 4: TPR vs FPR Trade-off
    ax4 = axes[1, 1]
    ax4.plot(fpr_vals, tpr_vals, 'bo-', linewidth=2, markersize=10)
    for i, (fpr, tpr, thresh) in enumerate(zip(fpr_vals, tpr_vals, thresh_vals)):
        ax4.annotate(f't={thresh}', (fpr, tpr), textcoords="offset points", xytext=(5,5), fontsize=9)
    ax4.set_xlabel('FPR (False Alarm Rate) %', fontsize=12)
    ax4.set_ylabel('TPR (Detection Rate) %', fontsize=12)
    ax4.set_title('Safety vs Convenience Trade-off', fontsize=14)
    ax4.grid(True, alpha=0.3)
    
    plt.suptitle(f'Multi-Threshold Analysis - {model_name}', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    plot_path = os.path.join(output_dir, f'multi_threshold_{timestamp}.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    # Summary recommendation
    print("\n" + "="*80)
    print("📊 RECOMMENDATION")
    print("="*80)
    
    # Find best threshold for safety (highest TPR with acceptable FPR)
    best_safety = max(results, key=lambda x: x['TPR'])
    best_balanced = min(results, key=lambda x: abs(x['TPR'] - 0.95))  # Closest to 95% TPR
    
    print(f"\n🛡️  For MAXIMUM SAFETY (highest TPR):")
    print(f"    Use threshold = {best_safety['threshold']}")
    print(f"    TPR: {100*best_safety['TPR']:.2f}% | FN: {best_safety['FN']} missed | FPR: {100*best_safety['FPR']:.2f}%")
    
    print(f"\n⚖️  For BALANCED performance (~95% TPR):")
    print(f"    Use threshold = {best_balanced['threshold']}")
    print(f"    TPR: {100*best_balanced['TPR']:.2f}% | FN: {best_balanced['FN']} missed | FPR: {100*best_balanced['FPR']:.2f}%")
    
    print(f"\n📈 Plot saved to: {plot_path}")
    
    # Save results to JSON
    json_path = os.path.join(output_dir, f'multi_threshold_{timestamp}.json')
    with open(json_path, 'w') as f:
        json.dump({
            'model': model_path,
            'thresholds_evaluated': thresholds,
            'results': results
        }, f, indent=2)
    print(f"📁 JSON saved to: {json_path}")
    
    return results, plot_path


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Allergen Safety Evaluation')
    parser.add_argument('--model', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--split', type=str, default='test',
                       choices=['train', 'val', 'test'],
                       help='Dataset split to evaluate on')
    parser.add_argument('--multi-threshold', action='store_true',
                       help='Run evaluation at multiple thresholds')
    parser.add_argument('--thresholds', type=str, default='0.1,0.2,0.3,0.4,0.5',
                       help='Comma-separated thresholds for multi-threshold mode (default: 0.1,0.2,0.3,0.4,0.5)')
    
    args = parser.parse_args()
    
    if args.multi_threshold:
        thresholds = [float(t) for t in args.thresholds.split(',')]
        evaluate_multiple_thresholds(args.model, thresholds=thresholds, split=args.split)
    else:
        evaluate_allergen_safety(args.model, split=args.split)
