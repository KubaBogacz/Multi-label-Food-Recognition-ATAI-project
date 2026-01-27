"""Evaluation and inference script"""
import os
import json
from datetime import datetime
import torch
import numpy as np
from tqdm import tqdm

import config
from dataset import get_dataloader
from model import get_model


def compute_per_class_thresholds(preds: np.ndarray, targets: np.ndarray, thresholds=None, min_precision: float = 0.0, beta: float = 1.0):
    """Compute per-class thresholds that maximize F1 on validation.

    Args:
        preds: (N, C) sigmoid probabilities
        targets: (N, C) binary targets
        thresholds: iterable of threshold values to sweep; default np.arange(0.05, 0.55, 0.05)
    Returns:
        np.ndarray of shape (C,) with best thresholds per class
    """
    if thresholds is None:
        thresholds = np.arange(0.05, 0.55, 0.05)

    C = preds.shape[1]
    best_t = np.full(C, 0.2, dtype=float)
    for c in range(C):
        p_c = preds[:, c]
        y_c = targets[:, c]
        best_score = -1.0
        best_thr = 0.2
        for t in thresholds:
            yhat = (p_c > t).astype(int)
            tp = np.sum(yhat * y_c)
            fp = np.sum(yhat * (1 - y_c))
            fn = np.sum((1 - yhat) * y_c)
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            # Enforce a minimum precision to avoid overly low thresholds
            if prec < min_precision:
                continue
            # F-beta score (beta<1 favors precision)
            if prec == 0.0 and rec == 0.0:
                score = 0.0
            else:
                b2 = beta * beta
                score = (1 + b2) * prec * rec / (b2 * prec + rec) if (b2 * prec + rec) > 0 else 0.0
            if score > best_score:
                best_score = score
                best_thr = t
        best_t[c] = best_thr
    return best_t


def evaluate_model(model_path, split='test', device='cuda', output_dir=None, thresholds_path=None, tune_thresholds=False, min_precision: float = 0.0, beta: float = 1.0):
    """Evaluate ingredient-only model on a split."""
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    backbone = checkpoint.get('backbone', 'resnet50')
    model = get_model(backbone=backbone, pretrained=False, device=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    dataloader = get_dataloader(split, batch_size=config.BATCH_SIZE, shuffle=False)
    dataset = dataloader.dataset

    all_ingredient_preds = []
    all_ingredient_targets = []

    print(f"\nEvaluating on {len(dataset)} samples...")
    with torch.no_grad():
        for batch in tqdm(dataloader):
            images = batch['image'].to(device)
            ingredient_labels = batch['ingredient_labels'].cpu().numpy()

            ingredient_output = model(images)
            ingredient_preds = torch.sigmoid(ingredient_output).cpu().numpy()

            all_ingredient_preds.append(ingredient_preds)
            all_ingredient_targets.append(ingredient_labels)

    all_ingredient_preds = np.vstack(all_ingredient_preds)
    all_ingredient_targets = np.vstack(all_ingredient_targets)

    # Compute or load per-class thresholds
    per_class_thresholds = None
    if tune_thresholds:
        print("\nTuning per-class thresholds on this split...")
        per_class_thresholds = compute_per_class_thresholds(all_ingredient_preds, all_ingredient_targets, min_precision=min_precision, beta=beta)
        # Save thresholds alongside eval logs
        if output_dir is None:
            parent_dir = os.path.dirname(os.path.abspath(model_path))
            if os.path.basename(parent_dir).startswith('run_'):
                output_dir = os.path.join(config.EVALUATION_LOGS_DIR, os.path.basename(parent_dir))
            else:
                output_dir = 'logs/evaluation'
        os.makedirs(output_dir, exist_ok=True)
        thresholds_path = os.path.join(output_dir, 'per_class_thresholds.json')
        with open(thresholds_path, 'w') as f:
            json.dump({ 'thresholds': per_class_thresholds.tolist() }, f, indent=2)
        print(f"Saved per-class thresholds to: {thresholds_path}")
    elif thresholds_path and os.path.exists(thresholds_path):
        with open(thresholds_path, 'r') as f:
            data = json.load(f)
        per_class_thresholds = np.array(data.get('thresholds'), dtype=float)
        print(f"Loaded per-class thresholds from: {thresholds_path}")

    if per_class_thresholds is None:
        # Global threshold fallback
        ingredient_preds_binary = (all_ingredient_preds > 0.2).astype(int)
        threshold_desc = 'global=0.2'
    else:
        # Apply per-class thresholds
        ingredient_preds_binary = (all_ingredient_preds > per_class_thresholds).astype(int)
        threshold_desc = 'per-class tuned'
    tp = np.sum(ingredient_preds_binary * all_ingredient_targets)
    fp = np.sum(ingredient_preds_binary * (1 - all_ingredient_targets))
    fn = np.sum((1 - ingredient_preds_binary) * all_ingredient_targets)
    tn = np.sum((1 - ingredient_preds_binary) * (1 - all_ingredient_targets))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    accuracy = (tp + tn) / (tp + tn + fp + fn)

    output_log = []
    output_log.append("="*70)
    output_log.append("EVALUATION RESULTS")
    output_log.append("="*70)
    output_log.append(f"Ingredient Multi-Label Classification:")
    output_log.append(f"  Accuracy:  {100 * accuracy:.2f}%")
    output_log.append(f"  Precision: {precision:.4f}")
    output_log.append(f"  Recall:    {recall:.4f}")
    output_log.append(f"  F1-Score:  {f1:.4f}")
    output_log.append(f"  Thresholds: {threshold_desc}")

    print("\n".join(output_log))

    if output_dir is None:
        parent_dir = os.path.dirname(os.path.abspath(model_path))
        if os.path.basename(parent_dir).startswith('run_'):
            output_dir = os.path.join(config.EVALUATION_LOGS_DIR, os.path.basename(parent_dir))
        else:
            output_dir = 'logs/evaluation'

    os.makedirs(output_dir, exist_ok=True)

    log_file_path = os.path.join(output_dir, f'eval_{split}_{os.path.basename(model_path)}.txt')
    with open(log_file_path, 'w') as f:
        f.write("\n".join(output_log))

    json_file_path = os.path.join(output_dir, f'eval_{split}_{os.path.basename(model_path)}.json')
    json_data = {
        'model_path': model_path,
        'split': split,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'metrics': {
            'ingredient_accuracy': accuracy,
            'ingredient_precision': precision,
            'ingredient_recall': recall,
            'ingredient_f1': f1
        },
        'thresholds': threshold_desc
    }

    with open(json_file_path, 'w') as f:
        json.dump(json_data, f, indent=4)

    print(f"\nResults saved to:\n  Text: {log_file_path}\n  JSON: {json_file_path}")

    return {
        'ingredient_accuracy': accuracy,
        'ingredient_precision': precision,
        'ingredient_recall': recall,
        'ingredient_f1': f1,
        'predictions': {
            'ingredient': all_ingredient_preds
        },
        'targets': {
            'ingredient': all_ingredient_targets
        }
    }


def predict_single_image(model_path, image_path, device='cuda', threshold=0.2):
    """Predict ingredient probabilities for a single image."""
    from PIL import Image
    from dataset import get_transforms

    device = torch.device(device if torch.cuda.is_available() else 'cpu')

    # Load ingredient names
    with open(config.PROCESSED_INGREDIENT_VOCAB, 'r') as f:
        vocab = json.load(f)
    id_to_name = {idx: name for name, idx in vocab.items()}

    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    backbone = checkpoint.get('backbone', 'resnet50')
    model = get_model(backbone=backbone, pretrained=False, device=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    image = Image.open(image_path).convert('RGB')
    transform = get_transforms('val')
    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        ingredient_output = model(image_tensor)
        ingredient_probs = torch.sigmoid(ingredient_output[0]).cpu().numpy()
        ingredient_preds = (ingredient_probs > threshold).astype(int)

    detected = [(ing_id, ingredient_probs[ing_id])
                for ing_id, flag in enumerate(ingredient_preds) if flag == 1]
    detected.sort(key=lambda x: x[1], reverse=True)

    print(f"\nPredictions for: {image_path}")
    print("="*70)
    if detected:
        for ing_id, prob in detected[:20]:
            name = id_to_name.get(ing_id, f"id_{ing_id}")
            print(f"  - {name}: {100*prob:.1f}%")
    else:
        print("  No ingredients above threshold")

    return {
        'ingredients': [(id_to_name.get(ing_id, f"id_{ing_id}"), prob)
                        for ing_id, prob in detected]
    }


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Evaluate food classification model')
    parser.add_argument('--model', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--split', type=str, default='test',
                       choices=['train', 'val', 'test'],
                       help='Dataset split to evaluate on')
    parser.add_argument('--image', type=str, default=None,
                       help='Path to single image for prediction')
    parser.add_argument('--tune-thresholds', action='store_true',
                       help='Tune per-class thresholds on the given split and save JSON')
    parser.add_argument('--thresholds', type=str, default=None,
                       help='Path to JSON file with per-class thresholds to apply')
    parser.add_argument('--min-precision', type=float, default=0.05,
                       help='Minimum precision constraint when tuning per-class thresholds')
    parser.add_argument('--beta', type=float, default=0.7,
                       help='F-beta parameter (beta<1 favors precision) used for threshold tuning')
    
    args = parser.parse_args()
    
    if args.image:
        predict_single_image(args.model, args.image)
    else:
        evaluate_model(args.model, split=args.split, tune_thresholds=args.tune_thresholds, thresholds_path=args.thresholds, min_precision=args.min_precision, beta=args.beta)
