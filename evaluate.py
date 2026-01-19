"""Evaluation and inference script"""
import os
import json
from datetime import datetime
import torch
import numpy as np
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

import config
from dataset import get_dataloader, ISIAFoodDataset
from model import get_model


def evaluate_model(model_path, split='test', device='cuda', output_dir=None):
    """Evaluate model on test set"""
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
    
    # Predictions
    all_class_preds = []
    all_class_targets = []
    all_ingredient_preds = []
    all_ingredient_targets = []
    
    print(f"\nEvaluating on {len(dataset)} samples...")
    with torch.no_grad():
        for batch in tqdm(dataloader):
            images = batch['image'].to(device)
            class_labels = batch['class_id'].cpu().numpy()
            ingredient_labels = batch['ingredient_labels'].cpu().numpy()
            
            # Forward pass
            class_output, ingredient_output = model(images)
            
            # Get predictions
            _, class_preds = torch.max(class_output, 1)
            class_preds = class_preds.cpu().numpy()
            # Apply sigmoid to ingredient logits to get probabilities
            ingredient_preds = torch.sigmoid(ingredient_output).cpu().numpy()
            
            all_class_preds.extend(class_preds)
            all_class_targets.extend(class_labels)
            all_ingredient_preds.append(ingredient_preds)
            all_ingredient_targets.append(ingredient_labels)
    
    # Convert to arrays
    all_class_preds = np.array(all_class_preds)
    all_class_targets = np.array(all_class_targets)
    all_ingredient_preds = np.vstack(all_ingredient_preds)
    all_ingredient_targets = np.vstack(all_ingredient_targets)
    
    # Compute metrics
    print("\n" + "="*70)
    print("EVALUATION RESULTS")
    print("="*70)
    
    # Class classification accuracy
    class_accuracy = 100 * np.mean(all_class_preds == all_class_targets)
    print(f"\nFood Class Classification Accuracy: {class_accuracy:.2f}%")
    
    # Top-5 accuracy
    # Note: This would require access to top-5 predictions, simplified here
    
    # Ingredient classification metrics
    ingredient_preds_binary = (all_ingredient_preds > 0.5).astype(int)
    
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
    output_log.append(f"Food Class Classification Accuracy: {class_accuracy:.2f}%")
    output_log.append(f"Ingredient Multi-Label Classification:")
    output_log.append(f"  Accuracy:  {100 * accuracy:.2f}%")
    output_log.append(f"  Precision: {precision:.4f}")
    output_log.append(f"  Recall:    {recall:.4f}")
    output_log.append(f"  F1-Score:  {f1:.4f}")

    # Print to console
    print("\n".join(output_log))
    
    # Per-class metrics
    print(f"\nTop-5 Best Classified Food Classes:")
    class_names = dataset.class_names
    per_class_correct = {}
    for i in range(config.NUM_CLASSES):
        mask = all_class_targets == i
        if np.sum(mask) > 0:
            per_class_correct[i] = np.mean(all_class_preds[mask] == i)
    
    sorted_classes = sorted(per_class_correct.items(), key=lambda x: x[1], reverse=True)
    for class_id, acc in sorted_classes[:5]:
        print(f"  {class_names[class_id]}: {100*acc:.2f}%")
    
    print(f"\nTop-5 Worst Classified Food Classes:")
    for class_id, acc in sorted_classes[-5:]:
        print(f"  {class_names[class_id]}: {100*acc:.2f}%")
    
    # NEW CODE: Save results to file
    if output_dir is None:
        # Try to infer if model is in a run directory
        parent_dir = os.path.dirname(os.path.abspath(model_path))
        if os.path.basename(parent_dir).startswith('run_'):
            output_dir = os.path.join(config.EVALUATION_LOGS_DIR, os.path.basename(parent_dir))
        else:
            output_dir = 'logs/evaluation'
            
    os.makedirs(output_dir, exist_ok=True)
    
    # Save text log
    log_file_path = os.path.join(output_dir, f'eval_{split}_{os.path.basename(model_path)}.txt')
    with open(log_file_path, 'w') as f:
        f.write("\n".join(output_log))
        f.write("\n\nTop-5 Best Classified Food Classes:\n")
        for class_id, acc in sorted_classes[:5]:
            f.write(f"  {class_names[class_id]}: {100*acc:.2f}%\n")
            
    # Save JSON log (Structured Data)
    json_file_path = os.path.join(output_dir, f'eval_{split}_{os.path.basename(model_path)}.json')
    json_data = {
        'model_path': model_path,
        'split': split,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'metrics': {
            'class_accuracy': class_accuracy,
            'ingredient_accuracy': accuracy,
            'ingredient_precision': precision,
            'ingredient_recall': recall,
            'ingredient_f1': f1
        },
        'per_class_accuracy': {class_names[c]: acc for c, acc in sorted_classes}
    }
    
    with open(json_file_path, 'w') as f:
        json.dump(json_data, f, indent=4)
            
    print(f"\nResults saved to:\n  Text: {log_file_path}\n  JSON: {json_file_path}")

    return {
        'class_accuracy': class_accuracy,
        'ingredient_accuracy': accuracy,
        'ingredient_precision': precision,
        'ingredient_recall': recall,
        'ingredient_f1': f1,
        'predictions': {
            'class': all_class_preds,
            'ingredient': all_ingredient_preds
        },
        'targets': {
            'class': all_class_targets,
            'ingredient': all_ingredient_targets
        }
    }


def predict_single_image(model_path, image_path, device='cuda'):
    """Predict food class and ingredients for a single image"""
    from PIL import Image
    from dataset import get_transforms
    
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    
    # Load model
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    backbone = checkpoint.get('backbone', 'resnet50')
    model = get_model(backbone=backbone, pretrained=False, device=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # Load and preprocess image
    image = Image.open(image_path).convert('RGB')
    transform = get_transforms('val')
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    # Load metadata
    dataset = ISIAFoodDataset('train')  # Just to get class/ingredient names
    
    # Predict
    with torch.no_grad():
        class_output, ingredient_output = model(image_tensor)
        
        # Get class prediction
        class_probs = torch.softmax(class_output, dim=1)[0]
        top5_probs, top5_indices = torch.topk(class_probs, 5)
        
        # Get ingredient predictions (apply sigmoid to logits)
        ingredient_probs = torch.sigmoid(ingredient_output[0]).cpu().numpy()
        ingredient_preds = (ingredient_probs > 0.5).astype(int)
    
    # Print results
    print(f"\nPredictions for: {image_path}")
    print("="*70)
    print("\nTop 5 Food Classes:")
    for i, (prob, idx) in enumerate(zip(top5_probs, top5_indices)):
        class_name = dataset.class_names[idx.item()]
        print(f"  {i+1}. {class_name}: {100*prob.item():.2f}%")
    
    print("\nDetected Ingredients:")
    detected_ingredients = [(i, ingredient_probs[i]) for i in range(len(ingredient_preds)) 
                           if ingredient_preds[i] == 1]
    
    if detected_ingredients:
        detected_ingredients.sort(key=lambda x: x[1], reverse=True)
        for ing_id, prob in detected_ingredients[:20]:  # Show top 20
            ing_name = dataset.ingredient_names[ing_id]
            print(f"  - {ing_name} ({100*prob:.1f}%)")
    else:
        print("  No ingredients detected")
    
    return {
        'top_classes': [(dataset.class_names[idx.item()], prob.item()) 
                       for prob, idx in zip(top5_probs, top5_indices)],
        'ingredients': [(dataset.ingredient_names[ing_id], prob) 
                       for ing_id, prob in detected_ingredients]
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
    
    args = parser.parse_args()
    
    if args.image:
        predict_single_image(args.model, args.image)
    else:
        evaluate_model(args.model, split=args.split)
