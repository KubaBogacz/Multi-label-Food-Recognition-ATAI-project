"""Training script for multi-label food classification"""
import os
import sys
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
import numpy as np
from tqdm import tqdm
import json
from datetime import datetime

import config
from dataset import get_dataloader
from model import get_model, CombinedLoss


class Logger:
    """Enhanced logger that writes to both console and file with timestamps"""
    
    def __init__(self, log_file):
        self.terminal = sys.stdout
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        self.log = open(log_file, 'a')
        self.log_file = log_file
        # Write header
        self.log.write(f"\n{'='*80}\n")
        self.log.write(f"Training session started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        self.log.write(f"{'='*80}\n\n")
        self.log.flush()
    
    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()
    
    def flush(self):
        self.terminal.flush()
        self.log.flush()
    
    def close(self):
        self.log.write(f"\n{'='*80}\n")
        self.log.write(f"Training session ended: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        self.log.write(f"{'='*80}\n\n")
        self.log.close()
        sys.stdout = self.terminal


class MetricsTracker:
    """Track and compute metrics during training"""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.class_correct = 0
        self.class_total = 0
        self.ingredient_predictions = []
        self.ingredient_targets = []
        self.total_loss = 0
        self.class_loss = 0
        self.ingredient_loss = 0
        self.batches = 0
    
    def update(self, class_output, ingredient_output, class_target, ingredient_target, 
               total_loss, class_loss, ingredient_loss):
        # Class accuracy
        _, predicted = torch.max(class_output, 1)
        self.class_correct += (predicted == class_target).sum().item()
        self.class_total += class_target.size(0)
        
        # Store ingredient predictions for later metric computation
        # Apply sigmoid to convert logits to probabilities
        self.ingredient_predictions.append(torch.sigmoid(ingredient_output).detach().cpu().numpy())
        self.ingredient_targets.append(ingredient_target.detach().cpu().numpy())
        
        # Losses
        self.total_loss += total_loss.item()
        self.class_loss += class_loss.item()
        self.ingredient_loss += ingredient_loss.item()
        self.batches += 1
    
    def get_metrics(self):
        # Class accuracy
        class_accuracy = 100 * self.class_correct / self.class_total if self.class_total > 0 else 0
        
        # Average losses
        avg_total_loss = self.total_loss / self.batches if self.batches > 0 else 0
        avg_class_loss = self.class_loss / self.batches if self.batches > 0 else 0
        avg_ingredient_loss = self.ingredient_loss / self.batches if self.batches > 0 else 0
        
        # Ingredient metrics (F1, precision, recall)
        if len(self.ingredient_predictions) > 0:
            pred = np.vstack(self.ingredient_predictions)
            target = np.vstack(self.ingredient_targets)
            
            # Threshold predictions at 0.5
            pred_binary = (pred > 0.5).astype(int)
            
            # Compute metrics
            tp = np.sum(pred_binary * target)
            fp = np.sum(pred_binary * (1 - target))
            fn = np.sum((1 - pred_binary) * target)
            
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        else:
            precision, recall, f1 = 0, 0, 0
        
        return {
            'loss': avg_total_loss,
            'class_loss': avg_class_loss,
            'ingredient_loss': avg_ingredient_loss,
            'class_accuracy': class_accuracy,
            'ingredient_precision': precision,
            'ingredient_recall': recall,
            'ingredient_f1': f1
        }


def mixup_data(x, y_class, y_ing, alpha=1.0, device='cuda'):
    """Returns mixed inputs, pairs of targets, and lambda"""
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1

    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(device)

    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_class_a, y_class_b = y_class, y_class[index]
    y_ing_a, y_ing_b = y_ing, y_ing[index, :]
    return mixed_x, y_class_a, y_class_b, y_ing_a, y_ing_b, lam


def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    metrics = MetricsTracker()
    
    pbar = tqdm(dataloader, desc='Training', file=sys.__stdout__)
    for batch in pbar:
        images = batch['image'].to(device)
        class_labels = batch['class_id'].to(device)
        ingredient_labels = batch['ingredient_labels'].to(device)
        
        # Apply Mixup (50% chance or always, let's do always for simplicity if alpha > 0)
        # Note: Mixup modifies the loss calculation
        if config.MIXUP_ALPHA > 0:
            images, class_a, class_b, ing_a, ing_b, lam = mixup_data(
                images, class_labels, ingredient_labels, config.MIXUP_ALPHA, device
            )
            
            # Forward pass
            class_output, ingredient_output = model(images)
            
            # Loss calculation for mixed targets
            # We need to manually calculate weighted loss for both targets
            # Since CombinedLoss encapsulates logic, we call it twice and mix
            loss_a, class_loss_a, ing_loss_a = criterion(class_output, ingredient_output, class_a, ing_a)
            loss_b, class_loss_b, ing_loss_b = criterion(class_output, ingredient_output, class_b, ing_b)
            
            total_loss = lam * loss_a + (1 - lam) * loss_b
            class_loss = lam * class_loss_a + (1 - lam) * class_loss_b
            ingredient_loss = lam * ing_loss_a + (1 - lam) * ing_loss_b
            
            # For metrics, we just use the first set of labels (approximate) 
            # or skip metric update for mixed batch. 
            # Better to not track accuracy during training with mixup as it's confusing.
            # We will use class_a for rough estimation
            target_class = class_a
            target_ing = ing_a 
        else:
            # Standard training
            class_output, ingredient_output = model(images)
            total_loss, class_loss, ingredient_loss = criterion(
                class_output, ingredient_output, class_labels, ingredient_labels
            )
            target_class = class_labels
            target_ing = ingredient_labels
        
        # Backward pass
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
        
        # Update metrics
        metrics.update(class_output, ingredient_output, target_class, target_ing,
                      total_loss, class_loss, ingredient_loss)
        
        # Update progress bar
        pbar.set_postfix({'loss': f'{total_loss.item():.4f}'})
    
    return metrics.get_metrics()


def validate(model, dataloader, criterion, device):
    """Validate the model"""
    model.eval()
    metrics = MetricsTracker()
    
    with torch.no_grad():
        pbar = tqdm(dataloader, desc='Validation', file=sys.__stdout__)
        for batch in pbar:
            images = batch['image'].to(device)
            class_labels = batch['class_id'].to(device)
            ingredient_labels = batch['ingredient_labels'].to(device)
            
            # Forward pass
            class_output, ingredient_output = model(images)
            total_loss, class_loss, ingredient_loss = criterion(
                class_output, ingredient_output, class_labels, ingredient_labels
            )
            
            # Update metrics
            metrics.update(class_output, ingredient_output, class_labels, ingredient_labels,
                          total_loss, class_loss, ingredient_loss)
            
            pbar.set_postfix({'loss': f'{total_loss.item():.4f}'})
    
    return metrics.get_metrics()


def train(backbone='efficientnet_b0', num_epochs=None, resume_from=None, freeze_backbone=False, use_pos_weight=True, learning_rate=None):
    """Main training function"""
    
    # Setup logging
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # Create run specific checkpoint directory
    run_checkpoints_dir = os.path.join(config.CHECKPOINTS_DIR, f'run_{backbone}_{timestamp}')
    os.makedirs(run_checkpoints_dir, exist_ok=True)
    
    epochs_str = f"{num_epochs if num_epochs else config.NUM_EPOCHS}epochs"
    log_filename = f'training_{backbone}_{epochs_str}_{timestamp}.log'
    log_path = os.path.join(config.TRAINING_LOGS_DIR, log_filename)
    logger = Logger(log_path)
    sys.stdout = logger
    sys.stderr = logger
    
    print(f"Training log: {log_path}")
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    if num_epochs is None:
        num_epochs = config.NUM_EPOCHS
    
    if learning_rate is None:
        learning_rate = config.LEARNING_RATE
    
    # Create dataloaders
    print("\nLoading datasets...")
    train_loader = get_dataloader('train')
    val_loader = get_dataloader('val')
    
    # Create model
    print(f"\nCreating model with backbone: {backbone}")
    if freeze_backbone:
        print("Backbone weights frozen - training heads only")
    model = get_model(backbone=backbone, pretrained=True, freeze_backbone=freeze_backbone, device=device)
    
    # Loss and optimizer
    pos_weight = None
    if use_pos_weight:
        print("\nComputing pos_weight for ingredient class imbalance...")
        # Check if allergen-weighted loss is enabled
        if getattr(config, 'USE_ALLERGEN_WEIGHTED_LOSS', False):
            from model import compute_allergen_pos_weight
            allergen_boost = getattr(config, 'ALLERGEN_WEIGHT_BOOST', 3.0)
            pos_weight = compute_allergen_pos_weight(allergen_boost=allergen_boost).to(device)
            print(f"✓ Allergen-weighted pos_weight computed (boost={allergen_boost}x)")
        else:
            from model import compute_pos_weight
            pos_weight = compute_pos_weight().to(device)
        print(f"✓ pos_weight: min={pos_weight.min():.2f}, max={pos_weight.max():.2f}, mean={pos_weight.mean():.2f}")
    
    criterion = CombinedLoss(class_weight=1.0, ingredient_weight=1.0, pos_weight=pos_weight)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=config.WEIGHT_DECAY)
    scheduler = ReduceLROnPlateau(
        optimizer, mode='min', factor=config.REDUCE_LR_FACTOR,
        patience=config.REDUCE_LR_PATIENCE
    )
    
    # Resume from checkpoint if specified
    start_epoch = 0
    best_val_loss = float('inf')
    history = {'train': [], 'val': []}
    
    if resume_from and os.path.exists(resume_from):
        print(f"\nResuming from checkpoint: {resume_from}")
        checkpoint = torch.load(resume_from, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_val_loss = checkpoint['best_val_loss']
        history = checkpoint.get('history', history)
    
    # Training loop
    print(f"\nStarting training for {num_epochs} epochs...")
    patience_counter = 0
    
    for epoch in range(start_epoch, num_epochs):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch+1}/{num_epochs}")
        print(f"{'='*60}")
        
        # Train
        train_metrics = train_epoch(model, train_loader, criterion, optimizer, device)
        
        # Validate
        val_metrics = validate(model, val_loader, criterion, device)
        
        # Update learning rate
        scheduler.step(val_metrics['loss'])
        
        # Save metrics
        history['train'].append(train_metrics)
        history['val'].append(val_metrics)
        
        # Print metrics
        print(f"\nTrain - Loss: {train_metrics['loss']:.4f}, "
              f"Class Acc: {train_metrics['class_accuracy']:.2f}%, "
              f"Ingredient F1: {train_metrics['ingredient_f1']:.4f}")
        print(f"Val   - Loss: {val_metrics['loss']:.4f}, "
              f"Class Acc: {val_metrics['class_accuracy']:.2f}%, "
              f"Ingredient F1: {val_metrics['ingredient_f1']:.4f}")
        
        # Save checkpoint
        checkpoint_path = os.path.join(
            run_checkpoints_dir,
            f'checkpoint_epoch_{epoch+1}.pth'
        )
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'train_metrics': train_metrics,
            'val_metrics': val_metrics,
            'best_val_loss': best_val_loss,
            'history': history,
            'run_dir': run_checkpoints_dir # Store where this belongs
        }, checkpoint_path)
        
        # Save best model
        if val_metrics['loss'] < best_val_loss:
            best_val_loss = val_metrics['loss']
            
            # Save to global best
            best_model_path = os.path.join(config.MODELS_DIR, 'best_model.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_metrics': val_metrics,
                'backbone': backbone
            }, best_model_path)
            
            # Also save to run dir
            best_model_run_path = os.path.join(run_checkpoints_dir, 'best_model.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_metrics': val_metrics,
                'backbone': backbone
            }, best_model_run_path)
            
            print(f"Saved best model with val loss: {best_val_loss:.4f}")
            patience_counter = 0
        else:
            patience_counter += 1
        
        # Early stopping
        if patience_counter >= config.EARLY_STOPPING_PATIENCE:
            print(f"\nEarly stopping triggered after {epoch+1} epochs")
            break
    
    # Save training history with timestamp
    history_filename = f'training_history_{backbone}_{timestamp}.json'
    history_path = os.path.join(config.TRAINING_LOGS_DIR, history_filename)
    
    # Save to central logs
    with open(history_path, 'w') as f:
        json.dump({
            'backbone': backbone,
            'num_epochs': epoch + 1,
            'best_val_loss': best_val_loss,
            'timestamp': timestamp,
            'history': history,
            'run_dir': run_checkpoints_dir
        }, f, indent=4)
        
    # Save copy to run directory for self-containment
    run_history_path = os.path.join(run_checkpoints_dir, 'training_history.json')
    with open(run_history_path, 'w') as f:
        json.dump({
            'backbone': backbone,
            'num_epochs': epoch + 1,
            'best_val_loss': best_val_loss,
            'timestamp': timestamp,
            'history': history
        }, f, indent=4)
    
    print(f"\nTraining completed! Best validation loss: {best_val_loss:.4f}")
    print(f"Training history saved to:\n  {history_path}\n  {run_history_path}")
    
    # Close logger
    logger.close()
    
    return model, history


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Train food classification model')
    parser.add_argument('--backbone', type=str, default='efficientnet_b0',
                       choices=['resnet50', 'resnet101', 'efficientnet_b0'],
                       help='Backbone architecture')
    parser.add_argument('--epochs', type=int, default=None,
                       help='Number of epochs to train')
    parser.add_argument('--lr', type=float, default=None,
                       help='Learning rate (default: from config.py)')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint to resume from')
    parser.add_argument('--freeze-backbone', action='store_true',
                       help='Freeze backbone weights (train heads only)')
    parser.add_argument('--no-pos-weight', action='store_true',
                       help='Disable pos_weight for ingredient loss')
    
    args = parser.parse_args()
    
    train(
        backbone=args.backbone, 
        num_epochs=args.epochs, 
        resume_from=args.resume,
        freeze_backbone=args.freeze_backbone,
        use_pos_weight=not args.no_pos_weight,
        learning_rate=args.lr
    )
