"""
Script to evaluate all checkpoints in a directory and generate a unified report.
"""
import os
import glob
import re
import json
import argparse
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

import config
from evaluate import evaluate_model

def get_epoch_from_filename(filename):
    """Extract epoch number from filename like 'checkpoint_epoch_5.pth'"""
    match = re.search(r'checkpoint_epoch_(\d+).pth', filename)
    if match:
        return int(match.group(1))
    return -1

def find_latest_training_history():
    """Find the most recent training history JSON file"""
    files = glob.glob(os.path.join(config.TRAINING_LOGS_DIR, 'training_history_*.json'))
    if not files:
        return None
    return max(files, key=os.path.getctime)

def plot_metrics(df, history_data=None, output_dir='plots/evaluation'):
    """Plot validation vs test metrics"""
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    sns.set_style("whitegrid")
    
    # 1. Class Accuracy and Ingredient F1
    plt.figure(figsize=(12, 6))
    
    # Test metrics (from checkpoints)
    plt.plot(df['epoch'], df['class_accuracy'], 'o-', label='Test Class Acc', color='blue')
    plt.plot(df['epoch'], df['ingredient_f1'] * 100, 's-', label='Test Ingr F1', color='green')
    
    # Validation/Train metrics (from history if available)
    if history_data:
        history = history_data.get('history', {})
        val_hist = history.get('val', [])
        train_hist = history.get('train', [])
        
        epochs = range(1, len(val_hist) + 1)
        
        # Extract metrics
        val_acc = [x.get('class_accuracy', 0) for x in val_hist]
        val_f1 = [x.get('ingredient_f1', 0) * 100 for x in val_hist]
        
        plt.plot(epochs, val_acc, '--', label='Val Class Acc', color='lightblue', alpha=0.7)
        plt.plot(epochs, val_f1, '--', label='Val Ingr F1', color='lightgreen', alpha=0.7)
        
    plt.xlabel('Epoch')
    plt.ylabel('Score (%)')
    plt.title('Model Performance: Validation vs Test')
    plt.legend()
    plt.grid(True)
    
    plot_path = os.path.join(output_dir, f'performance_comparison_{timestamp}.png')
    plt.savefig(plot_path)
    print(f"Plot saved to: {plot_path}")
    plt.close()

def get_latest_run_dir(base_dir):
    """Find the latest run directory in base_dir"""
    # pattern: run_BACKBONE_TIMESTAMP or just folders in general
    items = glob.glob(os.path.join(base_dir, '*'))
    # Filter for directories that start with run_
    runs = [d for d in items if os.path.isdir(d) and os.path.basename(d).startswith('run_')]
    
    if not runs:
        return None
    # Sort by creation time (newest last) or name if format is reliable
    # Let's use getctime for robustness
    return max(runs, key=os.path.getctime)

def main():
    parser = argparse.ArgumentParser(description='Evaluate all checkpoints in a directory')
    parser.add_argument('--run_dir', type=str, default=None,
                       help='Specifically evaluate this run directory (e.g. checkpoints/run_...)')
    parser.add_argument('--checkpoints_dir', type=str, default=config.CHECKPOINTS_DIR,
                       help='Base checkpoints directory to search for runs if --run_dir is not set')
    parser.add_argument('--split', type=str, default='test',
                       help='Dataset split to evaluate on')
    
    args = parser.parse_args()
    
    # Determine directory to search
    target_dir = args.run_dir
    run_name = None
    
    if target_dir is None:
        # Default behavior: Find newest run in checkpoints_dir
        print(f"No specified run. Searching for latest run in {args.checkpoints_dir}...")
        latest = get_latest_run_dir(args.checkpoints_dir)
        if latest:
             target_dir = latest
             run_name = os.path.basename(target_dir) # e.g. run_resnet50_20260119_120000
             print(f"Found latest run: {target_dir}")
        else:
             print(f"No runs found in {args.checkpoints_dir}. Please run training first.")
             return
    else:
        run_name = os.path.basename(os.path.normpath(target_dir))
        
    print(f"Target Directory: {target_dir}")
    print(f"Run Name (Tag): {run_name}")
    
    # Find checkpoints
    pattern = os.path.join(target_dir, 'checkpoint_epoch_*.pth')
    checkpoint_files = glob.glob(pattern)
        
    if not checkpoint_files:
        print(f"No checkpoints found in {target_dir}")
        return
        
    # Sort by epoch
    checkpoints = []
    for f in checkpoint_files:
        epoch = get_epoch_from_filename(f)
        if epoch > 0:
            checkpoints.append((epoch, f))
    
    checkpoints.sort(key=lambda x: x[0])
    print(f"Found {len(checkpoints)} checkpoints.")
    
    # Load training history if available
    history_data = None
    
    # Priority 1: Check inside the run directory (new self-contained structure)
    local_history_path = os.path.join(target_dir, 'training_history.json')
    if os.path.exists(local_history_path):
        print(f"Loading history from run directory: {local_history_path}")
        try:
            with open(local_history_path, 'r') as f:
                history_data = json.load(f)
        except Exception as e:
            print(f"Failed to load local history: {e}")

    # Evaluate
    results = []
    print("\nStarting evaluation sequence...")
    print("="*60)
    
    for epoch, checkpoint_path in checkpoints:
        print(f"\nEvaluating Epoch {epoch}...")
        try:
            # Pass strict logging directory for this run
            run_eval_log_dir = os.path.join(config.EVALUATION_LOGS_DIR, run_name)
            metrics = evaluate_model(checkpoint_path, split=args.split, device='cuda', output_dir=run_eval_log_dir)
            
            result_row = {
                'epoch': epoch,
                'checkpoint': os.path.basename(checkpoint_path),
                'class_accuracy': metrics['class_accuracy'],
                'ingredient_accuracy': metrics.get('ingredient_accuracy', 0),
                'ingredient_f1': metrics.get('ingredient_f1', 0),
                'ingredient_precision': metrics.get('ingredient_precision', 0),
                'ingredient_recall': metrics.get('ingredient_recall', 0)
            }
            results.append(result_row)
            
        except Exception as e:
            print(f"Error evaluating epoch {epoch}: {e}")
            import traceback
            traceback.print_exc()
            
    # Create DataFrame
    df = pd.DataFrame(results)
    
    if df.empty:
        print("No results collected.")
        return

    # Save CSV
    os.makedirs(config.EVALUATION_LOGS_DIR, exist_ok=True)
    
    # Use run_name as the tag. Overwrite existing file for this run.
    csv_path = os.path.join(config.EVALUATION_LOGS_DIR, f'test_history_{run_name}.csv')
    
    df.to_csv(csv_path, index=False)
    print(f"\nAll results saved to: {csv_path}")
    
    # Plot
    # Use run_name as folder for plots -> overwrite behaviour inside folder
    plot_output_dir = os.path.join(config.EVALUATION_PLOTS_DIR, run_name)
    plot_metrics(df, history_data, output_dir=plot_output_dir)
    
    # Print summary of best epoch
    best_acc = df.iloc[df['class_accuracy'].argmax()]
    best_f1 = df.iloc[df['ingredient_f1'].argmax()]
    
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"Best Class Accuracy: {best_acc['class_accuracy']:.2f}% (Epoch {best_acc['epoch']})")
    print(f"Best Ingredient F1:  {best_acc['ingredient_f1']:.4f} (Epoch {best_f1['epoch']})")

# Helper to handle open() in different contexts if needed, though standard open is fine
def python_open_helper(file_path):
    return open(file_path, 'r')

if __name__ == '__main__':
    main()
