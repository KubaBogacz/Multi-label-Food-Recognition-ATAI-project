"""Remove sugar, salt, water from dataset and labels"""
import numpy as np
import json
import os
import shutil
from datetime import datetime
import config


def remove_common_ingredients(remove_names=['sugar', 'salt', 'water']):
    """Remove common/useless ingredients from labels and vocab"""
    
    print(f"\n{'='*80}")
    print("REMOVING COMMON INGREDIENTS FROM DATASET")
    print(f"{'='*80}\n")
    
    # Load vocab
    vocab_path = config.PROCESSED_INGREDIENT_VOCAB
    with open(vocab_path, 'r') as f:
        vocab = json.load(f)
    
    print(f"Original vocab size: {len(vocab)}")
    
    # Find IDs to remove
    remove_ids = []
    for name, idx in vocab.items():
        if name.lower() in [n.lower() for n in remove_names]:
            remove_ids.append(idx)
            print(f"Found: '{name}' (id={idx})")
    
    if not remove_ids:
        print(f"No matching ingredients found. Looking for: {remove_names}")
        return
    
    remove_ids = sorted(remove_ids)
    print(f"\nRemoving {len(remove_ids)} ingredients: {remove_ids}")
    
    # Create backup
    backup_dir = os.path.join(config.PROCESSED_DIR, f'backup_{datetime.now().strftime("%Y%m%d_%H%M%S")}')
    os.makedirs(backup_dir, exist_ok=True)
    shutil.copy(vocab_path, os.path.join(backup_dir, 'ingredient_vocab_pruned.json.bak'))
    print(f"\nBacked up original vocab to: {backup_dir}")
    
    # Load labels
    labels_full_path = config.PROCESSED_LABELS_FULL
    labels_pruned_path = config.PROCESSED_LABELS
    
    labels_full = np.load(labels_full_path)
    labels_pruned = np.load(labels_pruned_path)
    
    shutil.copy(labels_full_path, os.path.join(backup_dir, 'labels.npy.bak'))
    shutil.copy(labels_pruned_path, os.path.join(backup_dir, 'labels_pruned.npy.bak'))
    print(f"Backed up label files to: {backup_dir}")
    print(f"labels_full shape: {labels_full.shape}, labels_pruned shape: {labels_pruned.shape}")
    
    # Remove columns from labels_full
    keep_mask_full = np.ones(labels_full.shape[1], dtype=bool)
    keep_mask_full[remove_ids] = False
    labels_full_filtered = labels_full[:, keep_mask_full]
    
    # For pruned labels: need to identify which of the remove_ids were in the pruned set
    # The pruned vocab might not include all ingredients, so we need to find which to remove
    pruned_remove_ids = [idx for idx in remove_ids if idx < labels_pruned.shape[1]]
    
    if pruned_remove_ids:
        keep_mask_pruned = np.ones(labels_pruned.shape[1], dtype=bool)
        keep_mask_pruned[pruned_remove_ids] = False
        labels_pruned_filtered = labels_pruned[:, keep_mask_pruned]
    else:
        labels_pruned_filtered = labels_pruned.copy()
    
    print(f"\nLabels shape before: {labels_full.shape} -> after: {labels_full_filtered.shape}")
    print(f"Pruned labels shape before: {labels_pruned.shape} -> after: {labels_pruned_filtered.shape}")
    
    # Create new vocab with re-indexed IDs
    new_vocab = {}
    new_id = 0
    old_to_new = {}
    
    for name, old_id in sorted(vocab.items(), key=lambda x: x[1]):
        if old_id not in remove_ids:
            new_vocab[name] = new_id
            old_to_new[old_id] = new_id
            new_id += 1
    
    print(f"\nNew vocab size: {len(new_vocab)}")
    print(f"Removed {len(vocab) - len(new_vocab)} ingredients")
    
    # Save new files
    np.save(labels_full_path, labels_full_filtered)
    np.save(labels_pruned_path, labels_pruned_filtered)
    print(f"\nSaved filtered labels back to original paths")
    
    with open(vocab_path, 'w') as f:
        json.dump(new_vocab, f, indent=2)
    print(f"Saved new vocab to: {vocab_path}")
    
    # Print summary
    print(f"\n{'='*80}")
    print("SUMMARY")
    print(f"{'='*80}")
    print(f"Removed ingredients: {[name for name, idx in vocab.items() if idx in remove_ids]}")
    print(f"Remaining ingredients: {len(new_vocab)}")
    print(f"New ingredient sample:")
    for i, (name, idx) in enumerate(list(new_vocab.items())[:5]):
        print(f"  {i+1}. '{name}' (new_id={idx})")
    
    print(f"\nBackup location: {backup_dir}")
    print(f"To restore, copy files from backup back to {config.PROCESSED_DIR}")
    print(f"\n{'='*80}\n")


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Remove common ingredients from dataset')
    parser.add_argument('--ingredients', type=str, nargs='+', 
                       default=['sugar', 'salt', 'water'],
                       help='Ingredient names to remove')
    
    args = parser.parse_args()
    
    remove_common_ingredients(remove_names=args.ingredients)
