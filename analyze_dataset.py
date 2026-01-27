import matplotlib.pyplot as plt
#!/usr/bin/env python
"""Analyze dataset imbalance."""
import numpy as np
import os
import config

import json
# Load pruned ingredient names from processed vocab
ingredient_vocab_path = os.path.join('data', 'processed', 'ingredient_vocab_pruned.json')
with open(ingredient_vocab_path, 'r', encoding='utf-8') as f:
    vocab = json.load(f)
# Reverse mapping: idx -> name
ingredient_names = {idx: name for name, idx in vocab.items()}

# Load labels
labels_path = config.PROCESSED_LABELS if os.path.exists(config.PROCESSED_LABELS) else config.PROCESSED_LABELS_FULL
labels = np.load(labels_path, mmap_mode='r')


if labels_path == config.PROCESSED_LABELS:
    print("Analyzing pruned labels (labels_pruned.npy)")
else:
    print("Analyzing full labels (labels.npy)")
print(f"Labels shape: {labels.shape}")
print(f"Total samples: {labels.shape[0]}")
print(f"Total ingredients: {labels.shape[1]}")
print()

# Count positives per ingredient
pos_counts = labels.sum(axis=0)
neg_counts = labels.shape[0] - pos_counts

print("Ingredient distribution (sorted by frequency):")
print("=" * 60)

# Sort by frequency descending
sorted_idx = np.argsort(-pos_counts)


print(f"{'Rank':<6} {'Ingredient':<25} {'Positives':<12} {'Negatives':<12} {'Ratio (%)':<12}")
print("-" * 80)

# Collect distribution data for saving
distribution_rows = []
for rank, idx in enumerate(sorted_idx, 1):
    pos = int(pos_counts[idx])
    neg = int(neg_counts[idx])
    ratio = (pos / labels.shape[0]) * 100
    name = ingredient_names.get(idx, f'Ingredient {idx}')
    distribution_rows.append([rank, idx, name, pos, neg, ratio])
    if rank <= 20:
        print(f"{rank:<6} {name:<25} {pos:<12} {neg:<12} {ratio:<12.2f}%")

# Save full distribution to CSV
import csv
output_csv = 'dataset_distribution_analysis.csv'
with open(output_csv, 'w', newline='', encoding='utf-8') as f:
    writer = csv.writer(f)
    writer.writerow(['Rank', 'Ingredient Index', 'Ingredient Name', 'Positives', 'Negatives', 'Ratio (%)'])
    writer.writerows(distribution_rows)



# Plot all four graphs in one figure
import matplotlib.gridspec as gridspec

# Prepare variables for all plots
top_n = 20
top_names = [row[2] for row in distribution_rows[:top_n]]
top_counts = [row[3] for row in distribution_rows[:top_n]]
rare_names = [row[2] for row in distribution_rows[-top_n:]]
rare_counts = [row[3] for row in distribution_rows[-top_n:]]
all_names = [row[2] for row in distribution_rows]
all_counts = [row[3] for row in distribution_rows]
samples_per_image = labels.sum(axis=1)

fig = plt.figure(figsize=(18, 14))
gs = gridspec.GridSpec(2, 2)

# Top 20 most common ingredients
ax1 = fig.add_subplot(gs[0, 0])
ax1.bar(top_names, top_counts, color='skyblue')
ax1.set_xticklabels(top_names, rotation=75, ha='right', fontsize=8)
ax1.set_title('Top 20 Most Common Ingredients')
ax1.set_ylabel('Number of Positive Samples')

# Top 20 rarest ingredients
ax2 = fig.add_subplot(gs[0, 1])
ax2.bar(rare_names, rare_counts, color='salmon')
ax2.set_xticklabels(rare_names, rotation=75, ha='right', fontsize=8)
ax2.set_title('Top 20 Rarest Ingredients')
ax2.set_ylabel('Number of Positive Samples')

# Full ingredient frequency distribution
ax3 = fig.add_subplot(gs[1, 0])
ax3.bar(range(len(all_names)), all_counts, color='gray')
ax3.set_title('Full Ingredient Frequency Distribution')
ax3.set_xlabel('Ingredient Index (sorted by frequency)')
ax3.set_ylabel('Number of Positive Samples')

# Ingredients per image distribution
ax4 = fig.add_subplot(gs[1, 1])
ax4.hist(samples_per_image, bins=30, color='mediumseagreen', edgecolor='black')
ax4.set_title('Ingredients per Image Distribution')
ax4.set_xlabel('Number of Ingredients per Image')
ax4.set_ylabel('Number of Images')

plt.tight_layout()
plt.savefig('dataset_distribution_analysis.png')
plt.close()

print("All four plots saved together as dataset_distribution_analysis.png")

print()
print("Least common ingredients:")
print("-" * 80)
for rank, idx in enumerate(sorted_idx[-10:], 1):
    pos = int(pos_counts[idx])
    neg = int(neg_counts[idx])
    ratio = (pos / labels.shape[0]) * 100
    name = ingredient_names.get(idx, f'Ingredient {idx}')
    print(f"{rank:<6} {name:<25} {pos:<12} {neg:<12} {ratio:<12.2f}%")

print()
print("Summary Statistics:")
print("-" * 60)
print(f"Mean positives per ingredient: {pos_counts.mean():.2f}")
print(f"Median positives per ingredient: {np.median(pos_counts):.2f}")
print(f"Min positives: {pos_counts.min():.0f}")
print(f"Max positives: {pos_counts.max():.0f}")
print(f"Std dev: {pos_counts.std():.2f}")
print()

# Samples per ingredient per sample
samples_per_image = labels.sum(axis=1)
print(f"Ingredients per sample:")
print(f"  Mean: {samples_per_image.mean():.2f}")
print(f"  Median: {np.median(samples_per_image):.2f}")
print(f"  Min: {samples_per_image.min():.0f}")
print(f"  Max: {samples_per_image.max():.0f}")

# Imbalance ratio
print()
print(f"Class imbalance (max_pos / min_pos): {pos_counts.max() / (pos_counts.min() + 1e-6):.1f}x")
