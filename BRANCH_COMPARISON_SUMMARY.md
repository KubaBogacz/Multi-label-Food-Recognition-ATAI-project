# Branch Comparison: copilot/compare-branch-with-main vs main

**Comparison Date:** 2026-01-25  
**Current Branch:** copilot/compare-branch-with-main  
**Base Branch:** main (commit: 4f73680)

## Overview

This document summarizes all differences between the current branch and the main branch. The current branch contains significant enhancements focused on **allergen detection and safety**, along with code cleanup and dataset improvements.

**Total Changes:**
- **37 files changed**
- **33,704 additions** (+)
- **4,870 deletions** (-)

---

## Key Changes Summary

### 1. 🔴 **Allergen Detection & Safety Features** (NEW)

This is the major focus of this branch - implementing robust allergen detection capabilities.

#### New Files Added:
- **`allergen_detection_summary.txt`** - Comprehensive analysis of allergen detection performance
- **`evaluate_allergens.py`** (936 lines) - Complete allergen evaluation system with metrics for False Negatives/Positives
- **`scripts/allergen_eval_summary.py`** (198 lines) - Script for allergen evaluation summaries
- **`scripts/list_local_allergens.py`** (118 lines) - Lists allergens present in dataset
- **`experiments/allergen_safety/multi_threshold_20260120_223312.json`** - Multi-threshold experiment results
- **`experiments/allergen_safety/multi_threshold_20260120_223312.png`** - Visualization of results
- **`multi_treshold_20260120_223312.json`** - Threshold configuration

#### Allergen-Related Changes in `config.py` (+64 lines):
- Added **`CRITICAL_ALLERGEN_IDS`** dictionary mapping 24 critical allergen ingredients:
  - **Eggs** (FNR: 31.6%) - egg, egg white, egg yolks
  - **Nuts** (FNR: 28.7%) - peanuts, pecans, almonds, peanut butter
  - **Dairy** (FNR: 16.8%) - cheese, milk, butter, cream
  - **Other allergens** - flour, bread, soy sauce, tofu
  
- New allergen augmentation settings:
  - `ALLERGEN_AUGMENTATION_ENABLED = True`
  - `ALLERGEN_AUG_BLUR_PROBABILITY = 0.15`
  - `ALLERGEN_AUG_BLUR_RADIUS = (0.3, 1.0)`
  - `ALLERGEN_AUG_BRIGHTNESS_RANGE = (0.8, 1.2)`
  - `ALLERGEN_AUG_CONTRAST_RANGE = (0.85, 1.15)`
  - `ALLERGEN_AUG_CROP_SCALE = (0.7, 0.95)`
  - `ALLERGEN_AUG_ROTATION_RANGE = 15`
  - `ALLERGEN_AUG_EXTRA_PROB = 0.3`

- Allergen loss weighting:
  - `ALLERGEN_WEIGHT_BOOST = 3.0` - Multiplier for allergen pos_weight
  - `USE_ALLERGEN_WEIGHTED_LOSS = True` - Enable weighted loss for allergens

#### Changes in `model.py`:
- **Added `compute_allergen_pos_weight()` function** (40 lines):
  - Computes special pos_weight with 3x boost for critical allergens
  - Reduces False Negatives (missed allergens) at cost of more False Positives
  - Clamps weights between 1.0 and 50.0 to prevent extreme values

- **Reverted conditional ingredient head experiment**:
  - Removed concatenation of class probabilities to ingredient head features
  - Simplified back to using only backbone features
  - Changed `in_features` from `num_features + config.NUM_CLASSES` to just `num_features`

#### Changes in `dataset.py`:
- **Added allergen-aware augmentation** (+95 lines):
  - New parameter `allergen_augment` in `__init__()`
  - Method `_precompute_allergen_classes()` - identifies which food classes contain allergens
  - Method `_apply_allergen_augmentation()` - applies aggressive augmentations to allergen images:
    - Gaussian blur (simulates out-of-focus photos)
    - Brightness/contrast shifts (simulates bad lighting)
  - Only applies to training split

---

### 2. 📊 **Dataset Improvements**

#### New Local Dataset Split Files:
- **`data/metadata/train_local.txt`** (18,722 lines) - Local training data
- **`data/metadata/val_local.txt`** (3,143 lines) - Local validation data  
- **`data/metadata/test_local.txt`** (9,394 lines) - Local test data

These allow testing and development without the full dataset.

#### New Sample Limiting Feature in `config.py`:
```python
TRAIN_SAMPLE_LIMIT = None
VAL_SAMPLE_LIMIT = None
TEST_SAMPLE_LIMIT = None
```

#### New method in `dataset.py`:
- `_apply_split_limit()` - Allows limiting samples per split for faster iteration

---

### 3. 🔧 **Configuration Changes (config.py)**

#### Reduced Data Augmentation (to fix underfitting):
All augmentation parameters were reduced:
- `RANDOM_ROTATION`: 15 → **10**
- `RANDOM_BRIGHTNESS`: 0.2 → **0.1**
- `RANDOM_CONTRAST`: 0.2 → **0.1**
- `RANDOM_HUE`: 0.1 → **0.05**
- `RANDOM_RESIZED_CROP_SCALE`: (0.8, 1.0) → **(0.85, 1.0)**
- `MIXUP_ALPHA`: 0.2 → **0.1**

These changes were made because excessive augmentation was causing the model to underfit.

---

### 4. 🧹 **Code Cleanup**

#### Deleted Files (Cleanup):
- **`logs/training/`** directory completely removed (16 files):
  - All old training logs (`.log` files)
  - All old training history JSON files
  - `.gitkeep` file
  
- **`inspect_labels_text.py`** (69 lines) - Removed
- **`inspect_log.ipynb`** (425 lines) - Removed
- **`checkpoints/.gitkeep`** - Removed (renamed to `python`)

These appear to be old experimental/debugging files that are no longer needed.

#### New Utility Scripts:
- **`scripts/filter_metadata_by_images.py`** (77 lines) - Filter metadata based on available images
- Plus the allergen scripts mentioned earlier

---

### 5. 📝 **Minor Changes**

#### `.gitignore` Updates:
- 7 additions, 6 deletions (minor cleanup)

#### Metadata Files Modified:
- **`data/metadata/class_list.txt`** - Completely rewritten (200 lines changed)
- **`data/metadata/ingredient_list_label_v2.txt`** - Completely rewritten (638 lines changed)
- **`data/metadata/isiaFood200_readme.txt`** - Minor changes (3 lines)

#### Experiment Notebook:
- **`experiments/experiment_log.ipynb`** - Updated (84 additions, 129 deletions)

#### Training Script:
- **`train.py`** - Minor changes (12 additions, 5 deletions)

---

## Summary by Category

### 🆕 New Features:
1. **Comprehensive allergen detection system** with specialized evaluation metrics
2. **Allergen-aware data augmentation** that applies extra augmentations to allergen-containing images
3. **Allergen-weighted loss function** that prioritizes detecting allergens (reduces false negatives)
4. **Local dataset splits** for faster development/testing
5. **Sample limiting capability** for quick experimentation

### 🔄 Improvements:
1. **Reduced data augmentation** to prevent underfitting
2. **Simplified model architecture** (removed conditional ingredient head experiment)
3. **Better organization** with new utility scripts

### 🗑️ Cleanup:
1. **Removed old training logs** (10+ files)
2. **Removed debugging notebooks and scripts**
3. **Cleaned up metadata** files

---

## Impact Analysis

### Safety Impact: ✅ POSITIVE
- New allergen detection features significantly improve food safety
- False negative rates for critical allergens are being actively addressed
- Multi-threshold evaluation allows fine-tuning of safety vs. usability tradeoff

### Performance Impact: ⚠️ TO BE VERIFIED
- Reduced augmentation should improve training performance (less underfitting)
- Allergen-weighted loss may slightly reduce overall accuracy but improves safety
- Need to verify impact on non-allergen ingredient detection

### Code Quality: ✅ POSITIVE
- Better organized with focused scripts in `scripts/` directory
- Removed dead code and old experiments
- Added comprehensive allergen evaluation tooling

---

## Files Changed (Complete List)

### Added (11 files):
1. `allergen_detection_summary.txt`
2. `data/metadata/test_local.txt`
3. `data/metadata/train_local.txt`
4. `data/metadata/val_local.txt`
5. `evaluate_allergens.py`
6. `experiments/allergen_safety/multi_threshold_20260120_223312.json`
7. `experiments/allergen_safety/multi_threshold_20260120_223312.png`
8. `multi_treshold_20260120_223312.json`
9. `scripts/allergen_eval_summary.py`
10. `scripts/filter_metadata_by_images.py`
11. `scripts/list_local_allergens.py`

### Deleted (16 files):
1. `inspect_labels_text.py`
2. `inspect_log.ipynb`
3. `logs/training/.gitkeep`
4. `logs/training/training_efficientnet_b0_15epochs_20260121_000603.log`
5. `logs/training/training_efficientnet_b0_25epochs_20260123_032336.log`
6. `logs/training/training_efficientnet_b0_30epochs_20260119_210515.log`
7. `logs/training/training_history_efficientnet_b0_20260119_210515.json`
8. `logs/training/training_history_efficientnet_b0_20260121_000603.json`
9. `logs/training/training_history_resnet50_20260110_215733.json`
10. `logs/training/training_history_resnet50_20260113_163801.json`
11. `logs/training/training_history_resnet50_20260114_152925.json`
12. `logs/training/training_history_resnet50_20260119_014415.json`
13. `logs/training/training_resnet50_17epochs_20260114_152925.log`
14. `logs/training/training_resnet50_20epochs_20260119_014415.log`
15. `logs/training/training_resnet50_3epochs_20260110_215733.log`
16. `logs/training/training_resnet50_3epochs_20260113_163801.log`

### Modified (10 files):
1. `.gitignore` - Minor updates
2. `config.py` - **Major changes** (allergen settings + reduced augmentation)
3. `data/metadata/class_list.txt` - Rewritten
4. `data/metadata/ingredient_list_label_v2.txt` - Rewritten
5. `data/metadata/isiaFood200_readme.txt` - Minor changes
6. `dataset.py` - **Major changes** (allergen augmentation)
7. `experiments/experiment_log.ipynb` - Updated
8. `model.py` - **Significant changes** (allergen pos_weight + reverted conditional head)
9. `train.py` - Minor changes
10. `checkpoints/.gitkeep` → `python` - Renamed/moved

---

## Recommendations

1. **Test the allergen detection improvements** - Verify that false negative rates have actually decreased
2. **Monitor overall model performance** - Ensure allergen-focused changes don't degrade general ingredient detection
3. **Consider merging to main** if allergen detection metrics are satisfactory
4. **Document the allergen safety features** in the main README
5. **Add unit tests** for the new allergen evaluation scripts

---

## Conclusion

This branch represents a **major enhancement** focused on **food allergen safety**. The changes are well-structured and include:
- New evaluation infrastructure for allergen detection
- Specialized data augmentation for allergen-containing foods  
- Loss function weighting to prioritize allergen detection
- Reduced general augmentation to prevent underfitting
- Good code cleanup removing old experiments

The branch is **production-oriented** with a clear focus on improving safety-critical allergen detection, which is essential for a food recognition system.
