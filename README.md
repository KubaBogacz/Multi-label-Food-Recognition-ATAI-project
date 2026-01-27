# Food Recognition ML

A Multi-Label Food Classification and Ingredient Recognition system based on the ISIA Food-200 dataset.

## Quick Start :D

### 1. Setup Environment
Ensure you have Python 3.9+ and CUDA support for GPU training.

```bash
# Install dependencies
pip install -r requirements.txt
```

### 2. Training
Training runs are automatically organized into timestamped folders in the `checkpoints/` directory to keep experiments isolated.

```bash
# training
python train.py --backbone resnet50 --epochs 30

# Resume from a specific checkpoint
python train.py --resume checkpoints/run_resnet50_20260119/checkpoint_epoch_10.pth
```

**Output Location:** `checkpoints/run_[backbone]_[timestamp]/`

### 3. Evaluation
We use `evaluate_all.py` to generate comprehensive reports for a training run. This script evaluates every checkpoint in a run folder to track model progression on the test set.

```bash
# Evaluate the most recent run (Automatic)
python evaluate_all.py

# Evaluate a specific run
python evaluate_all.py --run_dir checkpoints/run_resnet50_20260119_120000
```

**Outputs:**
- **CSV Report:** `logs/evaluation/test_history_[run_name].csv`
- **Plots:** `plots/evaluation/[run_name]/performance_comparison.png`
- **Detailed Logs:** `logs/evaluation/[run_name]/`

### 4. Inference / Demo
To predict food class and ingredients for a single image:

```bash
python evaluate.py --model checkpoints/run_xxx/best_model.pth --image path/to/my_meal.jpg
```

---

## Project Structure

```
.
├── config.py           # Global configuration (paths, hyperparameters)
├── dataset.py          # Data loading and augmentation
├── model.py            # Model architecture definition
├── train.py            # Training loop and logger setup
├── evaluate.py         # Single model evaluation & inference
├── evaluate_all.py     # Batch evaluation of training history
│
├── checkpoints/        # Saved models
│   └── run_[backbone]_[timestamp]/  # Self-contained run folders
│
├── logs/               # Training logs and evaluation reports
├── plots/              # Performance visualization
└── data/               # ISIA Food-200 Dataset
```
