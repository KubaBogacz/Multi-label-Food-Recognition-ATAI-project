"""Configuration file for recipe image + ingredient multi-label classification"""
import os
import numpy as np

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
IMAGES_DIR = os.path.join(DATA_DIR, 'images')
METADATA_DIR = os.path.join(DATA_DIR, 'metadata')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
CHECKPOINTS_DIR = os.path.join(BASE_DIR, 'checkpoints')

# Processed recipe dataset paths (Food Images + ingredient labels)
PROCESSED_DIR = os.path.join(DATA_DIR, 'processed')
PROCESSED_IMAGE_IDS = os.path.join(PROCESSED_DIR, 'image_ids.txt')
PROCESSED_LABELS = os.path.join(PROCESSED_DIR, 'labels_pruned.npy')
PROCESSED_LABELS_FULL = os.path.join(PROCESSED_DIR, 'labels.npy')
PROCESSED_INGREDIENT_VOCAB = os.path.join(PROCESSED_DIR, 'ingredient_vocab_pruned.json')
RAW_IMAGES_DIR = os.path.join(DATA_DIR, 'raw', 'Food Images', 'Food Images')

# Organized directories
LOGS_DIR = os.path.join(BASE_DIR, 'logs')
TRAINING_LOGS_DIR = os.path.join(LOGS_DIR, 'training')
EVALUATION_LOGS_DIR = os.path.join(LOGS_DIR, 'evaluation')

PLOTS_DIR = os.path.join(BASE_DIR, 'plots')
TRAINING_PLOTS_DIR = os.path.join(PLOTS_DIR, 'training')
EVALUATION_PLOTS_DIR = os.path.join(PLOTS_DIR, 'evaluation')

SCRIPTS_DIR = os.path.join(BASE_DIR, 'scripts')
SPECS_DIR = os.path.join(BASE_DIR, 'specs')
DESIGN_SPECS_DIR = os.path.join(SPECS_DIR, 'design')

# Original ISIA metadata (kept for reference, not used in processed pipeline)
CLASS_LIST = os.path.join(METADATA_DIR, 'class_list.txt')
CLASS_INGREDIENT = os.path.join(METADATA_DIR, 'class_ingredient_v2.txt')
INGREDIENT_LIST = os.path.join(METADATA_DIR, 'ingredient_list_label_v2.txt')
TRAIN_FILE = os.path.join(METADATA_DIR, 'train_finetune_v2.txt')
VAL_FILE = os.path.join(METADATA_DIR, 'val_finetune_v2.txt')
TEST_FILE = os.path.join(METADATA_DIR, 'test_finetune_v2.txt')

# Model parameters
IMAGE_SIZE = 224
BATCH_SIZE = 32
NUM_CLASSES = 0  # Not used in processed pipeline
# Auto-detect ingredient dimension from processed labels
def _load_num_ingredients():
	labels_path = PROCESSED_LABELS if os.path.exists(PROCESSED_LABELS) else PROCESSED_LABELS_FULL
	if not os.path.exists(labels_path):
		return 0
	arr = np.load(labels_path, mmap_mode='r')
	return arr.shape[1]

NUM_INGREDIENTS = _load_num_ingredients()
LEARNING_RATE = 1e-4  # Reduced from 0.001 for better fine-tuning stability
NUM_EPOCHS = 50       # Increased from 30
NUM_WORKERS = 4

# Imbalance handling
# Use a weighted sampler to draw more samples containing rare ingredients
USE_WEIGHTED_SAMPLER = False
# Beta for effective number of samples (Cui et al.) to compute class weights
SAMPLER_BETA = 0.999

# Down-weight most frequent ingredients (e.g., water/salt/butter)
DOWNWEIGHT_TOP_K = 3       # number of most frequent classes to down-weight
DOWNWEIGHT_FACTOR = 0.1    # multiply their positive weight by this factor

# Loss configuration: 'bce' (default) or 'focal'
LOSS_TYPE = 'bce'
# Focal loss parameters (used when LOSS_TYPE == 'focal')
FOCAL_GAMMA = 2.0
# If None, alpha is computed per class from inverse frequency; else use scalar
FOCAL_ALPHA = None

# Data augmentation
RANDOM_ROTATION = 15
RANDOM_BRIGHTNESS = 0.2
RANDOM_CONTRAST = 0.2
RANDOM_HUE = 0.1

# Training parameters
EARLY_STOPPING_PATIENCE = 10
REDUCE_LR_PATIENCE = 5
REDUCE_LR_FACTOR = 0.5
WEIGHT_DECAY = 1e-4  # Regularization to prevent overfitting

# Data augmentation
RANDOM_ROTATION = 15
RANDOM_BRIGHTNESS = 0.2
RANDOM_CONTRAST = 0.2
RANDOM_HUE = 0.1
RANDOM_RESIZED_CROP_SCALE = (0.8, 1.0) # Scale range for RandomResizedCrop
MIXUP_ALPHA = 0    # Alpha for Mixup (Beta distribution)

# Model parameters
DROPOUT_RATE = 0.5  # Increased from default for better generalization

# Splits
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1
SPLIT_SEED = 42
