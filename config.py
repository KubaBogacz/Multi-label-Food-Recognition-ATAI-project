"""Configuration file for ISIA Food200 multi-label classification"""
import os

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
IMAGES_DIR = os.path.join(DATA_DIR, 'images')
METADATA_DIR = os.path.join(DATA_DIR, 'metadata')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
CHECKPOINTS_DIR = os.path.join(BASE_DIR, 'checkpoints')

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

# Dataset files
CLASS_LIST = os.path.join(METADATA_DIR, 'class_list.txt')
CLASS_INGREDIENT = os.path.join(METADATA_DIR, 'class_ingredient_v2.txt')
INGREDIENT_LIST = os.path.join(METADATA_DIR, 'ingredient_list_label_v2.txt')
TRAIN_FILE = os.path.join(METADATA_DIR, 'train_finetune_v2.txt')
VAL_FILE = os.path.join(METADATA_DIR, 'val_finetune_v2.txt')
TEST_FILE = os.path.join(METADATA_DIR, 'test_finetune_v2.txt')

# Model parameters
IMAGE_SIZE = 224
BATCH_SIZE = 32
NUM_CLASSES = 200  # Food categories
NUM_INGREDIENTS = 319  # Number of ingredient labels
LEARNING_RATE = 1e-4  # Reduced from 0.001 for better fine-tuning stability
NUM_EPOCHS = 50       # Increased from 30
NUM_WORKERS = 4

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
MIXUP_ALPHA = 0.2  # Alpha for Mixup (Beta distribution)

# Model parameters
DROPOUT_RATE = 0.5  # Increased from default for better generalization
