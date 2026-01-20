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

# =============================================================================
# ALLERGEN SAFETY AUGMENTATION SETTINGS
# =============================================================================
# These augmentations are applied ONLY to images containing allergens
# to make the model more robust at detecting them in difficult conditions

ALLERGEN_AUGMENTATION_ENABLED = True  # Toggle on/off

# Allergen ingredient IDs (from ingredient_list_label_v2.txt)
# These are the HIGH PRIORITY allergens with poor detection rates
CRITICAL_ALLERGEN_IDS = {
    # Eggs (FNR: 31.6%) - CRITICAL
    65: 'egg',
    39: 'egg white', 
    198: 'egg yolks',
    # Nuts (FNR: 28.7%) - CRITICAL  
    73: 'peanuts',
    75: 'pecans',
    167: 'almond powder',
    178: 'ground almond',
    177: 'peanut butter',
    259: 'almonds',
    287: 'roasted peanuts',
    51: 'nuts',
    106: 'chopped nuts',
    # Dairy (FNR: 16.8%) - HIGH
    98: 'cheese',
    3: 'milk',
    224: 'butter',
    301: 'cream',
    # Other common allergens
    76: 'flour',
    79: 'bread',
    317: 'soy sauce',
    281: 'tofu',
}

# Aggressive augmentation parameters for allergen images
# These simulate "kitchen stress tests" - bad lighting, blur, partial views
ALLERGEN_AUG_BLUR_PROBABILITY = 0.3      # 30% chance of Gaussian blur
ALLERGEN_AUG_BLUR_RADIUS = (0.5, 2.0)    # Blur radius range
ALLERGEN_AUG_BRIGHTNESS_RANGE = (0.5, 1.5)  # Darker/brighter than normal
ALLERGEN_AUG_CONTRAST_RANGE = (0.6, 1.4)    # Lower/higher contrast
ALLERGEN_AUG_CROP_SCALE = (0.5, 0.9)     # More aggressive crops (partial views)
ALLERGEN_AUG_ROTATION_RANGE = 30          # More rotation
ALLERGEN_AUG_EXTRA_PROB = 0.5            # 50% chance to apply extra augmentations

# Allergen Loss Weighting (reduces False Negatives)
# Higher boost = model tries harder to detect allergens (fewer FN, more FP)
ALLERGEN_WEIGHT_BOOST = 3.0  # Multiply pos_weight by this for allergen ingredients
USE_ALLERGEN_WEIGHTED_LOSS = True  # Enable/disable allergen-weighted loss
