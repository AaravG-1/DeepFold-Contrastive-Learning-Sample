"""
Configuration file for contrastive fine-tuning.

Modify these settings to customize training behavior.
"""

from pathlib import Path

# ============================================================
# PATHS
# ============================================================

# Project root
PROJECT_ROOT = Path(__file__).parent.parent
CONTRASTIVE_ROOT = Path(__file__).parent

# Dataset
DATASET_CSV = PROJECT_ROOT / "contrastive_learning_dataset.csv"

# Output directories
CHECKPOINT_DIR = CONTRASTIVE_ROOT / "checkpoints"
EVALUATION_DIR = CONTRASTIVE_ROOT / "evaluation"
LOGS_DIR = CONTRASTIVE_ROOT / "logs"

# Create directories
CHECKPOINT_DIR.mkdir(exist_ok=True, parents=True)
EVALUATION_DIR.mkdir(exist_ok=True, parents=True)
LOGS_DIR.mkdir(exist_ok=True, parents=True)

# ============================================================
# TRAINING CONFIGURATION
# ============================================================

# Cross-validation
N_SPLITS = 5                # Number of K-fold splits
RANDOM_SEED = 42            # For reproducibility

# Training hyperparameters
N_EPOCHS = 50               # Epochs per fold
BATCH_SIZE = 16             # Batch size (reduced for small dataset)
LEARNING_RATE = 1e-5        # Learning rate (1e-5 is recommended)
WEIGHT_DECAY = 0.05         # L2 regularization (increased to prevent overfitting)

# Loss function
USE_COMBINED_LOSS = False   # If True, use SupCon + Triplet
SUPCON_TEMPERATURE = 0.07   # Temperature for SupCon loss
TRIPLET_MARGIN = 0.5        # Margin for triplet loss
SUPCON_WEIGHT = 1.0         # Weight for SupCon (if combined)
TRIPLET_WEIGHT = 0.5        # Weight for Triplet (if combined)

# ============================================================
# MODEL CONFIGURATION
# ============================================================

# Model architecture
SAPROT_MODEL = "westlake-repl/SaProt_650M_AF2"  # Pre-trained SaProt
USE_PRETRAINED_EMBEDDINGS = True                # Use pre-computed embeddings
FREEZE_RATIO = 0.8                              # Freeze first 80% (only if loading full SaProt)

# Projection head (REDUCED to prevent overfitting with small dataset)
PROJECTION_DIM = 64         # Final embedding dimension (was 128)
HIDDEN_DIM = 64             # Hidden layer dimension (was 256)
DROPOUT = 0.3               # Dropout rate (increased from 0.1)

# Classification head (optional, for downstream tasks)
CLASSIFIER_HIDDEN_DIM = 64  # Hidden dimension for classifier
CLASSIFIER_DROPOUT = 0.3    # Dropout for classifier

# ============================================================
# DEVICE CONFIGURATION
# ============================================================

import torch

# Auto-detect device
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# For CPU-only training (if GPU causes issues)
# DEVICE = 'cpu'

# Number of workers for data loading
# Set to 0 for Windows compatibility
NUM_WORKERS = 0

# ============================================================
# LOGGING CONFIGURATION
# ============================================================

# Save checkpoints every N epochs
CHECKPOINT_FREQUENCY = 10

# Print training progress
VERBOSE = True

# Save training plots
SAVE_PLOTS = True

# ============================================================
# EVALUATION CONFIGURATION
# ============================================================

# K for k-nearest neighbors analysis
KNN_K = 5

# t-SNE parameters
TSNE_PERPLEXITY = 30        # Perplexity for t-SNE
TSNE_RANDOM_STATE = 42

# ============================================================
# EXPERIMENT TRACKING
# ============================================================

# Experiment name (for organizing results)
EXPERIMENT_NAME = "baseline"  # Change for different experiments

# Notes about this experiment
EXPERIMENT_NOTES = """
Baseline contrastive fine-tuning with SupCon loss.
Dataset: 96 samples (39 positives + 57 negatives across 3 tiers)
Expected AUC: 0.75-0.80
"""

# ============================================================
# HELPER FUNCTIONS
# ============================================================

def get_config_dict():
    """Return configuration as dictionary for logging."""
    return {
        'n_splits': N_SPLITS,
        'n_epochs': N_EPOCHS,
        'batch_size': BATCH_SIZE,
        'learning_rate': LEARNING_RATE,
        'weight_decay': WEIGHT_DECAY,
        'use_combined_loss': USE_COMBINED_LOSS,
        'projection_dim': PROJECTION_DIM,
        'hidden_dim': HIDDEN_DIM,
        'device': DEVICE,
        'experiment_name': EXPERIMENT_NAME
    }


def print_config():
    """Print current configuration."""
    print("\n" + "="*80)
    print("CONFIGURATION")
    print("="*80)

    print(f"\nDataset:")
    print(f"  Path: {DATASET_CSV}")
    print(f"  Exists: {DATASET_CSV.exists()}")

    print(f"\nTraining:")
    print(f"  Cross-validation folds: {N_SPLITS}")
    print(f"  Epochs per fold: {N_EPOCHS}")
    print(f"  Batch size: {BATCH_SIZE}")
    print(f"  Learning rate: {LEARNING_RATE}")
    print(f"  Weight decay: {WEIGHT_DECAY}")

    print(f"\nLoss Function:")
    print(f"  Type: {'SupCon + Triplet' if USE_COMBINED_LOSS else 'SupCon only'}")
    print(f"  SupCon temperature: {SUPCON_TEMPERATURE}")
    if USE_COMBINED_LOSS:
        print(f"  Triplet margin: {TRIPLET_MARGIN}")
        print(f"  SupCon weight: {SUPCON_WEIGHT}")
        print(f"  Triplet weight: {TRIPLET_WEIGHT}")

    print(f"\nModel:")
    print(f"  Projection dim: {PROJECTION_DIM}")
    print(f"  Hidden dim: {HIDDEN_DIM}")
    print(f"  Dropout: {DROPOUT}")

    print(f"\nDevice:")
    print(f"  Using: {DEVICE}")

    print(f"\nOutput:")
    print(f"  Checkpoints: {CHECKPOINT_DIR}")
    print(f"  Evaluation: {EVALUATION_DIR}")

    print(f"\nExperiment:")
    print(f"  Name: {EXPERIMENT_NAME}")
    print(f"  Notes: {EXPERIMENT_NOTES.strip()}")

    print("\n" + "="*80)


if __name__ == "__main__":
    print_config()
