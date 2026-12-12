"""
Quick start script for contrastive fine-tuning.

This is a convenience wrapper that runs training with sensible defaults.
For custom configuration, modify config.py or run train.py directly.
"""

import sys
from pathlib import Path

# Import configuration
from config import (
    DATASET_CSV, CHECKPOINT_DIR, N_SPLITS, N_EPOCHS, BATCH_SIZE,
    LEARNING_RATE, USE_COMBINED_LOSS, RANDOM_SEED, print_config
)

# Import training function
from train import train_with_cross_validation


def check_requirements():
    """Check if dataset exists and dependencies are available."""
    print("\nChecking requirements...")

    # Check dataset
    if not DATASET_CSV.exists():
        print(f"❌ ERROR: Dataset not found at {DATASET_CSV}")
        print(f"   Expected: contrastive_learning_dataset.csv in parent directory")
        sys.exit(1)
    else:
        print(f"✅ Dataset found: {DATASET_CSV}")

    # Check dependencies
    try:
        import torch
        print(f"✅ PyTorch: {torch.__version__}")
    except ImportError:
        print("❌ ERROR: PyTorch not installed")
        sys.exit(1)

    try:
        import transformers
        print(f"✅ Transformers: {transformers.__version__}")
    except ImportError:
        print("❌ ERROR: Transformers not installed")
        sys.exit(1)

    try:
        import sklearn
        print(f"✅ scikit-learn: {sklearn.__version__}")
    except ImportError:
        print("❌ ERROR: scikit-learn not installed")
        sys.exit(1)

    print("\n✅ All requirements satisfied")


def main():
    """Run training with configuration from config.py."""
    print("="*80)
    print("CONTRASTIVE FINE-TUNING: QUICK START")
    print("="*80)

    # Check requirements
    check_requirements()

    # Print configuration
    print_config()

    # Confirm before starting
    print("\n" + "="*80)
    print("READY TO START TRAINING")
    print("="*80)
    print(f"\nThis will take approximately:")
    print(f"  - {N_EPOCHS} epochs × {N_SPLITS} folds")
    print(f"  - ~2 minutes per epoch (GPU) or ~10 minutes (CPU)")
    print(f"  - Total: ~{N_EPOCHS * N_SPLITS * 2} minutes (GPU) or ~{N_EPOCHS * N_SPLITS * 10} minutes (CPU)")
    print(f"\nCheckpoints will be saved to: {CHECKPOINT_DIR}")

    response = input("\nStart training? [y/N]: ")
    if response.lower() != 'y':
        print("Training cancelled.")
        sys.exit(0)

    # Run training
    print("\n" + "="*80)
    print("STARTING TRAINING")
    print("="*80)

    try:
        results = train_with_cross_validation(
            csv_path=DATASET_CSV,
            n_splits=N_SPLITS,
            n_epochs=N_EPOCHS,
            batch_size=BATCH_SIZE,
            learning_rate=LEARNING_RATE,
            checkpoint_dir=CHECKPOINT_DIR,
            use_combined_loss=USE_COMBINED_LOSS,
            random_seed=RANDOM_SEED
        )

        print("\n" + "="*80)
        print("✅ TRAINING COMPLETED SUCCESSFULLY")
        print("="*80)
        print(f"\nResults saved to: {CHECKPOINT_DIR / 'cv_results.json'}")
        print(f"Best models saved to: {CHECKPOINT_DIR / 'fold*' / 'best_model_fold*.pt'}")

        print("\nNext steps:")
        print("  1. Evaluate results: python evaluate.py")
        print("  2. Check training curves in checkpoints/")
        print("  3. Read IMPLEMENTATION_SUMMARY.md for interpretation")

    except KeyboardInterrupt:
        print("\n\n❌ Training interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ ERROR during training: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
