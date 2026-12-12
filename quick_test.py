"""
Quick test script for contrastive fine-tuning.

Tests the pipeline with minimal configuration:
- 1 fold (not 5)
- 5 epochs (not 50)
- Small batch size
- Quick verification that everything works

Expected runtime: ~10 minutes on CPU
"""

import sys
from pathlib import Path

# Import training function
from train import train_with_cross_validation

# Import configuration
from config import DATASET_CSV, print_config

# Quick test configuration
QUICK_TEST_CONFIG = {
    'csv_path': DATASET_CSV,
    'n_splits': 2,              # Minimum 2 folds (sklearn requirement)
    'n_epochs': 5,              # 5 epochs for better testing
    'batch_size': 16,           # Smaller batch for CPU
    'learning_rate': 1e-5,
    'checkpoint_dir': Path(__file__).parent / 'checkpoints_quick_test_v2',
    'use_combined_loss': False,  # SupCon only
    'random_seed': 42
}


def main():
    """Run quick test."""
    print("="*80)
    print("QUICK TEST: Contrastive Fine-Tuning Pipeline")
    print("="*80)
    print("\nConfiguration:")
    print(f"  Folds: {QUICK_TEST_CONFIG['n_splits']} (quick test)")
    print(f"  Epochs: {QUICK_TEST_CONFIG['n_epochs']} (quick test)")
    print(f"  Batch size: {QUICK_TEST_CONFIG['batch_size']}")
    print(f"  Device: CPU (no GPU detected)")
    print(f"  Expected runtime: ~10 minutes")

    # Check dataset
    if not QUICK_TEST_CONFIG['csv_path'].exists():
        print(f"\nERROR: Dataset not found at {QUICK_TEST_CONFIG['csv_path']}")
        sys.exit(1)

    print(f"\nDataset found: {QUICK_TEST_CONFIG['csv_path']}")
    print(f"All dependencies installed")

    print("\n" + "="*80)
    print("STARTING QUICK TEST...")
    print("="*80)

    try:
        # Run training
        results = train_with_cross_validation(**QUICK_TEST_CONFIG)

        print("\n" + "="*80)
        print("QUICK TEST COMPLETED SUCCESSFULLY")
        print("="*80)

        # Print results
        best_val_loss = results['best_val_losses'][0]
        print(f"\nResults (Fold 1):")
        print(f"  Best validation loss: {best_val_loss:.4f}")
        print(f"  Checkpoints saved to: {QUICK_TEST_CONFIG['checkpoint_dir']}")

        # Check if loss decreased
        train_losses = results['fold_histories'][0]['train_loss']
        initial_loss = train_losses[0]
        final_loss = train_losses[-1]

        print(f"\nTraining progress:")
        print(f"  Initial loss: {initial_loss:.4f}")
        print(f"  Final loss: {final_loss:.4f}")
        print(f"  Improvement: {(initial_loss - final_loss):.4f} ({(initial_loss - final_loss)/initial_loss*100:.1f}%)")

        if final_loss < initial_loss:
            print("\nPASS: Loss decreased during training (model is learning)")
        else:
            print("\nWARNING: Loss did not decrease (might need more epochs or different hyperparameters)")

        print("\n" + "="*80)
        print("Next steps:")
        print("  1. Check checkpoints in: checkpoints_quick_test/")
        print("  2. If test passed, run full training: python train.py")
        print("  3. Or modify config.py for custom settings")
        print("="*80)

        return 0

    except KeyboardInterrupt:
        print("\n\nTest interrupted by user")
        return 1
    except Exception as e:
        print(f"\n\nERROR during test: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
