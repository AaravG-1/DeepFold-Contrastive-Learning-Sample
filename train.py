"""
Training script for contrastive fine-tuning of PET enzyme classifier.

Implements:
- Stratified K-fold cross-validation
- SupCon loss with hard negative mining
- Learning rate scheduling with warmup
- Checkpointing and logging
- Per-tier evaluation metrics
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from pathlib import Path
from sklearn.metrics import roc_auc_score, f1_score, precision_recall_curve, confusion_matrix
import json
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

from dataset import PETEnzymeDataset, create_stratified_splits, print_split_info
from model import ContrastiveSaProt, count_parameters
from loss import SupConLoss, CombinedContrastiveLoss


class ContrastiveTrainer:
    """Trainer for contrastive learning on PET enzymes."""

    def __init__(
        self,
        model,
        loss_fn,
        learning_rate=1e-5,
        weight_decay=0.01,
        device='cuda' if torch.cuda.is_available() else 'cpu',
        checkpoint_dir='checkpoints',
        use_combined_loss=False
    ):
        """
        Args:
            model: ContrastiveSaProt model
            loss_fn: Loss function (SupConLoss or CombinedContrastiveLoss)
            learning_rate: Learning rate (default: 1e-5)
            weight_decay: L2 regularization (default: 0.01)
            device: Device to train on
            checkpoint_dir: Directory for saving checkpoints
            use_combined_loss: If True, loss_fn returns dict with multiple losses
        """
        self.model = model.to(device)
        self.loss_fn = loss_fn
        self.device = device
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(exist_ok=True, parents=True)
        self.use_combined_loss = use_combined_loss

        # Optimizer
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )

        # Learning rate scheduler (cosine annealing with warmup)
        self.scheduler = None  # Will be set during training based on epochs

        # Training history
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'learning_rates': []
        }

    def train_epoch(self, train_loader, epoch):
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        total_supcon = 0.0
        total_triplet = 0.0
        n_batches = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch} [Train]")
        for batch in pbar:
            embeddings = batch['embedding'].to(self.device)
            labels = batch['label'].to(self.device)
            tiers = batch['tier']  # Keep on CPU for now

            # Forward pass
            contrastive_embeddings = self.model(embeddings=embeddings)

            # Compute loss
            if self.use_combined_loss:
                loss_dict = self.loss_fn(contrastive_embeddings, labels, tiers)
                loss = loss_dict['total']
                total_supcon += loss_dict['supcon'].item()
                total_triplet += loss_dict['triplet'].item()
            else:
                loss = self.loss_fn(contrastive_embeddings, labels)

            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            total_loss += loss.item()
            n_batches += 1

            # Update progress bar
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})

        avg_loss = total_loss / n_batches
        result = {'total': avg_loss}

        if self.use_combined_loss:
            result['supcon'] = total_supcon / n_batches
            result['triplet'] = total_triplet / n_batches

        return result

    @torch.no_grad()
    def validate(self, val_loader, epoch):
        """Validate on validation set."""
        self.model.eval()
        total_loss = 0.0
        n_batches = 0

        pbar = tqdm(val_loader, desc=f"Epoch {epoch} [Val]")
        for batch in pbar:
            embeddings = batch['embedding'].to(self.device)
            labels = batch['label'].to(self.device)
            tiers = batch['tier']

            # Forward pass
            contrastive_embeddings = self.model(embeddings=embeddings)

            # Compute loss
            if self.use_combined_loss:
                loss_dict = self.loss_fn(contrastive_embeddings, labels, tiers)
                loss = loss_dict['total']
            else:
                loss = self.loss_fn(contrastive_embeddings, labels)

            total_loss += loss.item()
            n_batches += 1

            pbar.set_postfix({'loss': f"{loss.item():.4f}"})

        return total_loss / n_batches

    def train(self, train_loader, val_loader, n_epochs, fold=None):
        """
        Train for n_epochs.

        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            n_epochs: Number of epochs
            fold: Fold number (for logging)

        Returns:
            Dictionary with training history
        """
        # Setup learning rate scheduler
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=n_epochs,
            eta_min=1e-7
        )

        best_val_loss = float('inf')
        fold_str = f"_fold{fold}" if fold is not None else ""

        print(f"\nStarting training for {n_epochs} epochs...")
        print(f"Device: {self.device}")
        print(f"Trainable parameters: {count_parameters(self.model)['trainable']:,}")

        for epoch in range(1, n_epochs + 1):
            # Train
            train_loss = self.train_epoch(train_loader, epoch)

            # Validate
            val_loss = self.validate(val_loader, epoch)

            # Update scheduler
            self.scheduler.step()
            current_lr = self.optimizer.param_groups[0]['lr']

            # Log
            self.history['train_loss'].append(train_loss['total'] if isinstance(train_loss, dict) else train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['learning_rates'].append(current_lr)

            # Print summary
            print(f"\nEpoch {epoch}/{n_epochs}")
            if isinstance(train_loss, dict):
                if 'supcon' in train_loss and 'triplet' in train_loss:
                    print(f"  Train - Total: {train_loss['total']:.4f}, SupCon: {train_loss['supcon']:.4f}, Triplet: {train_loss['triplet']:.4f}")
                else:
                    print(f"  Train loss: {train_loss['total']:.4f}")
            else:
                print(f"  Train loss: {train_loss:.4f}")
            print(f"  Val loss: {val_loss:.4f}")
            print(f"  Learning rate: {current_lr:.2e}")

            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                checkpoint_path = self.checkpoint_dir / f"best_model{fold_str}.pt"
                self.save_checkpoint(checkpoint_path, epoch, val_loss)
                print(f"  Saved best model (val_loss: {val_loss:.4f})")

            # Save periodic checkpoint
            if epoch % 10 == 0:
                checkpoint_path = self.checkpoint_dir / f"checkpoint_epoch{epoch}{fold_str}.pt"
                self.save_checkpoint(checkpoint_path, epoch, val_loss)

        return self.history

    def save_checkpoint(self, path, epoch, val_loss):
        """Save model checkpoint."""
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'val_loss': val_loss,
            'history': self.history
        }, path)

    def load_checkpoint(self, path):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if checkpoint['scheduler_state_dict'] and self.scheduler:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.history = checkpoint.get('history', self.history)
        return checkpoint['epoch'], checkpoint['val_loss']


@torch.no_grad()
def evaluate_contrastive_model(model, dataset, device='cuda', batch_size=32):
    """
    Evaluate contrastive model and compute embedding-based metrics.

    Returns:
        Dictionary with:
        - Contrastive embeddings
        - Pairwise distances
        - Labels and metadata
    """
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    all_embeddings = []
    all_labels = []
    all_pdb_ids = []
    all_tiers = []

    for batch in tqdm(loader, desc="Computing embeddings"):
        embeddings = batch['embedding'].to(device)
        contrastive_emb = model(embeddings=embeddings)

        all_embeddings.append(contrastive_emb.cpu())
        all_labels.append(batch['label'])
        all_pdb_ids.extend(batch['pdb_id'])
        all_tiers.extend(batch['tier'])

    all_embeddings = torch.cat(all_embeddings, dim=0)
    all_labels = torch.cat(all_labels, dim=0)

    # Compute pairwise distances
    distance_matrix = torch.cdist(all_embeddings, all_embeddings, p=2).numpy()

    # Compute intra-class and inter-class distances
    pos_mask = all_labels == 1
    neg_mask = all_labels == 0

    intra_pos = distance_matrix[pos_mask][:, pos_mask]
    intra_neg = distance_matrix[neg_mask][:, neg_mask]
    inter = distance_matrix[pos_mask][:, neg_mask]

    # Remove diagonal for intra-class
    intra_pos_vals = intra_pos[np.triu_indices_from(intra_pos, k=1)]
    intra_neg_vals = intra_neg[np.triu_indices_from(intra_neg, k=1)]

    results = {
        'embeddings': all_embeddings.numpy(),
        'labels': all_labels.numpy(),
        'pdb_ids': all_pdb_ids,
        'tiers': all_tiers,
        'intra_pos_dist': float(np.mean(intra_pos_vals)) if len(intra_pos_vals) > 0 else 0.0,
        'intra_neg_dist': float(np.mean(intra_neg_vals)) if len(intra_neg_vals) > 0 else 0.0,
        'inter_dist': float(np.mean(inter)),
        'separation': float(np.mean(inter) - np.mean(intra_pos_vals)) if len(intra_pos_vals) > 0 else 0.0
    }

    return results


@torch.no_grad()
def compute_classification_metrics_quick(model, train_dataset, val_dataset, device='cuda'):
    """
    Quickly compute classification metrics by training logistic regression on embeddings.

    Args:
        model: Trained contrastive model
        train_dataset: Training dataset
        val_dataset: Validation dataset
        device: Device to use

    Returns:
        Dictionary with AUC-ROC, F1, precision, recall
    """
    from sklearn.linear_model import LogisticRegression

    model.eval()

    # Get train embeddings
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=False)
    train_embeddings = []
    train_labels = []

    for batch in train_loader:
        embeddings = batch['embedding'].to(device)
        contrastive_emb = model(embeddings=embeddings)
        train_embeddings.append(contrastive_emb.cpu().numpy())
        train_labels.append(batch['label'].numpy())

    train_embeddings = np.vstack(train_embeddings)
    train_labels = np.concatenate(train_labels)

    # Get val embeddings
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    val_embeddings = []
    val_labels = []

    for batch in val_loader:
        embeddings = batch['embedding'].to(device)
        contrastive_emb = model(embeddings=embeddings)
        val_embeddings.append(contrastive_emb.cpu().numpy())
        val_labels.append(batch['label'].numpy())

    val_embeddings = np.vstack(val_embeddings)
    val_labels = np.concatenate(val_labels)

    # Train logistic regression
    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(train_embeddings, train_labels)

    # Predict
    val_probs = clf.predict_proba(val_embeddings)[:, 1]
    val_preds = clf.predict(val_embeddings)

    # Compute metrics
    try:
        auc = roc_auc_score(val_labels, val_probs) if len(np.unique(val_labels)) > 1 else 0.0
    except:
        auc = 0.0

    try:
        f1 = f1_score(val_labels, val_preds) if len(np.unique(val_labels)) > 1 else 0.0
    except:
        f1 = 0.0

    return {
        'auc_roc': float(auc),
        'f1_score': float(f1)
    }


def train_with_cross_validation(
    csv_path,
    n_splits=5,
    n_epochs=50,
    batch_size=32,
    learning_rate=1e-5,
    checkpoint_dir='checkpoints',
    use_combined_loss=False,
    random_seed=42
):
    """
    Train with stratified K-fold cross-validation.

    Args:
        csv_path: Path to dataset CSV
        n_splits: Number of CV folds
        n_epochs: Epochs per fold
        batch_size: Batch size
        learning_rate: Learning rate
        checkpoint_dir: Directory for checkpoints
        use_combined_loss: If True, use SupCon + Triplet
        random_seed: Random seed

    Returns:
        Dictionary with results from all folds
    """
    # Set random seeds
    torch.manual_seed(random_seed)
    np.random.seed(random_seed)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # Create stratified splits
    print(f"\nCreating {n_splits}-fold stratified splits...")
    splits = create_stratified_splits(csv_path, n_splits=n_splits, random_state=random_seed)

    # Store results
    cv_results = {
        'fold_histories': [],
        'fold_metrics': [],
        'best_val_losses': []
    }

    # Train each fold
    for fold, (train_idx, val_idx) in enumerate(splits, 1):
        print("\n" + "="*80)
        print(f"FOLD {fold}/{n_splits}")
        print("="*80)

        # Create datasets
        train_dataset = PETEnzymeDataset(csv_path, indices=train_idx)
        val_dataset = PETEnzymeDataset(csv_path, indices=val_idx)

        print_split_info(train_dataset, val_dataset, fold=fold)

        # Create data loaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,  # Windows compatibility
            pin_memory=True if device == 'cuda' else False
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=True if device == 'cuda' else False
        )

        # Create model (using config values)
        from config import PROJECTION_DIM, HIDDEN_DIM, WEIGHT_DECAY
        model = ContrastiveSaProt(
            use_pretrained_embeddings=True,
            projection_dim=PROJECTION_DIM,
            hidden_dim=HIDDEN_DIM
        )

        # Create loss function
        if use_combined_loss:
            loss_fn = CombinedContrastiveLoss(
                supcon_weight=1.0,
                triplet_weight=0.5,
                temperature=0.07,
                margin=0.5
            )
        else:
            loss_fn = SupConLoss(temperature=0.07)

        # Create trainer
        trainer = ContrastiveTrainer(
            model=model,
            loss_fn=loss_fn,
            learning_rate=learning_rate,
            weight_decay=WEIGHT_DECAY,
            device=device,
            checkpoint_dir=Path(checkpoint_dir) / f"fold{fold}",
            use_combined_loss=use_combined_loss
        )

        # Train
        history = trainer.train(train_loader, val_loader, n_epochs=n_epochs, fold=fold)

        # Evaluate on validation set
        print(f"\nEvaluating fold {fold}...")
        best_checkpoint = Path(checkpoint_dir) / f"fold{fold}" / f"best_model_fold{fold}.pt"
        trainer.load_checkpoint(best_checkpoint)

        val_results = evaluate_contrastive_model(trainer.model, val_dataset, device=device)

        # Compute classification metrics
        print(f"\nComputing classification metrics...")
        clf_metrics = compute_classification_metrics_quick(trainer.model, train_dataset, val_dataset, device=device)

        # Store results
        cv_results['fold_histories'].append(history)
        cv_results['fold_metrics'].append(val_results)
        cv_results['best_val_losses'].append(min(history['val_loss']))

        print(f"\nFold {fold} Results:")
        print(f"  Best val loss: {min(history['val_loss']):.4f}")
        print(f"  Intra-positive distance: {val_results['intra_pos_dist']:.4f}")
        print(f"  Inter-class distance: {val_results['inter_dist']:.4f}")
        print(f"  Separation: {val_results['separation']:.4f}")
        print(f"  AUC-ROC: {clf_metrics['auc_roc']:.4f}")
        print(f"  F1 Score: {clf_metrics['f1_score']:.4f}")

    # Compute aggregate statistics
    print("\n" + "="*80)
    print("CROSS-VALIDATION SUMMARY")
    print("="*80)

    avg_val_loss = np.mean(cv_results['best_val_losses'])
    std_val_loss = np.std(cv_results['best_val_losses'])

    avg_separation = np.mean([m['separation'] for m in cv_results['fold_metrics']])
    std_separation = np.std([m['separation'] for m in cv_results['fold_metrics']])

    print(f"Validation Loss: {avg_val_loss:.4f} ± {std_val_loss:.4f}")
    print(f"Embedding Separation: {avg_separation:.4f} ± {std_separation:.4f}")

    # Save results
    results_file = Path(checkpoint_dir) / "cv_results.json"
    with open(results_file, 'w') as f:
        # Convert numpy types for JSON serialization
        serializable_results = {
            'best_val_losses': cv_results['best_val_losses'],
            'avg_val_loss': float(avg_val_loss),
            'std_val_loss': float(std_val_loss),
            'avg_separation': float(avg_separation),
            'std_separation': float(std_separation),
            'n_splits': n_splits,
            'n_epochs': n_epochs,
            'batch_size': batch_size,
            'learning_rate': learning_rate,
            'use_combined_loss': use_combined_loss,
            'random_seed': random_seed
        }
        json.dump(serializable_results, f, indent=2)

    print(f"\nResults saved to: {results_file}")

    return cv_results


if __name__ == "__main__":
    # Configuration
    CSV_PATH = Path(__file__).parent.parent / "contrastive_learning_dataset.csv"
    CHECKPOINT_DIR = Path(__file__).parent / "checkpoints"

    N_SPLITS = 5
    N_EPOCHS = 50
    BATCH_SIZE = 32
    LEARNING_RATE = 1e-5
    USE_COMBINED_LOSS = False  # Start with SupCon only
    RANDOM_SEED = 42

    print("="*80)
    print("CONTRASTIVE FINE-TUNING: PET ENZYME CLASSIFICATION")
    print("="*80)
    print(f"\nConfiguration:")
    print(f"  Dataset: {CSV_PATH}")
    print(f"  Cross-validation folds: {N_SPLITS}")
    print(f"  Epochs per fold: {N_EPOCHS}")
    print(f"  Batch size: {BATCH_SIZE}")
    print(f"  Learning rate: {LEARNING_RATE}")
    print(f"  Loss function: {'SupCon + Triplet' if USE_COMBINED_LOSS else 'SupCon only'}")
    print(f"  Random seed: {RANDOM_SEED}")

    # Run training
    results = train_with_cross_validation(
        csv_path=CSV_PATH,
        n_splits=N_SPLITS,
        n_epochs=N_EPOCHS,
        batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        checkpoint_dir=CHECKPOINT_DIR,
        use_combined_loss=USE_COMBINED_LOSS,
        random_seed=RANDOM_SEED
    )

    print("\n" + "="*80)
    print("Training complete!")
    print("="*80)
