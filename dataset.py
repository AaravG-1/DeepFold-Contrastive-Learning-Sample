"""
Dataset loader for contrastive fine-tuning of PET enzyme classifier.

Loads pre-computed SaProt embeddings from CSV and provides PyTorch Dataset interface
with support for stratified splits by tier.
"""

import ast
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import StratifiedKFold
from pathlib import Path


class PETEnzymeDataset(Dataset):
    """
    Dataset for contrastive learning on PET enzymes.

    Loads pre-computed embeddings from CSV file with format:
    - pdb_id: Structure identifier
    - label: 1 for PET enzyme, 0 for decoy
    - tier: None for positives, 1/2/3 for hard/medium/easy negatives
    - embedding: 1280-dim SaProt embedding as string representation of list
    """

    def __init__(self, csv_path, indices=None):
        """
        Args:
            csv_path: Path to contrastive_learning_dataset.csv
            indices: Optional list of row indices to use (for train/val/test splits)
        """
        self.df = pd.read_csv(csv_path)

        if indices is not None:
            self.df = self.df.iloc[indices].reset_index(drop=True)

        # Parse embeddings from string to tensors (only once during init)
        self.embeddings = []
        for idx, row in self.df.iterrows():
            embedding_str = row['embedding']
            embedding_list = ast.literal_eval(embedding_str)
            embedding_tensor = torch.tensor(embedding_list, dtype=torch.float32)
            self.embeddings.append(embedding_tensor)

        self.labels = torch.tensor(self.df['label'].values, dtype=torch.long)
        self.pdb_ids = self.df['pdb_id'].values
        self.tiers = self.df['tier'].values

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        """
        Returns:
            embedding: 1280-dim tensor
            label: 0 or 1
            pdb_id: Structure identifier
            tier: None for positives, 1/2/3 for negatives
        """
        return {
            'embedding': self.embeddings[idx],
            'label': self.labels[idx],
            'pdb_id': self.pdb_ids[idx],
            'tier': self.tiers[idx]
        }


def create_stratified_splits(csv_path, n_splits=5, random_state=42):
    """
    Create stratified K-fold splits for cross-validation.

    Stratifies by both label AND tier to ensure balanced representation
    of hard/medium/easy negatives across folds.

    Args:
        csv_path: Path to dataset CSV
        n_splits: Number of folds (default: 5)
        random_state: Random seed for reproducibility

    Returns:
        List of (train_indices, val_indices) tuples for each fold
    """
    df = pd.read_csv(csv_path)

    # Create stratification key: "label_tier"
    # Positives: "1_pos", Negatives: "0_1", "0_2", "0_3"
    stratify_key = []
    for _, row in df.iterrows():
        if row['label'] == 1:
            stratify_key.append('1_pos')
        else:
            stratify_key.append(f"0_{int(row['tier'])}")

    stratify_key = np.array(stratify_key)

    # Create stratified K-fold splits
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    splits = []

    for train_idx, val_idx in skf.split(df, stratify_key):
        splits.append((train_idx, val_idx))

    return splits


def get_tier_distribution(dataset):
    """
    Get distribution of samples by tier for a dataset.

    Returns:
        dict: {tier: count} for positives and each negative tier
    """
    tiers = [sample['tier'] for sample in dataset]
    labels = [sample['label'].item() for sample in dataset]

    distribution = {
        'positives': sum(1 for l in labels if l == 1),
        'tier_1': sum(1 for t, l in zip(tiers, labels) if l == 0 and t == 1.0),
        'tier_2': sum(1 for t, l in zip(tiers, labels) if l == 0 and t == 2.0),
        'tier_3': sum(1 for t, l in zip(tiers, labels) if l == 0 and t == 3.0)
    }

    return distribution


def print_split_info(train_dataset, val_dataset, fold=None):
    """Print information about train/val split."""
    fold_str = f"Fold {fold}" if fold is not None else "Split"

    print(f"\n{fold_str} Information:")
    print(f"  Train size: {len(train_dataset)}")
    print(f"  Val size: {len(val_dataset)}")

    train_dist = get_tier_distribution(train_dataset)
    val_dist = get_tier_distribution(val_dataset)

    print(f"\n  Train distribution:")
    for key, count in train_dist.items():
        print(f"    {key}: {count}")

    print(f"\n  Val distribution:")
    for key, count in val_dist.items():
        print(f"    {key}: {count}")


if __name__ == "__main__":
    # Test dataset loading
    csv_path = Path(__file__).parent.parent / "contrastive_learning_dataset.csv"

    print("Testing dataset loading...")
    dataset = PETEnzymeDataset(csv_path)
    print(f"Loaded {len(dataset)} samples")

    # Test sample
    sample = dataset[0]
    print(f"\nSample 0:")
    print(f"  PDB ID: {sample['pdb_id']}")
    print(f"  Label: {sample['label'].item()}")
    print(f"  Tier: {sample['tier']}")
    print(f"  Embedding shape: {sample['embedding'].shape}")

    # Test stratified splits
    print("\n" + "="*60)
    print("Testing stratified K-fold splits...")
    splits = create_stratified_splits(csv_path, n_splits=5, random_state=42)

    for fold, (train_idx, val_idx) in enumerate(splits, 1):
        train_dataset = PETEnzymeDataset(csv_path, indices=train_idx)
        val_dataset = PETEnzymeDataset(csv_path, indices=val_idx)
        print_split_info(train_dataset, val_dataset, fold=fold)

    print("\n" + "="*60)
    print("Dataset module test complete!")
