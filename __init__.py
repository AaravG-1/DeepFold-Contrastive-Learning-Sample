"""
Contrastive Fine-Tuning for PET Enzyme Classification

A complete implementation of supervised contrastive learning for classifying
PET-degrading enzymes using pre-trained SaProt embeddings.

Key Features:
- Transfer learning from SaProt (650M parameters)
- Supervised Contrastive Learning (SupCon loss)
- Works with small datasets (96 samples)
- Stratified K-fold cross-validation
- Comprehensive evaluation metrics

Quick Start:
    >>> from train import train_with_cross_validation
    >>> results = train_with_cross_validation(
    ...     csv_path='../contrastive_learning_dataset.csv',
    ...     n_splits=5,
    ...     n_epochs=50
    ... )

For more details, see README.md
"""

from .model import ContrastiveSaProt, ClassificationHead, ContrastiveClassifier
from .loss import SupConLoss, TripletLossWithHardNegativeMining, CombinedContrastiveLoss
from .dataset import PETEnzymeDataset, create_stratified_splits

__version__ = '1.0.0'
__author__ = 'Claude Sonnet 4.5'
__all__ = [
    'ContrastiveSaProt',
    'ClassificationHead',
    'ContrastiveClassifier',
    'SupConLoss',
    'TripletLossWithHardNegativeMining',
    'CombinedContrastiveLoss',
    'PETEnzymeDataset',
    'create_stratified_splits'
]
