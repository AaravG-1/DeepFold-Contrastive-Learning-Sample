"""
Evaluation script for trained contrastive models.

Computes:
- Classification metrics (AUC-ROC, F1, precision, recall)
- Per-tier performance (how well model separates each difficulty tier)
- Embedding quality metrics (separation, clustering)
- Visualization of embedding space
"""

import torch
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import (
    roc_auc_score, f1_score, precision_score, recall_score,
    precision_recall_curve, roc_curve, confusion_matrix
)
from sklearn.linear_model import LogisticRegressionCV
from sklearn.neighbors import NearestNeighbors
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from tqdm import tqdm
import json

from dataset import PETEnzymeDataset
from model import ContrastiveSaProt


class ContrastiveModelEvaluator:
    """Evaluator for contrastive models."""

    def __init__(self, model, device='cuda' if torch.cuda.is_available() else 'cpu'):
        """
        Args:
            model: Trained ContrastiveSaProt model
            device: Device to run evaluation on
        """
        self.model = model.to(device)
        self.model.eval()
        self.device = device

    @torch.no_grad()
    def get_embeddings(self, dataset, batch_size=32):
        """
        Extract contrastive embeddings for entire dataset.

        Returns:
            Dictionary with embeddings, labels, and metadata
        """
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

        all_embeddings = []
        all_labels = []
        all_pdb_ids = []
        all_tiers = []

        for batch in tqdm(loader, desc="Extracting embeddings"):
            embeddings = batch['embedding'].to(self.device)
            contrastive_emb = self.model(embeddings=embeddings)

            all_embeddings.append(contrastive_emb.cpu().numpy())
            all_labels.append(batch['label'].numpy())
            all_pdb_ids.extend(batch['pdb_id'])
            all_tiers.extend([t if not np.isnan(t) else None for t in batch['tier']])

        return {
            'embeddings': np.vstack(all_embeddings),
            'labels': np.concatenate(all_labels),
            'pdb_ids': all_pdb_ids,
            'tiers': all_tiers
        }

    def compute_classification_metrics(self, train_data, test_data):
        """
        Train a linear classifier on contrastive embeddings and evaluate.

        This measures how separable the learned embeddings are.

        Args:
            train_data: Dictionary from get_embeddings (training set)
            test_data: Dictionary from get_embeddings (test set)

        Returns:
            Dictionary with classification metrics
        """
        print("\nTraining linear classifier on contrastive embeddings...")

        # Train logistic regression
        clf = LogisticRegressionCV(
            cv=5,
            max_iter=1000,
            random_state=42,
            n_jobs=-1
        )
        clf.fit(train_data['embeddings'], train_data['labels'])

        # Predict on test set
        y_pred_proba = clf.predict_proba(test_data['embeddings'])[:, 1]
        y_pred = clf.predict(test_data['embeddings'])
        y_true = test_data['labels']

        # Compute metrics
        auc = roc_auc_score(y_true, y_pred_proba)
        f1 = f1_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred)
        recall = recall_score(y_true, y_pred)

        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm.ravel()

        metrics = {
            'auc_roc': float(auc),
            'f1_score': float(f1),
            'precision': float(precision),
            'recall': float(recall),
            'true_positives': int(tp),
            'false_positives': int(fp),
            'true_negatives': int(tn),
            'false_negatives': int(fn),
            'confusion_matrix': cm.tolist()
        }

        return metrics, clf, y_pred_proba

    def compute_per_tier_metrics(self, data, predictions):
        """
        Compute classification metrics per negative tier.

        Measures how well model separates positives from each difficulty level.

        Args:
            data: Dictionary from get_embeddings
            predictions: Predicted probabilities from classifier

        Returns:
            Dictionary with per-tier metrics
        """
        labels = data['labels']
        tiers = data['tiers']

        # Get indices for each tier
        pos_mask = labels == 1
        tier1_mask = np.array([t == 1.0 for t in tiers])
        tier2_mask = np.array([t == 2.0 for t in tiers])
        tier3_mask = np.array([t == 3.0 for t in tiers])

        per_tier_metrics = {}

        for tier_name, tier_mask in [
            ('tier_1_hard', tier1_mask),
            ('tier_2_medium', tier2_mask),
            ('tier_3_easy', tier3_mask)
        ]:
            # Create binary classification: positives vs this tier
            tier_subset = pos_mask | tier_mask

            if tier_subset.sum() == 0:
                continue

            subset_labels = labels[tier_subset]
            subset_preds = predictions[tier_subset]

            # Compute AUC for this tier
            if len(np.unique(subset_labels)) > 1:  # Need both classes
                tier_auc = roc_auc_score(subset_labels, subset_preds)
            else:
                tier_auc = None

            # Average prediction for this tier
            tier_avg_pred = float(np.mean(subset_preds[~pos_mask[tier_subset]]))

            per_tier_metrics[tier_name] = {
                'auc': float(tier_auc) if tier_auc is not None else None,
                'avg_prediction': tier_avg_pred,
                'n_samples': int(tier_mask.sum())
            }

        return per_tier_metrics

    def compute_embedding_quality(self, data):
        """
        Compute embedding space quality metrics.

        Measures:
        - Intra-class distances (how tight clusters are)
        - Inter-class distances (how separated classes are)
        - Separation score (inter / intra ratio)

        Args:
            data: Dictionary from get_embeddings

        Returns:
            Dictionary with embedding quality metrics
        """
        embeddings = data['embeddings']
        labels = data['labels']

        pos_mask = labels == 1
        neg_mask = labels == 0

        pos_embeddings = embeddings[pos_mask]
        neg_embeddings = embeddings[neg_mask]

        # Compute pairwise distances
        from scipy.spatial.distance import cdist

        # Intra-class distances
        if len(pos_embeddings) > 1:
            pos_distances = cdist(pos_embeddings, pos_embeddings, metric='euclidean')
            intra_pos = pos_distances[np.triu_indices_from(pos_distances, k=1)].mean()
        else:
            intra_pos = 0.0

        if len(neg_embeddings) > 1:
            neg_distances = cdist(neg_embeddings, neg_embeddings, metric='euclidean')
            intra_neg = neg_distances[np.triu_indices_from(neg_distances, k=1)].mean()
        else:
            intra_neg = 0.0

        # Inter-class distances
        inter_distances = cdist(pos_embeddings, neg_embeddings, metric='euclidean')
        inter = inter_distances.mean()

        # Separation score
        separation = inter - intra_pos if intra_pos > 0 else 0.0

        return {
            'intra_positive': float(intra_pos),
            'intra_negative': float(intra_neg),
            'inter_class': float(inter),
            'separation': float(separation),
            'separation_ratio': float(inter / intra_pos) if intra_pos > 0 else 0.0
        }

    def find_nearest_neighbors(self, data, k=5):
        """
        Find k nearest neighbors for each sample.

        Useful for understanding what the model considers "similar".

        Args:
            data: Dictionary from get_embeddings
            k: Number of neighbors to find

        Returns:
            Dictionary with neighbor information
        """
        embeddings = data['embeddings']
        labels = data['labels']
        pdb_ids = data['pdb_ids']

        # Fit k-NN
        knn = NearestNeighbors(n_neighbors=k+1, metric='euclidean')
        knn.fit(embeddings)

        distances, indices = knn.kneighbors(embeddings)

        # Analyze neighbors (excluding self at index 0)
        neighbor_analysis = []

        for i, (dists, idxs) in enumerate(zip(distances, indices)):
            sample_label = labels[i]
            neighbor_labels = labels[idxs[1:]]  # Exclude self

            # Count same-class neighbors
            same_class_neighbors = (neighbor_labels == sample_label).sum()

            neighbor_analysis.append({
                'pdb_id': pdb_ids[i],
                'label': int(sample_label),
                'same_class_neighbors': int(same_class_neighbors),
                'avg_distance': float(dists[1:].mean()),
                'nearest_distance': float(dists[1]),
                'farthest_distance': float(dists[-1])
            })

        return neighbor_analysis

    def plot_embedding_space(self, data, save_path=None):
        """
        Visualize embedding space with t-SNE or UMAP.

        Args:
            data: Dictionary from get_embeddings
            save_path: Path to save plot (optional)
        """
        try:
            from sklearn.manifold import TSNE

            print("\nComputing t-SNE projection...")
            tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(data['embeddings'])-1))
            embeddings_2d = tsne.fit_transform(data['embeddings'])

            # Create plot
            fig, ax = plt.subplots(figsize=(10, 8))

            # Plot by label
            labels = data['labels']
            tiers = data['tiers']

            # Positives
            pos_mask = labels == 1
            ax.scatter(
                embeddings_2d[pos_mask, 0],
                embeddings_2d[pos_mask, 1],
                c='green', s=100, alpha=0.6,
                marker='o', label='PET Enzymes (Positive)',
                edgecolors='black', linewidth=0.5
            )

            # Negatives by tier
            tier_colors = {1.0: 'red', 2.0: 'orange', 3.0: 'yellow'}
            tier_labels = {1.0: 'Tier 1 (Hard)', 2.0: 'Tier 2 (Medium)', 3.0: 'Tier 3 (Easy)'}

            for tier_val, color in tier_colors.items():
                tier_mask = np.array([t == tier_val for t in tiers])
                if tier_mask.sum() > 0:
                    ax.scatter(
                        embeddings_2d[tier_mask, 0],
                        embeddings_2d[tier_mask, 1],
                        c=color, s=100, alpha=0.6,
                        marker='x', label=tier_labels[tier_val],
                        linewidth=2
                    )

            ax.set_xlabel('t-SNE Dimension 1', fontsize=12)
            ax.set_ylabel('t-SNE Dimension 2', fontsize=12)
            ax.set_title('Contrastive Embedding Space (t-SNE)', fontsize=14, fontweight='bold')
            ax.legend(fontsize=10)
            ax.grid(True, alpha=0.3)

            plt.tight_layout()

            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                print(f"Saved plot to: {save_path}")

            plt.show()

        except ImportError:
            print("Warning: sklearn not available for t-SNE visualization")

    def generate_evaluation_report(self, train_data, test_data, output_dir):
        """
        Generate comprehensive evaluation report.

        Args:
            train_data: Training set data from get_embeddings
            test_data: Test set data from get_embeddings
            output_dir: Directory to save report and plots
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True, parents=True)

        print("\n" + "="*80)
        print("EVALUATION REPORT")
        print("="*80)

        # Classification metrics
        metrics, clf, predictions = self.compute_classification_metrics(train_data, test_data)

        print("\nClassification Metrics (Test Set):")
        print(f"  AUC-ROC: {metrics['auc_roc']:.4f}")
        print(f"  F1 Score: {metrics['f1_score']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall: {metrics['recall']:.4f}")
        print(f"\nConfusion Matrix:")
        print(f"  True Positives: {metrics['true_positives']}")
        print(f"  False Positives: {metrics['false_positives']}")
        print(f"  True Negatives: {metrics['true_negatives']}")
        print(f"  False Negatives: {metrics['false_negatives']}")

        # Per-tier metrics
        per_tier = self.compute_per_tier_metrics(test_data, predictions)

        print("\nPer-Tier Performance:")
        for tier_name, tier_metrics in per_tier.items():
            print(f"  {tier_name}:")
            print(f"    AUC: {tier_metrics['auc']:.4f}" if tier_metrics['auc'] else "    AUC: N/A")
            print(f"    Avg Prediction: {tier_metrics['avg_prediction']:.4f}")
            print(f"    N Samples: {tier_metrics['n_samples']}")

        # Embedding quality
        emb_quality = self.compute_embedding_quality(test_data)

        print("\nEmbedding Quality Metrics:")
        print(f"  Intra-positive distance: {emb_quality['intra_positive']:.4f}")
        print(f"  Intra-negative distance: {emb_quality['intra_negative']:.4f}")
        print(f"  Inter-class distance: {emb_quality['inter_class']:.4f}")
        print(f"  Separation: {emb_quality['separation']:.4f}")
        print(f"  Separation ratio: {emb_quality['separation_ratio']:.2f}x")

        # Save report
        report = {
            'classification_metrics': metrics,
            'per_tier_metrics': per_tier,
            'embedding_quality': emb_quality
        }

        report_file = output_dir / "evaluation_report.json"
        with open(report_file, 'w') as f:
            json.dump(report, f, indent=2)

        print(f"\nReport saved to: {report_file}")

        # Generate visualization
        try:
            plot_path = output_dir / "embedding_space_tsne.png"
            self.plot_embedding_space(test_data, save_path=plot_path)
        except Exception as e:
            print(f"Warning: Could not generate t-SNE plot: {e}")

        return report


def evaluate_checkpoint(checkpoint_path, csv_path, train_indices=None, test_indices=None, output_dir="evaluation"):
    """
    Evaluate a trained model checkpoint.

    Args:
        checkpoint_path: Path to model checkpoint
        csv_path: Path to dataset CSV
        train_indices: Indices for training set (for fitting classifier)
        test_indices: Indices for test set
        output_dir: Directory to save evaluation results
    """
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Load model
    print(f"Loading model from: {checkpoint_path}")
    model = ContrastiveSaProt(use_pretrained_embeddings=True)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])

    # Create evaluator
    evaluator = ContrastiveModelEvaluator(model, device=device)

    # Load datasets
    if train_indices is None or test_indices is None:
        # Use entire dataset for both (not recommended, but works for quick eval)
        print("Warning: Using entire dataset for both train and test (no split provided)")
        dataset = PETEnzymeDataset(csv_path)
        train_data = evaluator.get_embeddings(dataset)
        test_data = train_data
    else:
        train_dataset = PETEnzymeDataset(csv_path, indices=train_indices)
        test_dataset = PETEnzymeDataset(csv_path, indices=test_indices)

        print("Extracting train embeddings...")
        train_data = evaluator.get_embeddings(train_dataset)

        print("Extracting test embeddings...")
        test_data = evaluator.get_embeddings(test_dataset)

    # Generate report
    report = evaluator.generate_evaluation_report(train_data, test_data, output_dir)

    return report


if __name__ == "__main__":
    # Example: Evaluate best model from fold 1
    CHECKPOINT_PATH = Path(__file__).parent / "checkpoints" / "fold1" / "best_model_fold1.pt"
    CSV_PATH = Path(__file__).parent.parent / "contrastive_learning_dataset.csv"
    OUTPUT_DIR = Path(__file__).parent / "evaluation" / "fold1"

    if CHECKPOINT_PATH.exists():
        print(f"Evaluating: {CHECKPOINT_PATH}")
        report = evaluate_checkpoint(
            checkpoint_path=CHECKPOINT_PATH,
            csv_path=CSV_PATH,
            output_dir=OUTPUT_DIR
        )
    else:
        print(f"Checkpoint not found: {CHECKPOINT_PATH}")
        print("Please train a model first using train.py")
