"""
Contrastive loss functions for PET enzyme classification.

Implements multiple contrastive losses:
1. SupCon (Supervised Contrastive Learning) - Khosla et al. 2020
2. Triplet Loss with hard negative mining
3. NT-Xent (Normalized Temperature-scaled Cross Entropy) - SimCLR

SupCon is recommended for this task as it:
- Uses supervised labels (PET vs non-PET)
- Pulls same-class samples together
- Pushes different-class samples apart
- Works well with small datasets (96 samples)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SupConLoss(nn.Module):
    """
    Supervised Contrastive Learning loss (SupCon).

    From: "Supervised Contrastive Learning" (Khosla et al., NeurIPS 2020)
    Paper: https://arxiv.org/abs/2004.11362

    For each anchor sample, pulls together all samples with the same label
    and pushes away samples with different labels.

    Key property: Batch of N samples generates N*(N-1) pairwise comparisons,
    dramatically increasing effective sample size.
    """

    def __init__(self, temperature=0.07, base_temperature=0.07):
        """
        Args:
            temperature: Temperature parameter for scaling (default: 0.07)
            base_temperature: Base temperature for normalization
        """
        super().__init__()
        self.temperature = temperature
        self.base_temperature = base_temperature

    def forward(self, features, labels):
        """
        Compute SupCon loss.

        Args:
            features: Normalized embeddings (batch_size, embedding_dim)
                     MUST be L2-normalized (norm=1)
            labels: Ground truth labels (batch_size,)

        Returns:
            Scalar loss value
        """
        device = features.device
        batch_size = features.shape[0]

        # Ensure labels are the right shape
        labels = labels.contiguous().view(-1, 1)

        # Create mask for positive pairs (same label)
        mask = torch.eq(labels, labels.T).float().to(device)

        # Compute similarity matrix (cosine similarity since features are normalized)
        # Shape: (batch_size, batch_size)
        similarity_matrix = torch.matmul(features, features.T)

        # For numerical stability, subtract max
        logits_max, _ = torch.max(similarity_matrix, dim=1, keepdim=True)
        logits = similarity_matrix - logits_max.detach()

        # Scale by temperature
        logits = logits / self.temperature

        # Create mask to exclude self-comparisons
        logits_mask = torch.ones_like(mask) - torch.eye(batch_size).to(device)

        # Mask out self-comparisons
        mask = mask * logits_mask

        # Compute log probabilities
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True) + 1e-12)

        # Compute mean of log-likelihood over positive pairs
        # mask.sum(1): number of positive pairs for each sample
        mask_sum = mask.sum(dim=1)
        mask_sum = torch.where(mask_sum == 0, torch.ones_like(mask_sum), mask_sum)  # Avoid division by zero

        mean_log_prob_pos = (mask * log_prob).sum(dim=1) / mask_sum

        # Loss is negative log-likelihood
        loss = -(self.temperature / self.base_temperature) * mean_log_prob_pos
        loss = loss.mean()

        return loss


class TripletLossWithHardNegativeMining(nn.Module):
    """
    Triplet loss with hard negative mining.

    Particularly useful for multi-tier dataset:
    - Tier 1 (hard negatives) should be close to positives (small margin)
    - Tier 3 (easy negatives) should be far from positives (large margin)

    For each positive sample:
    - Find hardest negative (closest in embedding space)
    - Enforce margin between positive and negative
    """

    def __init__(self, margin=0.5, use_tier_weighting=True):
        """
        Args:
            margin: Minimum distance between positive and negative (default: 0.5)
            use_tier_weighting: If True, weight loss by negative tier difficulty
        """
        super().__init__()
        self.margin = margin
        self.use_tier_weighting = use_tier_weighting

    def forward(self, embeddings, labels, tiers=None):
        """
        Compute triplet loss with hard negative mining.

        Args:
            embeddings: Normalized embeddings (batch_size, embedding_dim)
            labels: Ground truth labels (batch_size,) - 0 or 1
            tiers: Tier information for negatives (batch_size,) - None, 1, 2, or 3

        Returns:
            Scalar loss value
        """
        device = embeddings.device

        # Split into positives and negatives
        pos_mask = labels == 1
        neg_mask = labels == 0

        if pos_mask.sum() == 0 or neg_mask.sum() == 0:
            # Need both positives and negatives
            return torch.tensor(0.0, device=device)

        pos_embeddings = embeddings[pos_mask]
        neg_embeddings = embeddings[neg_mask]

        # Compute pairwise distances (Euclidean distance)
        # Shape: (n_pos, n_neg)
        distances = torch.cdist(pos_embeddings, neg_embeddings, p=2)

        # For each positive, find hardest negative (smallest distance)
        hardest_neg_distances, hardest_neg_indices = distances.min(dim=1)

        # Compute positive pair distances (distance to other positives)
        # Shape: (n_pos, n_pos)
        pos_distances = torch.cdist(pos_embeddings, pos_embeddings, p=2)

        # Mask out self-comparisons
        pos_mask_matrix = 1 - torch.eye(pos_embeddings.shape[0], device=device)
        pos_distances = pos_distances * pos_mask_matrix + (1 - pos_mask_matrix) * 1e9  # Large value for self

        # For each positive, find hardest positive (largest distance)
        hardest_pos_distances, _ = pos_distances.min(dim=1)

        # Triplet loss: max(0, d(a,p) - d(a,n) + margin)
        loss = F.relu(hardest_pos_distances - hardest_neg_distances + self.margin)

        # Optional: Weight by tier difficulty
        if self.use_tier_weighting and tiers is not None:
            # Get tiers for hardest negatives
            neg_tiers = tiers[neg_mask]
            hardest_neg_tiers = neg_tiers[hardest_neg_indices]

            # Weight: Tier 1 (hard) = 2.0, Tier 2 (medium) = 1.0, Tier 3 (easy) = 0.5
            tier_weights = torch.where(hardest_neg_tiers == 1.0, 2.0,
                          torch.where(hardest_neg_tiers == 2.0, 1.0, 0.5))

            loss = loss * tier_weights

        return loss.mean()


class NTXentLoss(nn.Module):
    """
    NT-Xent (Normalized Temperature-scaled Cross Entropy) loss.

    From SimCLR paper (Chen et al., ICML 2020).
    Similar to SupCon but designed for self-supervised learning.
    Can be adapted for supervised learning.
    """

    def __init__(self, temperature=0.5):
        super().__init__()
        self.temperature = temperature

    def forward(self, features, labels):
        """
        Compute NT-Xent loss.

        Args:
            features: Normalized embeddings (batch_size, embedding_dim)
            labels: Ground truth labels (batch_size,)

        Returns:
            Scalar loss value
        """
        device = features.device
        batch_size = features.shape[0]

        # Similarity matrix
        similarity_matrix = torch.matmul(features, features.T) / self.temperature

        # Create positive pair mask
        labels = labels.contiguous().view(-1, 1)
        mask = torch.eq(labels, labels.T).float().to(device)

        # Remove diagonal (self-similarity)
        mask = mask - torch.eye(batch_size, device=device)

        # For each sample, compute loss against all other samples
        # Numerator: sum of exp(similarity) for positive pairs
        # Denominator: sum of exp(similarity) for all pairs (except self)

        # Mask out diagonal
        logits_mask = 1 - torch.eye(batch_size, device=device)

        # Compute exp and mask self
        exp_logits = torch.exp(similarity_matrix) * logits_mask

        # Log-sum-exp for denominator
        log_prob = similarity_matrix - torch.log(exp_logits.sum(dim=1, keepdim=True) + 1e-12)

        # Compute mean log-likelihood over positive pairs
        mask_sum = mask.sum(dim=1)
        mask_sum = torch.where(mask_sum == 0, torch.ones_like(mask_sum), mask_sum)

        mean_log_prob_pos = (mask * log_prob).sum(dim=1) / mask_sum

        loss = -mean_log_prob_pos.mean()

        return loss


class CombinedContrastiveLoss(nn.Module):
    """
    Combined loss: SupCon + Triplet with tier weighting.

    Leverages both:
    - SupCon: Global structure (all pairwise comparisons)
    - Triplet: Hard negative mining (focus on difficult boundaries)
    """

    def __init__(
        self,
        supcon_weight=1.0,
        triplet_weight=0.5,
        temperature=0.07,
        margin=0.5
    ):
        """
        Args:
            supcon_weight: Weight for SupCon loss (default: 1.0)
            triplet_weight: Weight for triplet loss (default: 0.5)
            temperature: Temperature for SupCon (default: 0.07)
            margin: Margin for triplet loss (default: 0.5)
        """
        super().__init__()
        self.supcon = SupConLoss(temperature=temperature)
        self.triplet = TripletLossWithHardNegativeMining(margin=margin)
        self.supcon_weight = supcon_weight
        self.triplet_weight = triplet_weight

    def forward(self, features, labels, tiers=None):
        """
        Compute combined loss.

        Args:
            features: Normalized embeddings
            labels: Ground truth labels
            tiers: Tier information for negatives

        Returns:
            Dictionary with individual and total losses
        """
        supcon_loss = self.supcon(features, labels)
        triplet_loss = self.triplet(features, labels, tiers)

        total_loss = (
            self.supcon_weight * supcon_loss +
            self.triplet_weight * triplet_loss
        )

        return {
            'total': total_loss,
            'supcon': supcon_loss,
            'triplet': triplet_loss
        }


if __name__ == "__main__":
    print("Testing contrastive loss functions...")

    # Create fake batch
    batch_size = 16
    embedding_dim = 128

    # Normalized embeddings (simulate contrastive space)
    features = torch.randn(batch_size, embedding_dim)
    features = F.normalize(features, p=2, dim=1)

    # Labels: 8 positives, 8 negatives
    labels = torch.cat([torch.ones(8), torch.zeros(8)]).long()

    # Tiers for negatives: mix of tier 1, 2, 3
    tiers = torch.cat([
        torch.full((8,), float('nan')),  # Positives have no tier
        torch.tensor([1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 3.0, 3.0])  # Negatives
    ])

    print("\n" + "="*60)
    print("Testing SupCon Loss...")
    supcon = SupConLoss(temperature=0.07)
    loss = supcon(features, labels)
    print(f"SupCon loss: {loss.item():.4f}")

    print("\n" + "="*60)
    print("Testing Triplet Loss...")
    triplet = TripletLossWithHardNegativeMining(margin=0.5)
    loss = triplet(features, labels, tiers)
    print(f"Triplet loss: {loss.item():.4f}")

    print("\n" + "="*60)
    print("Testing NT-Xent Loss...")
    ntxent = NTXentLoss(temperature=0.5)
    loss = ntxent(features, labels)
    print(f"NT-Xent loss: {loss.item():.4f}")

    print("\n" + "="*60)
    print("Testing Combined Loss...")
    combined = CombinedContrastiveLoss()
    losses = combined(features, labels, tiers)
    print(f"Total loss: {losses['total'].item():.4f}")
    print(f"  SupCon: {losses['supcon'].item():.4f}")
    print(f"  Triplet: {losses['triplet'].item():.4f}")

    print("\n" + "="*60)
    print("Loss module test complete!")
