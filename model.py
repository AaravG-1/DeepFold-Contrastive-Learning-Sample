"""
Model architecture for contrastive fine-tuning of SaProt for PET enzyme classification.

Uses transfer learning approach:
- Load pre-trained SaProt (650M parameters)
- Freeze first 80% of layers (retain general protein knowledge)
- Fine-tune last 20% + projection head
- Project to lower-dimensional contrastive space (128-dim)
"""

import torch
import torch.nn as nn
from transformers import EsmModel
from pathlib import Path


class ContrastiveSaProt(nn.Module):
    """
    Contrastive learning wrapper for SaProt model.

    Architecture:
    1. Pre-trained SaProt encoder (1280-dim)
    2. Projection head (1280 → 256 → 128)
    3. L2 normalization for contrastive space
    """

    def __init__(
        self,
        saprot_model_name="westlake-repl/SaProt_650M_AF2",
        freeze_ratio=0.8,
        projection_dim=128,
        hidden_dim=256,
        use_pretrained_embeddings=True
    ):
        """
        Args:
            saprot_model_name: HuggingFace model identifier
            freeze_ratio: Fraction of layers to freeze (default: 0.8 = first 80%)
            projection_dim: Final embedding dimension (default: 128)
            hidden_dim: Hidden layer dimension (default: 256)
            use_pretrained_embeddings: If True, work with pre-computed embeddings (no SaProt model loaded)
        """
        super().__init__()

        self.use_pretrained_embeddings = use_pretrained_embeddings
        self.projection_dim = projection_dim

        if not use_pretrained_embeddings:
            # Load pre-trained SaProt model (only if we need to compute embeddings)
            print(f"Loading SaProt model: {saprot_model_name}")
            self.saprot = EsmModel.from_pretrained(saprot_model_name)

            # Freeze early layers
            total_params = list(self.saprot.parameters())
            n_freeze = int(len(total_params) * freeze_ratio)

            print(f"Freezing {n_freeze}/{len(total_params)} parameters ({freeze_ratio*100:.1f}%)")
            for param in total_params[:n_freeze]:
                param.requires_grad = False

            self.embedding_dim = self.saprot.config.hidden_size
        else:
            # Working with pre-computed embeddings
            self.saprot = None
            self.embedding_dim = 1280  # SaProt embedding dimension

        # Projection head for contrastive learning
        self.projection_head = nn.Sequential(
            nn.Linear(self.embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, projection_dim)
        )

        # Initialize projection head weights
        self._init_projection_head()

    def _init_projection_head(self):
        """Initialize projection head with Xavier uniform initialization."""
        for module in self.projection_head:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, embeddings=None, input_ids=None, attention_mask=None):
        """
        Forward pass through model.

        Args:
            embeddings: Pre-computed SaProt embeddings (batch_size, 1280)
            input_ids: Token IDs (only if computing embeddings on-the-fly)
            attention_mask: Attention mask (only if computing embeddings on-the-fly)

        Returns:
            Normalized embeddings in contrastive space (batch_size, projection_dim)
        """
        if self.use_pretrained_embeddings:
            # Use pre-computed embeddings
            if embeddings is None:
                raise ValueError("embeddings must be provided when use_pretrained_embeddings=True")
            saprot_embeddings = embeddings
        else:
            # Compute embeddings with SaProt model
            if input_ids is None or attention_mask is None:
                raise ValueError("input_ids and attention_mask must be provided when use_pretrained_embeddings=False")

            outputs = self.saprot(input_ids=input_ids, attention_mask=attention_mask)
            # Use mean pooling over sequence length
            saprot_embeddings = outputs.last_hidden_state.mean(dim=1)

        # Project to contrastive space
        projected = self.projection_head(saprot_embeddings)

        # L2 normalization (critical for contrastive learning)
        normalized = nn.functional.normalize(projected, p=2, dim=1)

        return normalized

    def get_embedding(self, embeddings=None, input_ids=None, attention_mask=None):
        """Get contrastive embeddings (same as forward, but explicit name)."""
        return self.forward(embeddings=embeddings, input_ids=input_ids, attention_mask=attention_mask)


class ClassificationHead(nn.Module):
    """
    Binary classification head on top of contrastive embeddings.

    Used after contrastive training for final classifier.
    """

    def __init__(self, embedding_dim=128, hidden_dim=64):
        super().__init__()

        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )

    def forward(self, embeddings):
        """
        Args:
            embeddings: Normalized contrastive embeddings (batch_size, embedding_dim)

        Returns:
            Binary probabilities (batch_size, 1)
        """
        return self.classifier(embeddings)


class ContrastiveClassifier(nn.Module):
    """
    Combined model: ContrastiveSaProt + ClassificationHead.

    For end-to-end training or inference.
    """

    def __init__(
        self,
        contrastive_model,
        classification_head=None,
        freeze_contrastive=False
    ):
        """
        Args:
            contrastive_model: Pre-trained ContrastiveSaProt model
            classification_head: Optional ClassificationHead (creates new if None)
            freeze_contrastive: If True, freeze contrastive encoder during classifier training
        """
        super().__init__()

        self.contrastive_model = contrastive_model
        self.classification_head = classification_head or ClassificationHead(
            embedding_dim=contrastive_model.projection_dim
        )

        if freeze_contrastive:
            for param in self.contrastive_model.parameters():
                param.requires_grad = False

    def forward(self, embeddings=None, input_ids=None, attention_mask=None):
        """
        End-to-end forward pass.

        Returns:
            Dictionary with:
            - 'logits': Raw predictions (batch_size, 1)
            - 'embeddings': Contrastive embeddings (batch_size, projection_dim)
        """
        # Get contrastive embeddings
        contrastive_embeddings = self.contrastive_model(
            embeddings=embeddings,
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        # Classify
        logits = self.classification_head(contrastive_embeddings)

        return {
            'logits': logits,
            'embeddings': contrastive_embeddings
        }


def count_parameters(model):
    """Count trainable vs frozen parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total - trainable

    return {
        'total': total,
        'trainable': trainable,
        'frozen': frozen,
        'trainable_pct': (trainable / total * 100) if total > 0 else 0
    }


if __name__ == "__main__":
    print("Testing ContrastiveSaProt model...")

    # Test with pre-computed embeddings (our use case)
    print("\n" + "="*60)
    print("Mode 1: Pre-computed embeddings")
    model = ContrastiveSaProt(use_pretrained_embeddings=True, projection_dim=128)

    # Create fake batch
    batch_size = 16
    fake_embeddings = torch.randn(batch_size, 1280)

    # Forward pass
    output = model(embeddings=fake_embeddings)
    print(f"Input shape: {fake_embeddings.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Output L2 norms: {torch.norm(output, p=2, dim=1)}")  # Should be all 1.0

    # Count parameters
    params = count_parameters(model)
    print(f"\nModel parameters:")
    print(f"  Total: {params['total']:,}")
    print(f"  Trainable: {params['trainable']:,} ({params['trainable_pct']:.1f}%)")
    print(f"  Frozen: {params['frozen']:,}")

    # Test classification head
    print("\n" + "="*60)
    print("Testing ClassificationHead...")
    classifier = ClassificationHead(embedding_dim=128)
    logits = classifier(output)
    print(f"Classification logits shape: {logits.shape}")
    print(f"Sample predictions: {logits[:5].squeeze()}")

    # Test combined model
    print("\n" + "="*60)
    print("Testing ContrastiveClassifier...")
    combined_model = ContrastiveClassifier(model)
    combined_output = combined_model(embeddings=fake_embeddings)
    print(f"Combined output keys: {combined_output.keys()}")
    print(f"Logits shape: {combined_output['logits'].shape}")
    print(f"Embeddings shape: {combined_output['embeddings'].shape}")

    print("\n" + "="*60)
    print("Model module test complete!")
