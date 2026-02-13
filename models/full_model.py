# models/full_model.py
import torch
import torch.nn as nn
from typing import List, Dict, Tuple, Optional
import logging

from models.encoder import TransformerEncoder
from models.pooling import get_pooling_module
from models.classifier import get_classifier
from models.equivariant import get_equivariant_module  # NEW

logger = logging.getLogger(__name__)


class PredictiveSetModel(nn.Module):
    """
    Complete model for set-based hate speech detection.

    Architecture:
        tweets → Encoder → tweet embeddings → [Equivariant block]* → Pooling → set embedding → Classifier → logits
    """

    def __init__(
        self,
        encoder_name: str = "distilbert-base-uncased",
        pooling_type: str = "mean",
        classifier_type: str = "mlp",
        num_classes: int = 3,
        max_length: int = 128,
        hidden_dim: int = 256,
        dropout: float = 0.3,
        freeze_encoder: bool = False,
        # ----------------------------
        # NEW: Equivariant configuration
        use_equivariant: bool = False,
        equivariant_type: str = "none",      # 'none' | 'deepsets' | 'attention'
        equivariant_layers: int = 1,
        equivariant_hidden: int = 256,       # DeepSets φ/g hidden or FFN hidden for attention
        equivariant_heads: int = 4,          # for attention variant
        equivariant_dropout: float = 0.1,
        # ----------------------------
        **kwargs
    ):
        """
        Args:
            encoder_name: HuggingFace model name
            pooling_type: 'mean', 'attention', 'deepsets', 'transformer'
            classifier_type: 'mlp', 'linear', 'cosine', 'residual'
            num_classes: Number of output classes
            max_length: Max sequence length for encoder
            hidden_dim: Hidden dimension for classifier
            dropout: Dropout probability
            freeze_encoder: If True, freeze encoder weights
            use_equivariant: Enable permutation-equivariant mapping before pooling
            equivariant_type: 'none' | 'deepsets' | 'attention'
            equivariant_layers: number of stacked equivariant layers
            equivariant_hidden: hidden size inside equivariant block(s)
            equivariant_heads: attention heads (attention variant)
            equivariant_dropout: dropout inside equivariant block(s)
        """
        super().__init__()

        # Components
        self.encoder = TransformerEncoder(
            model_name=encoder_name,
            max_length=max_length,
            freeze=freeze_encoder
        )

        embedding_dim = self.encoder.embedding_dim

        # NEW: optional permutation-equivariant stage (keeps per-element shape)
        self.equivariant = None
        if use_equivariant and equivariant_type != "none":
            self.equivariant = get_equivariant_module(
                eq_type=equivariant_type,
                emb_dim=embedding_dim,
                hidden_dim=equivariant_hidden,
                num_heads=equivariant_heads,
                dropout=equivariant_dropout,
                num_layers=equivariant_layers,
            )

        self.pooling = get_pooling_module(
            pooling_type,
            embedding_dim,
            dropout=dropout,
            **kwargs
        )

        self.classifier = get_classifier(
            classifier_type,
            input_dim=embedding_dim,
            num_classes=num_classes,
            hidden_dim=hidden_dim,
            dropout=dropout
        )

        # Store config
        self.config = {
            'encoder_name': encoder_name,
            'pooling_type': pooling_type,
            'classifier_type': classifier_type,
            'num_classes': num_classes,
            'embedding_dim': embedding_dim,
            'hidden_dim': hidden_dim,
            'freeze_encoder': freeze_encoder,
            # NEW: equivariant
            'use_equivariant': use_equivariant,
            'equivariant_type': equivariant_type,
            'equivariant_layers': equivariant_layers,
            'equivariant_hidden': equivariant_hidden,
            'equivariant_heads': equivariant_heads,
            'equivariant_dropout': equivariant_dropout,
        }

        logger.info("="*60)
        logger.info("Initialized PredictiveSetModel")
        logger.info(f"  Encoder: {encoder_name}")
        if self.equivariant is not None:
            logger.info(f"  Equivariant: {equivariant_type} (layers={equivariant_layers}, "
                        f"hidden={equivariant_hidden}, heads={equivariant_heads}, "
                        f"dropout={equivariant_dropout})")
        else:
            logger.info("  Equivariant: none")
        logger.info(f"  Pooling: {pooling_type}")
        logger.info(f"  Classifier: {classifier_type}")
        logger.info(f"  Embedding dim: {embedding_dim}")
        logger.info(f"  Num classes: {num_classes}")
        logger.info("="*60)

    def forward(
        self,
        tweet_sets: List[List[str]],
        return_embeddings: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through the model.

        Args:
            tweet_sets: List of tweet lists (batch_size, set_size varying)
            return_embeddings: If True, return intermediate embeddings

        Returns:
            Dictionary containing:
                - logits: (batch_size, num_classes)
                - set_embeddings: (batch_size, embedding_dim) [if return_embeddings=True]
                - tweet_embeddings: List of (set_size, embedding_dim) [if return_embeddings=True]
        """
        batch_size = len(tweet_sets)
        all_tweet_embeddings = []
        set_embeddings = []

        # Process each set independently (keeps compatibility with existing dataset/loader)
        for tweet_set in tweet_sets:
            # Filter valid tweets
            valid_tweets = [t for t in tweet_set if isinstance(t, str) and len(t.strip()) > 0]

            if len(valid_tweets) == 0:
                # Handle empty set (shouldn't happen in practice)
                tweet_emb = torch.zeros(1, self.encoder.embedding_dim, device=self.get_device())
                all_tweet_embeddings.append(tweet_emb)
                refined_set_tensor = tweet_emb.unsqueeze(0)  # (1, 1, D)
            else:
                # Encode tweets → (K, D)
                tweet_emb = self.encoder(valid_tweets)
                all_tweet_embeddings.append(tweet_emb)

                # Prepare for equivariant/pooling: (1, K, D)
                per_set = tweet_emb.unsqueeze(0)

                # Optional permutation-equivariant refinement (keeps shape (1, K, D))
                if self.equivariant is not None:
                    per_set = self.equivariant(per_set)

                refined_set_tensor = per_set  # (1, K, D)

            # Pool to get set embedding (expects (batch, set, dim))
            set_emb = self.pooling(refined_set_tensor).squeeze(0)  # (D,)
            set_embeddings.append(set_emb)

        # Stack set embeddings
        set_embeddings = torch.stack(set_embeddings)  # (batch_size, embedding_dim)

        # Classify
        logits = self.classifier(set_embeddings)  # (batch_size, num_classes)

        # Prepare output
        output = {'logits': logits}

        if return_embeddings:
            output['set_embeddings'] = set_embeddings
            output['tweet_embeddings'] = all_tweet_embeddings

        return output

    def predict(self, tweet_sets: List[List[str]]) -> torch.Tensor:
        """
        Get predicted class labels.

        Args:
            tweet_sets: List of tweet lists

        Returns:
            predictions: (batch_size,)
        """
        self.eval()
        with torch.no_grad():
            output = self.forward(tweet_sets)
            return torch.argmax(output['logits'], dim=-1)

    def predict_proba(self, tweet_sets: List[List[str]]) -> torch.Tensor:
        """
        Get class probabilities.

        Args:
            tweet_sets: List of tweet lists

        Returns:
            probabilities: (batch_size, num_classes)
        """
        self.eval()
        with torch.no_grad():
            output = self.forward(tweet_sets)
            return torch.softmax(output['logits'], dim=-1)

    def get_set_embeddings(self, tweet_sets: List[List[str]]) -> torch.Tensor:
        """
        Extract set embeddings (useful for visualization, similarity search).

        Args:
            tweet_sets: List of tweet lists

        Returns:
            set_embeddings: (batch_size, embedding_dim)
        """
        self.eval()
        with torch.no_grad():
            output = self.forward(tweet_sets, return_embeddings=True)
            return output['set_embeddings']

    def freeze_encoder(self):
        """Freeze encoder parameters"""
        self.encoder.freeze_encoder()
        logger.info("Encoder frozen")

    def unfreeze_encoder(self):
        """Unfreeze encoder parameters"""
        self.encoder.unfreeze_encoder()
        logger.info("Encoder unfrozen")

    def get_device(self) -> torch.device:
        """Get device of model"""
        return next(self.parameters()).device

    def count_parameters(self) -> Dict[str, int]:
        """
        Count parameters in each component.

        Returns:
            Dictionary with parameter counts
        """
        encoder_params = sum(p.numel() for p in self.encoder.parameters())
        encoder_trainable = sum(p.numel() for p in self.encoder.parameters() if p.requires_grad)

        pooling_params = sum(p.numel() for p in self.pooling.parameters())
        classifier_params = sum(p.numel() for p in self.classifier.parameters())

        equiv_params = 0
        if self.equivariant is not None:
            equiv_params = sum(p.numel() for p in self.equivariant.parameters())

        total_params = encoder_params + pooling_params + classifier_params + equiv_params
        total_trainable = (
            encoder_trainable
            + pooling_params
            + classifier_params
            + (equiv_params if self.equivariant is not None else 0)
        )

        return {
            'encoder_total': encoder_params,
            'encoder_trainable': encoder_trainable,
            'encoder_frozen': encoder_params - encoder_trainable,
            'equivariant': equiv_params,
            'pooling': pooling_params,
            'classifier': classifier_params,
            'total': total_params,
            'total_trainable': total_trainable,
            'trainable_pct': 100 * total_trainable / total_params if total_params > 0 else 0
        }

    def get_config(self) -> Dict:
        """Get model configuration"""
        return self.config.copy()

    def summary(self):
        """Print model summary"""
        logger.info("="*80)
        logger.info("MODEL SUMMARY")
        logger.info("="*80)

        # Configuration
        logger.info("\nConfiguration:")
        for key, value in self.config.items():
            logger.info(f"  {key}: {value}")

        # Parameters
        logger.info("\nParameter Counts:")
        param_info = self.count_parameters()
        for key, value in param_info.items():
            if isinstance(value, float):
                logger.info(f"  {key}: {value:.2f}%")
            else:
                logger.info(f"  {key}: {value:,}")

        logger.info("="*80)


def create_model_from_config(config) -> PredictiveSetModel:
    """
    Create model from config object.

    Args:
        config: Config object with model, data, etc.

    Returns:
        PredictiveSetModel instance
    """
    # Defaults for backward compatibility if fields are missing
    m = getattr(config, "model", config)

    model = PredictiveSetModel(
        encoder_name=m.encoder_name,
        pooling_type=m.pooling_type,
        classifier_type="mlp",  # Default to MLP
        num_classes=config.data.num_classes,
        max_length=m.max_length,
        hidden_dim=m.classifier_hidden_dim,
        dropout=m.classifier_dropout,
        freeze_encoder=m.freeze_encoder,
        # NEW: equivariant settings (with sane defaults if absent)
        use_equivariant=getattr(m, "use_equivariant", False),
        equivariant_type=getattr(m, "equivariant_type", "none"),
        equivariant_layers=getattr(m, "equivariant_layers", 1),
        equivariant_hidden=getattr(m, "equivariant_hidden", 256),
        equivariant_heads=getattr(m, "equivariant_heads", 4),
        equivariant_dropout=getattr(m, "equivariant_dropout", 0.1),
    )

    return model


# Testing
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(levelname)s | %(message)s')

    print("\n" + "="*80)
    print("Testing PredictiveSetModel (with optional equivariant)")
    print("="*80)

    # Create model
    model = PredictiveSetModel(
        encoder_name="distilbert-base-uncased",
        pooling_type="mean",
        classifier_type="mlp",
        num_classes=3,
        hidden_dim=256,
        dropout=0.3,
        # Toggle these to test:
        use_equivariant=True,
        equivariant_type="deepsets",
        equivariant_layers=1,
        equivariant_hidden=256,
        equivariant_heads=4,
        equivariant_dropout=0.1,
    )

    # Print summary
    model.summary()

    # Test data
    tweet_sets = [
        ["This is hate speech", "Another hateful tweet", "Very offensive"],
        ["Normal tweet here", "Just casual content"],
        ["Spam tweet", "More spam", "Even more spam", "So much spam"]
    ]

    print(f"\nTest data: {len(tweet_sets)} sets")

    # Test forward pass
    print("\nTesting forward pass...")
    output = model(tweet_sets, return_embeddings=True)

    print(f"  Logits shape: {output['logits'].shape}")
    print(f"  Set embeddings shape: {output['set_embeddings'].shape}")
    print(f"  Num tweet embeddings: {len(output['tweet_embeddings'])}")

    # Test predictions
    print("\nTesting predictions...")
    preds = model.predict(tweet_sets)
    probs = model.predict_proba(tweet_sets)

    print(f"  Predictions: {preds}")
    print(f"  Probabilities shape: {probs.shape}")
    print(f"  Sample probs: {probs[0]}")
    print(f"  Probs sum to 1: {probs[0].sum():.6f}")

    # Test embedding extraction
    print("\nTesting embedding extraction...")
    embeddings = model.get_set_embeddings(tweet_sets)
    print(f"  Embeddings shape: {embeddings.shape}")

    print("\nAll model tests passed!")
