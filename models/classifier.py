import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
import logging

logger = logging.getLogger(__name__)


class MLPClassifier(nn.Module):
    """
    Multi-layer perceptron classifier.
    
    φ → Linear → ReLU → Dropout → Linear → Logits
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_classes: int,
        dropout: float = 0.3,
        num_layers: int = 2
    ):
        """
        Args:
            input_dim: Dimension of input embeddings
            hidden_dim: Hidden layer dimension
            num_classes: Number of output classes
            dropout: Dropout probability
            num_layers: Number of hidden layers (1 or 2)
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        
        if num_layers == 1:
            # Simple: input → hidden → output
            self.classifier = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, num_classes)
            )
        elif num_layers == 2:
            # Deeper: input → hidden → hidden → output
            self.classifier = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, num_classes)
            )
        else:
            raise ValueError(f"num_layers must be 1 or 2, got {num_layers}")
        
        logger.info(f"Initialized MLPClassifier (hidden_dim={hidden_dim}, layers={num_layers})")
    
    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        """
        Args:
            embeddings: (batch_size, input_dim)
            
        Returns:
            logits: (batch_size, num_classes)
        """
        return self.classifier(embeddings)
    
    def predict_proba(self, embeddings: torch.Tensor) -> torch.Tensor:
        """
        Get class probabilities.
        
        Args:
            embeddings: (batch_size, input_dim)
            
        Returns:
            probs: (batch_size, num_classes)
        """
        logits = self.forward(embeddings)
        return F.softmax(logits, dim=-1)
    
    def predict(self, embeddings: torch.Tensor) -> torch.Tensor:
        """
        Get predicted class labels.
        
        Args:
            embeddings: (batch_size, input_dim)
            
        Returns:
            predictions: (batch_size,)
        """
        logits = self.forward(embeddings)
        return torch.argmax(logits, dim=-1)


class LinearClassifier(nn.Module):
    """
    Simple linear classifier (no hidden layers).
    Useful as baseline or when embeddings are already well-separated.
    """
    
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        dropout: float = 0.1
    ):
        """
        Args:
            input_dim: Dimension of input embeddings
            num_classes: Number of output classes
            dropout: Dropout probability
        """
        super().__init__()
        
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(input_dim, num_classes)
        )
        
        logger.info(f"Initialized LinearClassifier")
    
    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        return self.classifier(embeddings)
    
    def predict_proba(self, embeddings: torch.Tensor) -> torch.Tensor:
        logits = self.forward(embeddings)
        return F.softmax(logits, dim=-1)
    
    def predict(self, embeddings: torch.Tensor) -> torch.Tensor:
        logits = self.forward(embeddings)
        return torch.argmax(logits, dim=-1)


class CosineClassifier(nn.Module):
    """
    Cosine similarity-based classifier.
    Learns a prototype embedding for each class.
    
    Useful when you want to enforce normalized embeddings.
    """
    
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        scale: float = 10.0
    ):
        """
        Args:
            input_dim: Dimension of input embeddings
            num_classes: Number of output classes
            scale: Temperature scaling for cosine similarity
        """
        super().__init__()
        
        # Learnable class prototypes
        self.prototypes = nn.Parameter(torch.randn(num_classes, input_dim))
        nn.init.xavier_normal_(self.prototypes)
        
        self.scale = scale
        
        logger.info(f"Initialized CosineClassifier (scale={scale})")
    
    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        """
        Args:
            embeddings: (batch_size, input_dim)
            
        Returns:
            logits: (batch_size, num_classes)
        """
        # Normalize embeddings and prototypes
        embeddings_norm = F.normalize(embeddings, p=2, dim=-1)
        prototypes_norm = F.normalize(self.prototypes, p=2, dim=-1)
        
        # Cosine similarity
        logits = self.scale * torch.mm(embeddings_norm, prototypes_norm.t())
        
        return logits
    
    def predict_proba(self, embeddings: torch.Tensor) -> torch.Tensor:
        logits = self.forward(embeddings)
        return F.softmax(logits, dim=-1)
    
    def predict(self, embeddings: torch.Tensor) -> torch.Tensor:
        logits = self.forward(embeddings)
        return torch.argmax(logits, dim=-1)
    
    def get_prototypes(self) -> torch.Tensor:
        """Get normalized class prototypes (for visualization)"""
        return F.normalize(self.prototypes, p=2, dim=-1)


class ResidualClassifier(nn.Module):
    """
    Classifier with residual connections.
    Helps with deeper networks and gradient flow.
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_classes: int,
        dropout: float = 0.3,
        num_blocks: int = 2
    ):
        """
        Args:
            input_dim: Dimension of input embeddings
            hidden_dim: Hidden layer dimension
            num_classes: Number of output classes
            dropout: Dropout probability
            num_blocks: Number of residual blocks
        """
        super().__init__()
        
        # Project to hidden dimension
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        
        # Residual blocks
        self.blocks = nn.ModuleList([
            ResidualBlock(hidden_dim, dropout) for _ in range(num_blocks)
        ])
        
        # Output head
        self.output = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )
        
        logger.info(f"Initialized ResidualClassifier (blocks={num_blocks})")
    
    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        """
        Args:
            embeddings: (batch_size, input_dim)
            
        Returns:
            logits: (batch_size, num_classes)
        """
        x = self.input_proj(embeddings)
        
        for block in self.blocks:
            x = block(x)
        
        logits = self.output(x)
        return logits
    
    def predict_proba(self, embeddings: torch.Tensor) -> torch.Tensor:
        logits = self.forward(embeddings)
        return F.softmax(logits, dim=-1)
    
    def predict(self, embeddings: torch.Tensor) -> torch.Tensor:
        logits = self.forward(embeddings)
        return torch.argmax(logits, dim=-1)


class ResidualBlock(nn.Module):
    """Single residual block: x + F(x)"""
    
    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim)
        )
        
        self.norm = nn.LayerNorm(dim)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x + self.block(x))


def get_classifier(
    classifier_type: str,
    input_dim: int,
    num_classes: int,
    hidden_dim: int = 256,
    **kwargs
) -> nn.Module:
    """
    Factory function to get classifier by name.
    
    Args:
        classifier_type: 'mlp', 'linear', 'cosine', 'residual'
        input_dim: Input embedding dimension
        num_classes: Number of classes
        hidden_dim: Hidden dimension (for MLP/Residual)
        **kwargs: Additional arguments
        
    Returns:
        Classifier module
    """
    classifier_type = classifier_type.lower()
    
    if classifier_type == "mlp":
        return MLPClassifier(input_dim, hidden_dim, num_classes, **kwargs)
    
    elif classifier_type == "linear":
        return LinearClassifier(input_dim, num_classes, **kwargs)
    
    elif classifier_type == "cosine":
        return CosineClassifier(input_dim, num_classes, **kwargs)
    
    elif classifier_type == "residual":
        return ResidualClassifier(input_dim, hidden_dim, num_classes, **kwargs)
    
    else:
        raise ValueError(f"Unknown classifier type: {classifier_type}")


# Testing
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(levelname)s | %(message)s')
    
    print("="*80)
    print("Testing Classifier Modules")
    print("="*80)
    
    # Test parameters
    batch_size = 8
    input_dim = 768
    num_classes = 3
    hidden_dim = 256
    
    # Create dummy embeddings
    embeddings = torch.randn(batch_size, input_dim)
    
    print(f"\nInput shape: {embeddings.shape}")
    
    # Test each classifier type
    classifier_types = ["mlp", "linear", "cosine", "residual"]
    
    for ctype in classifier_types:
        print(f"\n{'-'*40}")
        print(f"Testing {ctype.upper()} classifier")
        print(f"{'-'*40}")
        
        classifier = get_classifier(
            ctype,
            input_dim=input_dim,
            num_classes=num_classes,
            hidden_dim=hidden_dim
        )
        
        # Count parameters
        num_params = sum(p.numel() for p in classifier.parameters())
        print(f"Parameters: {num_params:,}")
        
        # Forward pass
        logits = classifier(embeddings)
        print(f"Logits shape: {logits.shape}")
        
        # Predictions
        probs = classifier.predict_proba(embeddings)
        preds = classifier.predict(embeddings)
        
        print(f"Probs shape: {probs.shape}")
        print(f"Probs sum (should be 1.0): {probs[0].sum():.6f}")
        print(f"Predictions shape: {preds.shape}")
        print(f"Sample predictions: {preds[:3]}")
    
    # Test gradient flow
    print(f"\n{'='*80}")
    print("Testing Gradient Flow")
    print(f"{'='*80}")
    
    classifier = MLPClassifier(input_dim, hidden_dim, num_classes)
    classifier.train()
    
    embeddings_grad = embeddings.clone().requires_grad_(True)
    logits = classifier(embeddings_grad)
    
    # Fake loss
    target = torch.randint(0, num_classes, (batch_size,))
    loss = F.cross_entropy(logits, target)
    loss.backward()
    
    print(f"\nLoss: {loss.item():.4f}")
    print(f"Gradients exist: {embeddings_grad.grad is not None}")
    print(f"Gradient shape: {embeddings_grad.grad.shape}")
    print(f"Gradient mean: {embeddings_grad.grad.abs().mean():.6f}")
    
    # Test different layer configurations
    print(f"\n{'='*80}")
    print("Testing MLP Layer Configurations")
    print(f"{'='*80}")
    
    for num_layers in [1, 2]:
        classifier = MLPClassifier(
            input_dim, hidden_dim, num_classes,
            num_layers=num_layers
        )
        num_params = sum(p.numel() for p in classifier.parameters())
        print(f"\n{num_layers} layer(s): {num_params:,} parameters")
        
        logits = classifier(embeddings)
        print(f"Output shape: {logits.shape}")
    
    # Test cosine classifier prototypes
    print(f"\n{'='*80}")
    print("Testing Cosine Classifier Prototypes")
    print(f"{'='*80}")
    
    cosine_clf = CosineClassifier(input_dim, num_classes)
    prototypes = cosine_clf.get_prototypes()
    
    print(f"\nPrototype shape: {prototypes.shape}")
    print(f"Prototype norms: {torch.norm(prototypes, dim=-1)}")
    print("(Should all be 1.0 since normalized)")
    
    # Test pairwise distances between prototypes
    distances = torch.cdist(prototypes, prototypes)
    print(f"\nPairwise distances between prototypes:")
    print(distances)
    
    print("\nAll classifier tests passed!")