import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
import logging

logger = logging.getLogger(__name__)


class MeanPooling(nn.Module):
    """
    Simple mean pooling over set elements.
    φ = (1/K) Σ e_i
    """
    
    def __init__(self):
        super().__init__()
        logger.info("Initialized MeanPooling")
    
    def forward(self, embeddings: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            embeddings: (batch_size, set_size, embedding_dim)
            mask: Optional (batch_size, set_size) - 1 for valid, 0 for padding
            
        Returns:
            pooled: (batch_size, embedding_dim)
        """
        if mask is not None:
            # Masked mean pooling
            mask_expanded = mask.unsqueeze(-1).float()  # (batch_size, set_size, 1)
            sum_embeddings = (embeddings * mask_expanded).sum(dim=1)
            sum_mask = mask_expanded.sum(dim=1).clamp(min=1e-9)
            return sum_embeddings / sum_mask
        else:
            # Simple mean
            return embeddings.mean(dim=1)


class MaxPooling(nn.Module):
    """
    Max pooling over set elements.
    φ = max(e_1, ..., e_K)
    """
    
    def __init__(self):
        super().__init__()
        logger.info("Initialized MaxPooling")
    
    def forward(self, embeddings: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            embeddings: (batch_size, set_size, embedding_dim)
            mask: Optional (batch_size, set_size)
            
        Returns:
            pooled: (batch_size, embedding_dim)
        """
        if mask is not None:
            # Set masked positions to very negative value
            mask_expanded = mask.unsqueeze(-1).float()
            embeddings = embeddings.clone()
            embeddings[mask_expanded.expand_as(embeddings) == 0] = -1e9
        
        return embeddings.max(dim=1)[0]


class AttentionPooling(nn.Module):
    """
    Attention-based pooling. Learns which tweets are most important.
    
    α_i = softmax(MLP(e_i))
    φ = Σ α_i * e_i
    """
    
    def __init__(
        self,
        embedding_dim: int,
        hidden_dim: Optional[int] = None,
        num_heads: int = 1,
        dropout: float = 0.1
    ):
        """
        Args:
            embedding_dim: Dimension of input embeddings
            hidden_dim: Hidden dimension for attention MLP (default: embedding_dim // 2)
            num_heads: Number of attention heads
            dropout: Dropout probability
        """
        super().__init__()
        
        if hidden_dim is None:
            hidden_dim = embedding_dim // 2
        
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        
        # Attention network
        self.attention = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_heads)
        )
        
        logger.info(f"Initialized AttentionPooling (hidden_dim={hidden_dim}, heads={num_heads})")
    
    def forward(self, embeddings: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            embeddings: (batch_size, set_size, embedding_dim)
            mask: Optional (batch_size, set_size)
            
        Returns:
            pooled: (batch_size, embedding_dim)
        """
        batch_size, set_size, embedding_dim = embeddings.shape
        
        # Compute attention scores
        attention_scores = self.attention(embeddings)  # (batch_size, set_size, num_heads)
        
        # Apply mask if provided
        if mask is not None:
            mask_expanded = mask.unsqueeze(-1)  # (batch_size, set_size, 1)
            attention_scores = attention_scores.masked_fill(mask_expanded == 0, -1e9)
        
        # Softmax over set dimension
        attention_weights = F.softmax(attention_scores, dim=1)  # (batch_size, set_size, num_heads)
        
        # Weighted sum
        if self.num_heads == 1:
            # Single head: simple weighted sum
            weighted = embeddings * attention_weights  # (batch_size, set_size, embedding_dim)
            pooled = weighted.sum(dim=1)  # (batch_size, embedding_dim)
        else:
            # Multi-head: average over heads
            pooled = torch.zeros(batch_size, embedding_dim, device=embeddings.device)
            for h in range(self.num_heads):
                weights_h = attention_weights[:, :, h:h+1]  # (batch_size, set_size, 1)
                weighted_h = embeddings * weights_h
                pooled += weighted_h.sum(dim=1)
            pooled = pooled / self.num_heads
        
        return pooled
    
    def get_attention_weights(self, embeddings: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Get attention weights (for visualization).
        
        Returns:
            attention_weights: (batch_size, set_size, num_heads)
        """
        attention_scores = self.attention(embeddings)
        
        if mask is not None:
            mask_expanded = mask.unsqueeze(-1)
            attention_scores = attention_scores.masked_fill(mask_expanded == 0, -1e9)
        
        return F.softmax(attention_scores, dim=1)


class DeepSetsPooling(nn.Module):
    """
    DeepSets architecture for set pooling.
    
    φ = ρ(Σ ψ(e_i))
    
    Where ψ and ρ are learned transformations.
    Reference: Zaheer et al. "Deep Sets" (NeurIPS 2017)
    """
    
    def __init__(
        self,
        embedding_dim: int,
        phi_hidden_dim: int = 256,
        rho_hidden_dim: int = 256,
        dropout: float = 0.1
    ):
        """
        Args:
            embedding_dim: Dimension of input embeddings
            phi_hidden_dim: Hidden dimension for ψ network
            rho_hidden_dim: Hidden dimension for ρ network
            dropout: Dropout probability
        """
        super().__init__()
        
        # ψ: transforms each element
        self.phi = nn.Sequential(
            nn.Linear(embedding_dim, phi_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(phi_hidden_dim, phi_hidden_dim),
            nn.ReLU()
        )
        
        # ρ: transforms the aggregated representation
        self.rho = nn.Sequential(
            nn.Linear(phi_hidden_dim, rho_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(rho_hidden_dim, embedding_dim)
        )
        
        logger.info(f"Initialized DeepSetsPooling (phi_dim={phi_hidden_dim}, rho_dim={rho_hidden_dim})")
    
    def forward(self, embeddings: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            embeddings: (batch_size, set_size, embedding_dim)
            mask: Optional (batch_size, set_size)
            
        Returns:
            pooled: (batch_size, embedding_dim)
        """
        # Apply ψ to each element
        transformed = self.phi(embeddings)  # (batch_size, set_size, phi_hidden_dim)
        
        # Sum aggregation (permutation invariant)
        if mask is not None:
            mask_expanded = mask.unsqueeze(-1).float()
            transformed = transformed * mask_expanded
        
        aggregated = transformed.sum(dim=1)  # (batch_size, phi_hidden_dim)
        
        # Apply ρ
        pooled = self.rho(aggregated)  # (batch_size, embedding_dim)
        
        return pooled


class SetTransformer(nn.Module):
    """
    Set Transformer for more powerful set pooling.
    Uses self-attention within the set.
    
    Simplified version - full Set Transformer has multiple layers.
    Reference: Lee et al. "Set Transformer" (ICML 2019)
    """
    
    def __init__(
        self,
        embedding_dim: int,
        num_heads: int = 4,
        dropout: float = 0.1
    ):
        """
        Args:
            embedding_dim: Dimension of embeddings
            num_heads: Number of attention heads
            dropout: Dropout probability
        """
        super().__init__()
        
        assert embedding_dim % num_heads == 0, "embedding_dim must be divisible by num_heads"
        
        self.multihead_attn = nn.MultiheadAttention(
            embedding_dim,
            num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        self.norm1 = nn.LayerNorm(embedding_dim)
        self.norm2 = nn.LayerNorm(embedding_dim)
        
        self.ffn = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim * 2, embedding_dim)
        )
        
        logger.info(f"Initialized SetTransformer (heads={num_heads})")
    
    def forward(self, embeddings: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            embeddings: (batch_size, set_size, embedding_dim)
            mask: Optional (batch_size, set_size) - 1 for valid, 0 for padding
            
        Returns:
            pooled: (batch_size, embedding_dim)
        """
        # Self-attention within set
        attn_output, _ = self.multihead_attn(
            embeddings, embeddings, embeddings,
            key_padding_mask=(mask == 0) if mask is not None else None
        )
        
        # Residual + norm
        embeddings = self.norm1(embeddings + attn_output)
        
        # FFN
        ffn_output = self.ffn(embeddings)
        embeddings = self.norm2(embeddings + ffn_output)
        
        # Mean pool over set
        if mask is not None:
            mask_expanded = mask.unsqueeze(-1).float()
            embeddings = embeddings * mask_expanded
            pooled = embeddings.sum(dim=1) / mask_expanded.sum(dim=1).clamp(min=1e-9)
        else:
            pooled = embeddings.mean(dim=1)
        
        return pooled


def get_pooling_module(
    pooling_type: str,
    embedding_dim: int,
    **kwargs
) -> nn.Module:
    """
    Factory function to get pooling module by name.
    
    Args:
        pooling_type: 'mean', 'max', 'attention', 'deepsets', 'transformer'
        embedding_dim: Dimension of embeddings
        **kwargs: Additional arguments for specific pooling types
        
    Returns:
        Pooling module
    """
    pooling_type = pooling_type.lower()
    
    if pooling_type == "mean":
        return MeanPooling()
    
    elif pooling_type == "max":
        return MaxPooling()
    
    elif pooling_type == "attention":
        return AttentionPooling(embedding_dim, **kwargs)
    
    elif pooling_type == "deepsets":
        return DeepSetsPooling(embedding_dim, **kwargs)
    
    elif pooling_type == "transformer":
        return SetTransformer(embedding_dim, **kwargs)
    
    else:
        raise ValueError(f"Unknown pooling type: {pooling_type}")


# Testing
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(levelname)s | %(message)s')
    
    print("="*80)
    print("Testing Pooling Modules")
    print("="*80)
    
    # Create dummy data
    batch_size = 4
    set_size = 5
    embedding_dim = 768
    
    embeddings = torch.randn(batch_size, set_size, embedding_dim)
    mask = torch.ones(batch_size, set_size)
    mask[0, 3:] = 0  # Mask last 2 elements of first sample
    mask[1, 4:] = 0  # Mask last element of second sample
    
    print(f"\nInput shape: {embeddings.shape}")
    print(f"Mask:\n{mask}")
    
    # Test each pooling type
    pooling_types = ["mean", "max", "attention", "deepsets", "transformer"]
    
    for ptype in pooling_types:
        print(f"\n{'-'*40}")
        print(f"Testing {ptype.upper()} pooling")
        print(f"{'-'*40}")
        
        pooler = get_pooling_module(ptype, embedding_dim)
        
        # Count parameters
        num_params = sum(p.numel() for p in pooler.parameters())
        print(f"Parameters: {num_params:,}")
        
        # Forward pass
        pooled = pooler(embeddings, mask)
        print(f"Output shape: {pooled.shape}")
        
        # Test without mask
        pooled_no_mask = pooler(embeddings)
        print(f"Output (no mask) shape: {pooled_no_mask.shape}")
    
    # Test attention weights visualization
    print(f"\n{'='*80}")
    print("Testing Attention Weights Visualization")
    print(f"{'='*80}")
    
    attn_pooler = AttentionPooling(embedding_dim, num_heads=2)
    weights = attn_pooler.get_attention_weights(embeddings, mask)
    print(f"\nAttention weights shape: {weights.shape}")
    print(f"Sample weights (first set):\n{weights[0]}")
    print(f"Sum of weights per head: {weights[0].sum(dim=0)}")
    
    # Test gradient flow
    print(f"\n{'='*80}")
    print("Testing Gradient Flow")
    print(f"{'='*80}")
    
    pooler = AttentionPooling(embedding_dim)
    pooler.train()
    
    embeddings_grad = embeddings.clone().requires_grad_(True)
    pooled = pooler(embeddings_grad, mask)
    loss = pooled.sum()
    loss.backward()
    
    print(f"Gradients exist: {embeddings_grad.grad is not None}")
    print(f"Gradient shape: {embeddings_grad.grad.shape}")
    print(f"Gradient mean: {embeddings_grad.grad.abs().mean():.6f}")
    
    print("\nAll pooling tests passed!")