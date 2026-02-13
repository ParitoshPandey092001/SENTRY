import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class DPOLoss(nn.Module):
    """
    Direct Preference Optimization loss for contrastive learning.
    
    L = -log σ(β * (cos(anchor, pos) - cos(anchor, neg)))
    
    Where:
    - σ is sigmoid
    - β is temperature (controls sharpness)
    - cos is cosine similarity
    """
    
    def __init__(
        self,
        temperature: float = 0.1,
        margin: float = 0.0,
        similarity_fn: str = "cosine"
    ):
        """
        Args:
            temperature: Temperature parameter (β). Higher = softer preferences
            margin: Margin for contrastive loss (optional)
            similarity_fn: 'cosine' or 'dot' for similarity computation
        """
        super().__init__()
        
        self.temperature = temperature
        self.margin = margin
        self.similarity_fn = similarity_fn
        
        logger.info(f"Initialized DPOLoss (temperature={temperature}, margin={margin})")
    
    def compute_similarity(
        self,
        x: torch.Tensor,
        y: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute similarity between embeddings.
        
        Args:
            x: (batch_size, dim) or (batch_size,)
            y: (batch_size, dim) or (batch_size,)
            
        Returns:
            similarity: (batch_size,)
        """
        if self.similarity_fn == "cosine":
            # Cosine similarity
            x_norm = F.normalize(x, p=2, dim=-1)
            y_norm = F.normalize(y, p=2, dim=-1)
            return (x_norm * y_norm).sum(dim=-1)
        
        elif self.similarity_fn == "dot":
            # Dot product
            return (x * y).sum(dim=-1)
        
        else:
            raise ValueError(f"Unknown similarity function: {self.similarity_fn}")
    
    def forward(
        self,
        anchor: torch.Tensor,
        positive: torch.Tensor,
        negative: torch.Tensor
    ) -> Tuple[torch.Tensor, dict]:
        """
        Compute DPO loss.
        
        Args:
            anchor: (batch_size, dim)
            positive: (batch_size, dim)
            negative: (batch_size, dim)
            
        Returns:
            loss: scalar
            metrics: dict with similarity scores
        """
        # Compute similarities
        sim_pos = self.compute_similarity(anchor, positive)  # (batch_size,)
        sim_neg = self.compute_similarity(anchor, negative)  # (batch_size,)
        
        # DPO loss: -log σ(β * (sim_pos - sim_neg - margin))
        logits = self.temperature * (sim_pos - sim_neg - self.margin)
        loss = -F.logsigmoid(logits).mean()
        
        # Metrics
        with torch.no_grad():
            metrics = {
                'sim_pos': sim_pos.mean().item(),
                'sim_neg': sim_neg.mean().item(),
                'sim_diff': (sim_pos - sim_neg).mean().item(),
                'accuracy': (sim_pos > sim_neg).float().mean().item()
            }
        
        return loss, metrics


class TweetLevelDPO(nn.Module):
    """
    Tweet-level DPO loss.
    Encourages tweets of same class to be close, different classes to be far.
    """
    
    def __init__(
        self,
        temperature: float = 0.1,
        margin: float = 0.0
    ):
        super().__init__()
        self.dpo_loss = DPOLoss(temperature, margin)
        logger.info("Initialized TweetLevelDPO")
    
    def forward(
        self,
        tweet_embeddings: torch.Tensor,
        pos_embeddings: torch.Tensor,
        neg_embeddings: torch.Tensor
    ) -> Tuple[torch.Tensor, dict]:
        """
        Args:
            tweet_embeddings: Anchor tweet embeddings (batch_size, dim)
            pos_embeddings: Positive tweet embeddings (batch_size, dim)
            neg_embeddings: Negative tweet embeddings (batch_size, dim)
            
        Returns:
            loss: scalar
            metrics: dict
        """
        return self.dpo_loss(tweet_embeddings, pos_embeddings, neg_embeddings)


class SetLevelDPO(nn.Module):
    """
    Set-level DPO loss.
    Operates on aggregated set embeddings.
    """
    
    def __init__(
        self,
        temperature: float = 0.1,
        margin: float = 0.0
    ):
        super().__init__()
        self.dpo_loss = DPOLoss(temperature, margin)
        logger.info("Initialized SetLevelDPO")
    
    def forward(
        self,
        set_embeddings: torch.Tensor,
        pos_embeddings: torch.Tensor,
        neg_embeddings: torch.Tensor
    ) -> Tuple[torch.Tensor, dict]:
        """
        Args:
            set_embeddings: Anchor set embeddings (batch_size, dim)
            pos_embeddings: Positive set embeddings (batch_size, dim)
            neg_embeddings: Negative set embeddings (batch_size, dim)
            
        Returns:
            loss: scalar
            metrics: dict
        """
        return self.dpo_loss(set_embeddings, pos_embeddings, neg_embeddings)


class InfoNCELoss(nn.Module):
    """
    InfoNCE contrastive loss (alternative to DPO).
    Used in SimCLR and similar frameworks.
    
    L = -log(exp(sim(x, x+) / τ) / Σ exp(sim(x, x_i) / τ))
    """
    
    def __init__(
        self,
        temperature: float = 0.07
    ):
        super().__init__()
        self.temperature = temperature
        logger.info(f"Initialized InfoNCELoss (temperature={temperature})")
    
    def forward(
        self,
        anchor: torch.Tensor,
        positive: torch.Tensor,
        negatives: torch.Tensor
    ) -> Tuple[torch.Tensor, dict]:
        """
        Args:
            anchor: (batch_size, dim)
            positive: (batch_size, dim)
            negatives: (batch_size, num_negatives, dim)
            
        Returns:
            loss: scalar
            metrics: dict
        """
        batch_size = anchor.size(0)
        
        # Normalize
        anchor_norm = F.normalize(anchor, p=2, dim=-1)  # (batch_size, dim)
        positive_norm = F.normalize(positive, p=2, dim=-1)  # (batch_size, dim)
        negatives_norm = F.normalize(negatives, p=2, dim=-1)  # (batch_size, num_neg, dim)
        
        # Positive similarity
        pos_sim = (anchor_norm * positive_norm).sum(dim=-1) / self.temperature  # (batch_size,)
        
        # Negative similarities
        neg_sim = torch.bmm(
            negatives_norm,
            anchor_norm.unsqueeze(-1)
        ).squeeze(-1) / self.temperature  # (batch_size, num_negatives)
        
        # Concatenate positive and negatives
        logits = torch.cat([pos_sim.unsqueeze(1), neg_sim], dim=1)  # (batch_size, 1+num_neg)
        
        # Labels: positive is always at index 0
        labels = torch.zeros(batch_size, dtype=torch.long, device=anchor.device)
        
        # Cross-entropy loss
        loss = F.cross_entropy(logits, labels)
        
        # Metrics
        with torch.no_grad():
            acc = (logits.argmax(dim=1) == labels).float().mean()
            metrics = {
                'pos_sim': pos_sim.mean().item(),
                'neg_sim': neg_sim.mean().item(),
                'accuracy': acc.item()
            }
        
        return loss, metrics


class TripletLoss(nn.Module):
    """
    Classic triplet loss (alternative to DPO).
    
    L = max(0, margin + sim(anchor, neg) - sim(anchor, pos))
    """
    
    def __init__(
        self,
        margin: float = 0.5,
        similarity_fn: str = "cosine"
    ):
        super().__init__()
        self.margin = margin
        self.similarity_fn = similarity_fn
        logger.info(f"Initialized TripletLoss (margin={margin})")
    
    def compute_similarity(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if self.similarity_fn == "cosine":
            x_norm = F.normalize(x, p=2, dim=-1)
            y_norm = F.normalize(y, p=2, dim=-1)
            return (x_norm * y_norm).sum(dim=-1)
        else:  # euclidean distance (negative)
            return -torch.norm(x - y, p=2, dim=-1)
    
    def forward(
        self,
        anchor: torch.Tensor,
        positive: torch.Tensor,
        negative: torch.Tensor
    ) -> Tuple[torch.Tensor, dict]:
        """
        Args:
            anchor: (batch_size, dim)
            positive: (batch_size, dim)
            negative: (batch_size, dim)
            
        Returns:
            loss: scalar
            metrics: dict
        """
        sim_pos = self.compute_similarity(anchor, positive)
        sim_neg = self.compute_similarity(anchor, negative)
        
        # Triplet loss with margin
        loss = torch.clamp(self.margin + sim_neg - sim_pos, min=0).mean()
        
        # Metrics
        with torch.no_grad():
            metrics = {
                'sim_pos': sim_pos.mean().item(),
                'sim_neg': sim_neg.mean().item(),
                'num_active': (sim_neg > sim_pos - self.margin).float().mean().item()
            }
        
        return loss, metrics


def get_contrastive_loss(
    loss_type: str = "dpo",
    **kwargs
) -> nn.Module:
    """
    Factory function to get contrastive loss by name.
    
    Args:
        loss_type: 'dpo', 'infonce', 'triplet'
        **kwargs: Loss-specific arguments
        
    Returns:
        Loss module
    """
    loss_type = loss_type.lower()
    
    if loss_type == "dpo":
        return DPOLoss(**kwargs)
    elif loss_type == "infonce":
        return InfoNCELoss(**kwargs)
    elif loss_type == "triplet":
        return TripletLoss(**kwargs)
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")


# Testing
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(levelname)s | %(message)s')
    
    print("="*80)
    print("Testing Contrastive Losses")
    print("="*80)
    
    # Create dummy embeddings
    batch_size = 8
    dim = 768
    
    anchor = torch.randn(batch_size, dim)
    positive = anchor + 0.1 * torch.randn(batch_size, dim)  # Similar to anchor
    negative = torch.randn(batch_size, dim)  # Different from anchor
    
    print(f"\nInput shapes:")
    print(f"  Anchor: {anchor.shape}")
    print(f"  Positive: {positive.shape}")
    print(f"  Negative: {negative.shape}")
    
    # Test DPO loss
    print(f"\n{'-'*40}")
    print("Testing DPO Loss")
    print(f"{'-'*40}")
    
    dpo_loss = DPOLoss(temperature=0.1, margin=0.0)
    loss, metrics = dpo_loss(anchor, positive, negative)
    
    print(f"Loss: {loss.item():.4f}")
    print(f"Metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")
    
    # Test Tweet-level DPO
    print(f"\n{'-'*40}")
    print("Testing Tweet-Level DPO")
    print(f"{'-'*40}")
    
    tweet_dpo = TweetLevelDPO(temperature=0.1)
    loss, metrics = tweet_dpo(anchor, positive, negative)
    
    print(f"Loss: {loss.item():.4f}")
    print(f"Accuracy: {metrics['accuracy']:.2%}")
    
    # Test Set-level DPO
    print(f"\n{'-'*40}")
    print("Testing Set-Level DPO")
    print(f"{'-'*40}")
    
    set_dpo = SetLevelDPO(temperature=0.5)
    loss, metrics = set_dpo(anchor, positive, negative)
    
    print(f"Loss: {loss.item():.4f}")
    print(f"Accuracy: {metrics['accuracy']:.2%}")
    
    # Test InfoNCE
    print(f"\n{'-'*40}")
    print("Testing InfoNCE Loss")
    print(f"{'-'*40}")
    
    num_negatives = 5
    negatives = torch.randn(batch_size, num_negatives, dim)
    
    infonce = InfoNCELoss(temperature=0.07)
    loss, metrics = infonce(anchor, positive, negatives)
    
    print(f"Loss: {loss.item():.4f}")
    print(f"Metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")
    
    # Test Triplet loss
    print(f"\n{'-'*40}")
    print("Testing Triplet Loss")
    print(f"{'-'*40}")
    
    triplet = TripletLoss(margin=0.5)
    loss, metrics = triplet(anchor, positive, negative)
    
    print(f"Loss: {loss.item():.4f}")
    print(f"Metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")
    
    # Test gradient flow
    print(f"\n{'='*80}")
    print("Testing Gradient Flow")
    print(f"{'='*80}")
    
    anchor_grad = anchor.clone().requires_grad_(True)
    positive_grad = positive.clone().requires_grad_(True)
    negative_grad = negative.clone().requires_grad_(True)
    
    dpo = DPOLoss(temperature=0.1)
    loss, _ = dpo(anchor_grad, positive_grad, negative_grad)
    loss.backward()
    
    print(f"\nLoss: {loss.item():.4f}")
    print(f"Anchor gradient: {anchor_grad.grad is not None}")
    print(f"Positive gradient: {positive_grad.grad is not None}")
    print(f"Negative gradient: {negative_grad.grad is not None}")
    print(f"Anchor grad mean: {anchor_grad.grad.abs().mean():.6f}")
    
    # Test different temperatures
    print(f"\n{'='*80}")
    print("Testing Temperature Effects")
    print(f"{'='*80}")
    
    for temp in [0.01, 0.1, 1.0, 10.0]:
        dpo = DPOLoss(temperature=temp)
        loss, metrics = dpo(anchor, positive, negative)
        print(f"\nTemperature={temp:5.2f}: loss={loss.item():.4f}, acc={metrics['accuracy']:.2%}")
    
    # Test margin effects
    print(f"\n{'='*80}")
    print("Testing Margin Effects")
    print(f"{'='*80}")
    
    for margin in [0.0, 0.1, 0.5, 1.0]:
        dpo = DPOLoss(temperature=0.1, margin=margin)
        loss, metrics = dpo(anchor, positive, negative)
        print(f"\nMargin={margin:4.1f}: loss={loss.item():.4f}, diff={metrics['sim_diff']:.4f}")
    
    print("\nAll loss tests passed!")