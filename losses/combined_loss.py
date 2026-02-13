import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple
import logging

from losses.dpo_loss import TweetLevelDPO, SetLevelDPO

logger = logging.getLogger(__name__)


class ClassificationLoss(nn.Module):
    """
    Cross-entropy loss for set classification.
    Supports optional class weighting for imbalanced datasets.
    """
    
    def __init__(
        self,
        num_classes: int,
        class_weights: Optional[torch.Tensor] = None,
        label_smoothing: float = 0.0
    ):
        """
        Args:
            num_classes: Number of classes
            class_weights: Optional weights for each class (for imbalanced data)
            label_smoothing: Label smoothing factor (0.0 = no smoothing)
        """
        super().__init__()
        
        self.num_classes = num_classes
        self.label_smoothing = label_smoothing
        
        if class_weights is not None:
            self.register_buffer('class_weights', class_weights)
        else:
            self.class_weights = None
        
        logger.info(f"Initialized ClassificationLoss (classes={num_classes}, "
                   f"label_smoothing={label_smoothing})")
    
    def forward(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict]:
        """
        Args:
            logits: (batch_size, num_classes)
            labels: (batch_size,)
            
        Returns:
            loss: scalar
            metrics: dict with accuracy, per-class stats
        """
        # Cross-entropy loss
        loss = F.cross_entropy(
            logits,
            labels,
            weight=self.class_weights,
            label_smoothing=self.label_smoothing
        )
        
        # Compute metrics
        with torch.no_grad():
            predictions = torch.argmax(logits, dim=-1)
            accuracy = (predictions == labels).float().mean()
            
            # Per-class accuracy
            per_class_acc = {}
            for c in range(self.num_classes):
                mask = labels == c
                if mask.sum() > 0:
                    per_class_acc[f'acc_class_{c}'] = (predictions[mask] == labels[mask]).float().mean().item()
            
            metrics = {
                'accuracy': accuracy.item(),
                **per_class_acc
            }
        
        return loss, metrics


class CombinedLoss(nn.Module):
    """
    Combined multi-objective loss:
    L = λ_ce * L_CE + λ_tweet * L_tweet_DPO + λ_set * L_set_DPO
    """
    
    def __init__(
        self,
        num_classes: int,
        lambda_ce: float = 1.0,
        lambda_tweet_dpo: float = 0.1,
        lambda_set_dpo: float = 0.5,
        dpo_temperature: float = 0.1,
        dpo_margin: float = 0.0,
        class_weights: Optional[torch.Tensor] = None,
        label_smoothing: float = 0.0
    ):
        """
        Args:
            num_classes: Number of classes
            lambda_ce: Weight for classification loss
            lambda_tweet_dpo: Weight for tweet-level DPO
            lambda_set_dpo: Weight for set-level DPO
            dpo_temperature: Temperature for DPO losses
            dpo_margin: Margin for DPO losses
            class_weights: Optional class weights for CE loss
            label_smoothing: Label smoothing for CE loss
        """
        super().__init__()
        
        # Loss components
        self.ce_loss = ClassificationLoss(
            num_classes,
            class_weights,
            label_smoothing
        )
        
        self.tweet_dpo = TweetLevelDPO(
            temperature=dpo_temperature,
            margin=dpo_margin
        )
        
        self.set_dpo = SetLevelDPO(
            temperature=dpo_temperature,
            margin=dpo_margin
        )
        
        # Loss weights
        self.lambda_ce = lambda_ce
        self.lambda_tweet_dpo = lambda_tweet_dpo
        self.lambda_set_dpo = lambda_set_dpo
        
        # Track if DPO losses are enabled
        self.use_tweet_dpo = lambda_tweet_dpo > 0
        self.use_set_dpo = lambda_set_dpo > 0
        
        logger.info("="*60)
        logger.info("Initialized CombinedLoss")
        logger.info(f"  λ_CE:        {lambda_ce}")
        logger.info(f"  λ_tweet_DPO: {lambda_tweet_dpo}")
        logger.info(f"  λ_set_DPO:   {lambda_set_dpo}")
        logger.info(f"  DPO temp:    {dpo_temperature}")
        logger.info(f"  DPO margin:  {dpo_margin}")
        logger.info("="*60)
    
    def forward(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        set_embeddings: Optional[torch.Tensor] = None,
        set_pos_embeddings: Optional[torch.Tensor] = None,
        set_neg_embeddings: Optional[torch.Tensor] = None,
        tweet_embeddings: Optional[torch.Tensor] = None,
        tweet_pos_embeddings: Optional[torch.Tensor] = None,
        tweet_neg_embeddings: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict]:
        """
        Compute combined loss.
        
        Args:
            logits: Classification logits (batch_size, num_classes)
            labels: Ground truth labels (batch_size,)
            set_embeddings: Anchor set embeddings (batch_size, dim)
            set_pos_embeddings: Positive set embeddings (batch_size, dim)
            set_neg_embeddings: Negative set embeddings (batch_size, dim)
            tweet_embeddings: Anchor tweet embeddings (num_tweets, dim)
            tweet_pos_embeddings: Positive tweet embeddings (num_tweets, dim)
            tweet_neg_embeddings: Negative tweet embeddings (num_tweets, dim)
            
        Returns:
            total_loss: scalar
            metrics: dict with all loss components and metrics
        """
        # 1. Classification loss (always computed)
        ce_loss, ce_metrics = self.ce_loss(logits, labels)
        total_loss = self.lambda_ce * ce_loss
        
        metrics = {
            'loss_ce': ce_loss.item(),
            'loss_ce_weighted': (self.lambda_ce * ce_loss).item(),
            **ce_metrics
        }
        
        # 2. Set-level DPO (if enabled and embeddings provided)
        if self.use_set_dpo and set_embeddings is not None:
            if set_pos_embeddings is None or set_neg_embeddings is None:
                logger.warning("Set-level DPO enabled but embeddings not provided")
            else:
                set_dpo_loss, set_dpo_metrics = self.set_dpo(
                    set_embeddings,
                    set_pos_embeddings,
                    set_neg_embeddings
                )
                total_loss = total_loss + self.lambda_set_dpo * set_dpo_loss
                
                metrics['loss_set_dpo'] = set_dpo_loss.item()
                metrics['loss_set_dpo_weighted'] = (self.lambda_set_dpo * set_dpo_loss).item()
                metrics.update({f'set_{k}': v for k, v in set_dpo_metrics.items()})
        
        # 3. Tweet-level DPO (if enabled and embeddings provided)
        if self.use_tweet_dpo and tweet_embeddings is not None:
            if tweet_pos_embeddings is None or tweet_neg_embeddings is None:
                logger.warning("Tweet-level DPO enabled but embeddings not provided")
            else:
                tweet_dpo_loss, tweet_dpo_metrics = self.tweet_dpo(
                    tweet_embeddings,
                    tweet_pos_embeddings,
                    tweet_neg_embeddings
                )
                total_loss = total_loss + self.lambda_tweet_dpo * tweet_dpo_loss
                
                metrics['loss_tweet_dpo'] = tweet_dpo_loss.item()
                metrics['loss_tweet_dpo_weighted'] = (self.lambda_tweet_dpo * tweet_dpo_loss).item()
                metrics.update({f'tweet_{k}': v for k, v in tweet_dpo_metrics.items()})
        
        metrics['loss_total'] = total_loss.item()
        
        return total_loss, metrics
    
    def set_lambda_weights(
        self,
        lambda_ce: Optional[float] = None,
        lambda_tweet_dpo: Optional[float] = None,
        lambda_set_dpo: Optional[float] = None
    ):
        """Update loss weights (useful for curriculum learning)"""
        if lambda_ce is not None:
            self.lambda_ce = lambda_ce
        if lambda_tweet_dpo is not None:
            self.lambda_tweet_dpo = lambda_tweet_dpo
            self.use_tweet_dpo = lambda_tweet_dpo > 0
        if lambda_set_dpo is not None:
            self.lambda_set_dpo = lambda_set_dpo
            self.use_set_dpo = lambda_set_dpo > 0
        
        logger.info(f"Updated weights: CE={self.lambda_ce}, "
                   f"tweet_DPO={self.lambda_tweet_dpo}, "
                   f"set_DPO={self.lambda_set_dpo}")


def create_loss_from_config(config) -> CombinedLoss:
    """
    Create loss from config object.
    
    Args:
        config: Config object
        
    Returns:
        CombinedLoss instance
    """
    # Compute class weights if needed (for imbalanced data)
    class_weights = None
    if hasattr(config.data, 'class_distribution') and config.data.class_distribution is not None:
        # Inverse frequency weighting
        counts = torch.tensor(list(config.data.class_distribution.values()), dtype=torch.float)
        class_weights = 1.0 / counts
        class_weights = class_weights / class_weights.sum() * len(counts)
        logger.info(f"Computed class weights: {class_weights}")
    
    loss_fn = CombinedLoss(
        num_classes=config.data.num_classes,
        lambda_ce=config.loss.lambda_ce,
        lambda_tweet_dpo=config.loss.lambda_tweet_dpo,
        lambda_set_dpo=config.loss.lambda_set_dpo,
        dpo_temperature=config.loss.dpo_temperature,
        dpo_margin=config.loss.dpo_margin,
        class_weights=class_weights,
        label_smoothing=0.0  # Can add to config if needed
    )
    
    return loss_fn


# Testing
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(levelname)s | %(message)s')
    
    print("="*80)
    print("Testing Combined Loss")
    print("="*80)
    
    # Test parameters
    batch_size = 8
    num_classes = 3
    embedding_dim = 768
    
    # Create dummy data
    logits = torch.randn(batch_size, num_classes)
    labels = torch.randint(0, num_classes, (batch_size,))
    
    set_embeddings = torch.randn(batch_size, embedding_dim)
    set_pos = set_embeddings + 0.1 * torch.randn(batch_size, embedding_dim)
    set_neg = torch.randn(batch_size, embedding_dim)
    
    tweet_embeddings = torch.randn(batch_size * 3, embedding_dim)
    tweet_pos = tweet_embeddings + 0.1 * torch.randn(batch_size * 3, embedding_dim)
    tweet_neg = torch.randn(batch_size * 3, embedding_dim)
    
    # Test CE loss only
    print("\n" + "-"*40)
    print("Testing CE Loss Only")
    print("-"*40)
    
    loss_fn = CombinedLoss(
        num_classes=num_classes,
        lambda_ce=1.0,
        lambda_tweet_dpo=0.0,
        lambda_set_dpo=0.0
    )
    
    loss, metrics = loss_fn(logits, labels)
    
    print(f"Total loss: {loss.item():.4f}")
    print("Metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")
    
    # Test CE + Set DPO
    print("\n" + "-"*40)
    print("Testing CE + Set DPO")
    print("-"*40)
    
    loss_fn = CombinedLoss(
        num_classes=num_classes,
        lambda_ce=1.0,
        lambda_tweet_dpo=0.0,
        lambda_set_dpo=0.5
    )
    
    loss, metrics = loss_fn(
        logits, labels,
        set_embeddings=set_embeddings,
        set_pos_embeddings=set_pos,
        set_neg_embeddings=set_neg
    )
    
    print(f"Total loss: {loss.item():.4f}")
    print("Metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")
    
    # Test Full Loss (CE + Tweet DPO + Set DPO)
    print("\n" + "-"*40)
    print("Testing Full Loss (CE + Tweet + Set DPO)")
    print("-"*40)
    
    loss_fn = CombinedLoss(
        num_classes=num_classes,
        lambda_ce=1.0,
        lambda_tweet_dpo=0.1,
        lambda_set_dpo=0.5,
        dpo_temperature=0.1
    )
    
    loss, metrics = loss_fn(
        logits, labels,
        set_embeddings=set_embeddings,
        set_pos_embeddings=set_pos,
        set_neg_embeddings=set_neg,
        tweet_embeddings=tweet_embeddings,
        tweet_pos_embeddings=tweet_pos,
        tweet_neg_embeddings=tweet_neg
    )
    
    print(f"Total loss: {loss.item():.4f}")
    print("\nLoss components:")
    print(f"  CE:        {metrics['loss_ce']:.4f} (weighted: {metrics['loss_ce_weighted']:.4f})")
    print(f"  Set DPO:   {metrics['loss_set_dpo']:.4f} (weighted: {metrics['loss_set_dpo_weighted']:.4f})")
    print(f"  Tweet DPO: {metrics['loss_tweet_dpo']:.4f} (weighted: {metrics['loss_tweet_dpo_weighted']:.4f})")
    print(f"  Total:     {metrics['loss_total']:.4f}")
    
    print("\nOther metrics:")
    print(f"  Accuracy: {metrics['accuracy']:.2%}")
    print(f"  Set DPO accuracy: {metrics['set_accuracy']:.2%}")
    print(f"  Tweet DPO accuracy: {metrics['tweet_accuracy']:.2%}")
    
    # Test gradient flow
    print("\n" + "="*80)
    print("Testing Gradient Flow")
    print("="*80)
    
    logits_grad = logits.clone().requires_grad_(True)
    set_grad = set_embeddings.clone().requires_grad_(True)
    tweet_grad = tweet_embeddings.clone().requires_grad_(True)
    
    loss, _ = loss_fn(
        logits_grad, labels,
        set_embeddings=set_grad,
        set_pos_embeddings=set_pos,
        set_neg_embeddings=set_neg,
        tweet_embeddings=tweet_grad,
        tweet_pos_embeddings=tweet_pos,
        tweet_neg_embeddings=tweet_neg
    )
    
    loss.backward()
    
    print(f"\nLoss: {loss.item():.4f}")
    print(f"Logits gradient: {logits_grad.grad is not None}")
    print(f"Set embeddings gradient: {set_grad.grad is not None}")
    print(f"Tweet embeddings gradient: {tweet_grad.grad is not None}")
    print(f"Logits grad mean: {logits_grad.grad.abs().mean():.6f}")
    print(f"Set grad mean: {set_grad.grad.abs().mean():.6f}")
    print(f"Tweet grad mean: {tweet_grad.grad.abs().mean():.6f}")
    
    # Test weight updates
    print("\n" + "="*80)
    print("Testing Dynamic Weight Updates")
    print("="*80)
    
    loss_fn = CombinedLoss(num_classes=3, lambda_ce=1.0, lambda_set_dpo=0.5)
    print("\nInitial weights:")
    print(f"  CE: {loss_fn.lambda_ce}, Set DPO: {loss_fn.lambda_set_dpo}")
    
    loss_fn.set_lambda_weights(lambda_ce=0.8, lambda_set_dpo=1.0)
    print("\nAfter update:")
    print(f"  CE: {loss_fn.lambda_ce}, Set DPO: {loss_fn.lambda_set_dpo}")
    
    # Test with class weights
    print("\n" + "="*80)
    print("Testing Class Weights (Imbalanced Data)")
    print("="*80)
    
    # Simulate imbalanced labels
    imbalanced_labels = torch.tensor([0, 0, 1, 1, 1, 1, 2, 2])
    class_weights = torch.tensor([1.0, 0.5, 1.0])  # Reduce weight for majority class
    
    loss_fn_weighted = CombinedLoss(
        num_classes=3,
        class_weights=class_weights
    )
    
    loss_weighted, _ = loss_fn_weighted(logits, imbalanced_labels)
    
    loss_fn_unweighted = CombinedLoss(num_classes=3)
    loss_unweighted, _ = loss_fn_unweighted(logits, imbalanced_labels)
    
    print(f"Loss with class weights:    {loss_weighted.item():.4f}")
    print(f"Loss without class weights: {loss_unweighted.item():.4f}")
    
    print("\nAll combined loss tests passed!")