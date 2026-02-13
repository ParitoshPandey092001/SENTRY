import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.cuda.amp import autocast, GradScaler
from transformers import get_linear_schedule_with_warmup
import os
from typing import Dict, Optional, Tuple
from tqdm import tqdm
import logging

logger = logging.getLogger(__name__)


class Trainer:
    """
    Main trainer for Predictive Set Embeddings with DPO.
    """
    
    def __init__(
        self,
        model: nn.Module,
        loss_fn: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[object] = None,
        device: torch.device = torch.device('cpu'),
        config: Optional[object] = None,
        exp_logger: Optional[object] = None,
        use_amp: bool = True
    ):
        """
        Args:
            model: PredictiveSetModel instance
            loss_fn: CombinedLoss instance
            train_loader: Training data loader
            val_loader: Validation data loader
            optimizer: Optimizer
            scheduler: Learning rate scheduler
            device: Device to train on
            config: Config object
            exp_logger: Experiment logger
            use_amp: Use automatic mixed precision
        """
        self.model = model.to(device)
        self.loss_fn = loss_fn.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.config = config
        self.exp_logger = exp_logger
        
        # Mixed precision training
        self.use_amp = use_amp and torch.cuda.is_available()
        self.scaler = GradScaler() if self.use_amp else None
        
        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.best_val_loss = float('inf')
        self.best_val_acc = 0.0
        
        logger.info("="*80)
        logger.info("Trainer initialized")
        logger.info(f"  Device: {device}")
        logger.info(f"  Mixed precision: {self.use_amp}")
        logger.info(f"  Train batches: {len(train_loader)}")
        logger.info(f"  Val batches: {len(val_loader)}")
        logger.info("="*80)
    
    def train_epoch(self) -> Dict[str, float]:
        """
        Train for one epoch.
        
        Returns:
            Dictionary of average metrics
        """
        self.model.train()
        
        total_metrics = {}
        num_batches = len(self.train_loader)
        
        progress_bar = tqdm(
            enumerate(self.train_loader),
            total=num_batches,
            desc=f"Epoch {self.current_epoch + 1}"
        )
        
        for batch_idx, batch_data in progress_bar:
            metrics = self.train_step(batch_data)
            
            # Accumulate metrics
            for key, value in metrics.items():
                if key not in total_metrics:
                    total_metrics[key] = 0.0
                total_metrics[key] += value
            
            # Update progress bar
            if batch_idx % 10 == 0:
                progress_bar.set_postfix({
                    'loss': metrics['loss_total'],
                    'acc': metrics.get('accuracy', 0.0)
                })
            
            # Log to experiment logger
            if self.exp_logger and self.global_step % self.config.logging.log_every_n_steps == 0:
                self.exp_logger.log_metrics(self.global_step, metrics, phase='train')
            
            self.global_step += 1
        
        # Compute averages
        avg_metrics = {k: v / num_batches for k, v in total_metrics.items()}
        
        return avg_metrics
    
    def train_step(self, batch_data: Tuple) -> Dict[str, float]:
        """
        Single training step.
        
        Args:
            batch_data: Batch from DataLoader
            
        Returns:
            Dictionary of metrics
        """
        # Unpack batch
        if isinstance(batch_data, dict):
            # Triplet collate (with pos/neg sampling)
            anchor_tweets = batch_data['anchor_tweets']
            labels = batch_data['anchor_labels'].to(self.device)
            pos_tweets = batch_data['pos_tweets']
            neg_tweets = batch_data['neg_tweets']
        else:
            # Basic collate
            anchor_tweets, labels, _ = batch_data
            labels = labels.to(self.device)
            pos_tweets = None
            neg_tweets = None
        
        # Forward pass with mixed precision
        with autocast(enabled=self.use_amp):
            # Encode anchor sets
            output = self.model(anchor_tweets, return_embeddings=True)
            logits = output['logits']
            set_embeddings = output['set_embeddings']
            
            # Encode positive and negative sets (for set-level DPO)
            set_pos_embeddings = None
            set_neg_embeddings = None
            
            if pos_tweets is not None and neg_tweets is not None:
                with torch.no_grad():  # Don't need gradients for pos/neg
                    pos_output = self.model(pos_tweets, return_embeddings=True)
                    neg_output = self.model(neg_tweets, return_embeddings=True)
                    set_pos_embeddings = pos_output['set_embeddings']
                    set_neg_embeddings = neg_output['set_embeddings']
            
            # Compute loss
            loss, metrics = self.loss_fn(
                logits=logits,
                labels=labels,
                set_embeddings=set_embeddings,
                set_pos_embeddings=set_pos_embeddings,
                set_neg_embeddings=set_neg_embeddings
            )
        
        # Backward pass
        self.optimizer.zero_grad()
        
        if self.use_amp:
            self.scaler.scale(loss).backward()
            
            # Gradient clipping
            if self.config and hasattr(self.config.training, 'max_grad_norm'):
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.training.max_grad_norm
                )
            
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            loss.backward()
            
            # Gradient clipping
            if self.config and hasattr(self.config.training, 'max_grad_norm'):
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.training.max_grad_norm
                )
            
            self.optimizer.step()
        
        # Update learning rate
        if self.scheduler:
            self.scheduler.step()
        
        return metrics
    
    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """
        Validate on validation set.
        
        Returns:
            Dictionary of average metrics
        """
        self.model.eval()
        
        total_metrics = {}
        num_batches = len(self.val_loader)
        
        progress_bar = tqdm(
            self.val_loader,
            desc="Validating",
            leave=False
        )
        
        for batch_data in progress_bar:
            metrics = self.validation_step(batch_data)
            
            # Accumulate metrics
            for key, value in metrics.items():
                if key not in total_metrics:
                    total_metrics[key] = 0.0
                total_metrics[key] += value
        
        # Compute averages
        avg_metrics = {k: v / num_batches for k, v in total_metrics.items()}
        
        return avg_metrics
    
    @torch.no_grad()
    def validation_step(self, batch_data: Tuple) -> Dict[str, float]:
        """
        Single validation step.
        
        Args:
            batch_data: Batch from DataLoader
            
        Returns:
            Dictionary of metrics
        """
        # Unpack batch
        if isinstance(batch_data, dict):
            anchor_tweets = batch_data['anchor_tweets']
            labels = batch_data['anchor_labels'].to(self.device)
            pos_tweets = batch_data['pos_tweets']
            neg_tweets = batch_data['neg_tweets']
        else:
            anchor_tweets, labels, _ = batch_data
            labels = labels.to(self.device)
            pos_tweets = None
            neg_tweets = None
        
        # Forward pass
        output = self.model(anchor_tweets, return_embeddings=True)
        logits = output['logits']
        set_embeddings = output['set_embeddings']
        
        # Encode pos/neg if available
        set_pos_embeddings = None
        set_neg_embeddings = None
        
        if pos_tweets is not None and neg_tweets is not None:
            pos_output = self.model(pos_tweets, return_embeddings=True)
            neg_output = self.model(neg_tweets, return_embeddings=True)
            set_pos_embeddings = pos_output['set_embeddings']
            set_neg_embeddings = neg_output['set_embeddings']
        
        # Compute loss
        loss, metrics = self.loss_fn(
            logits=logits,
            labels=labels,
            set_embeddings=set_embeddings,
            set_pos_embeddings=set_pos_embeddings,
            set_neg_embeddings=set_neg_embeddings
        )
        
        return metrics
    
    def train(self, num_epochs: int) -> Dict[str, list]:
        """
        Full training loop.
        
        Args:
            num_epochs: Number of epochs to train
            
        Returns:
            Dictionary of training history
        """
        logger.info("="*80)
        logger.info("Starting training")
        logger.info(f"  Epochs: {num_epochs}")
        logger.info("="*80)
        
        history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': []
        }
        
        for epoch in range(num_epochs):
            self.current_epoch = epoch
            
            # Train
            train_metrics = self.train_epoch()
            
            # Validate
            val_metrics = self.validate()
            
            # Log epoch summary
            if self.exp_logger:
                self.exp_logger.log_epoch_summary(
                    epoch + 1,
                    train_metrics,
                    val_metrics
                )
            
            # Update history
            history['train_loss'].append(train_metrics['loss_total'])
            history['train_acc'].append(train_metrics.get('accuracy', 0.0))
            history['val_loss'].append(val_metrics['loss_total'])
            history['val_acc'].append(val_metrics.get('accuracy', 0.0))
            
            # Save checkpoint
            is_best = val_metrics['accuracy'] > self.best_val_acc
            if is_best:
                self.best_val_acc = val_metrics['accuracy']
                self.best_val_loss = val_metrics['loss_total']
            
            if self.config and self.config.logging.checkpoint_dir:
                self.save_checkpoint(
                    epoch + 1,
                    val_metrics,
                    is_best=is_best
                )
        
        logger.info("="*80)
        logger.info("Training completed")
        logger.info(f"  Best validation accuracy: {self.best_val_acc:.4f}")
        logger.info(f"  Best validation loss: {self.best_val_loss:.4f}")
        logger.info("="*80)
        
        return history
    
    def save_checkpoint(
        self,
        epoch: int,
        metrics: Dict[str, float],
        is_best: bool = False
    ):
        """
        Save model checkpoint.
        
        Args:
            epoch: Current epoch
            metrics: Validation metrics
            is_best: Whether this is the best model so far
        """
        checkpoint = {
            'epoch': epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'metrics': metrics,
            'best_val_acc': self.best_val_acc,
            'best_val_loss': self.best_val_loss
        }
        
        if self.scheduler:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
        
        # Save regular checkpoint
        checkpoint_path = os.path.join(
            self.config.logging.checkpoint_dir,
            f'checkpoint_epoch_{epoch}.pt'
        )
        torch.save(checkpoint, checkpoint_path)
        logger.info(f"Saved checkpoint: {checkpoint_path}")
        
        # Save best model
        if is_best:
            best_path = os.path.join(
                self.config.logging.checkpoint_dir,
                'best_model.pt'
            )
            torch.save(checkpoint, best_path)
            logger.info(f"Saved best model: {best_path}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """
        Load model from checkpoint.
        
        Args:
            checkpoint_path: Path to checkpoint file
        """
        logger.info(f"Loading checkpoint: {checkpoint_path}")
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if self.scheduler and 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.current_epoch = checkpoint['epoch']
        self.global_step = checkpoint['global_step']
        self.best_val_acc = checkpoint.get('best_val_acc', 0.0)
        self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        
        logger.info(f"Loaded checkpoint from epoch {self.current_epoch}")
        logger.info(f"  Best val acc: {self.best_val_acc:.4f}")


def create_optimizer(
    model: nn.Module,
    config
) -> torch.optim.Optimizer:
    """
    Create optimizer with separate learning rates for encoder and classifier.
    
    Args:
        model: Model instance
        config: Config object
        
    Returns:
        Optimizer
    """
    # Separate parameters
    encoder_params = []
    other_params = []
    
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        
        if 'encoder' in name:
            encoder_params.append(param)
        else:
            other_params.append(param)
    
    # Create parameter groups with different learning rates
    param_groups = [
        {
            'params': encoder_params,
            'lr': config.training.encoder_learning_rate,
            'weight_decay': config.training.weight_decay
        },
        {
            'params': other_params,
            'lr': config.training.learning_rate,
            'weight_decay': config.training.weight_decay
        }
    ]
    
    optimizer = AdamW(param_groups)
    
    logger.info(f"Created optimizer:")
    logger.info(f"  Encoder params: {len(encoder_params)}, LR: {config.training.encoder_learning_rate}")
    logger.info(f"  Other params: {len(other_params)}, LR: {config.training.learning_rate}")
    
    return optimizer


def create_scheduler(
    optimizer: torch.optim.Optimizer,
    num_training_steps: int,
    config
) -> Optional[object]:
    """
    Create learning rate scheduler.
    
    Args:
        optimizer: Optimizer
        num_training_steps: Total number of training steps
        config: Config object
        
    Returns:
        Scheduler or None
    """
    if config.training.scheduler_type == "linear":
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=config.training.warmup_steps,
            num_training_steps=num_training_steps
        )
        logger.info(f"Created linear scheduler with {config.training.warmup_steps} warmup steps")
        return scheduler
    
    elif config.training.scheduler_type == "constant":
        return None
    
    else:
        logger.warning(f"Unknown scheduler type: {config.training.scheduler_type}")
        return None


# Testing
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(levelname)s | %(message)s')
    
    print("\n" + "="*80)
    print("Testing Trainer")
    print("="*80)
    print("\nTrainer module loaded successfully")
    print("Run main.py for full training pipeline test")
    print("\n✓ Trainer module ready!")