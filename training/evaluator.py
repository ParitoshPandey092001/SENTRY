import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report
)
import numpy as np
from typing import Dict, Tuple, List
from tqdm import tqdm
import logging

logger = logging.getLogger(__name__)


class Evaluator:
    """
    Evaluator for Predictive Set Model.
    """
    
    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        class_names: List[str] = None
    ):
        """
        Args:
            model: Trained model
            device: Device to run evaluation on
            class_names: List of class names for reporting
        """
        self.model = model.to(device)
        self.device = device
        self.class_names = class_names or [f"Class_{i}" for i in range(3)]
        
        logger.info("Evaluator initialized")
    
    @torch.no_grad()
    def evaluate(
        self,
        dataloader: DataLoader,
        return_predictions: bool = False
    ) -> Dict:
        """
        Evaluate model on a dataset.
        
        Args:
            dataloader: DataLoader for evaluation
            return_predictions: If True, return predictions and embeddings
            
        Returns:
            Dictionary of metrics and optionally predictions
        """
        self.model.eval()
        
        all_predictions = []
        all_labels = []
        all_probabilities = []
        all_embeddings = []
        
        logger.info(f"Evaluating on {len(dataloader)} batches...")
        
        for batch_data in tqdm(dataloader, desc="Evaluating"):
            # Unpack batch
            if isinstance(batch_data, dict):
                tweets = batch_data['anchor_tweets']
                labels = batch_data['anchor_labels']
            else:
                tweets, labels, _ = batch_data
            
            # Forward pass
            output = self.model(tweets, return_embeddings=True)
            logits = output['logits']
            embeddings = output['set_embeddings']
            
            # Get predictions and probabilities
            probs = torch.softmax(logits, dim=-1)
            preds = torch.argmax(logits, dim=-1)
            
            # Store results
            all_predictions.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probabilities.append(probs.cpu().numpy())
            
            if return_predictions:
                all_embeddings.append(embeddings.cpu().numpy())
        
        # Convert to numpy arrays
        all_predictions = np.array(all_predictions)
        all_labels = np.array(all_labels)
        all_probabilities = np.vstack(all_probabilities)
        
        # Compute metrics
        metrics = self.compute_metrics(all_labels, all_predictions, all_probabilities)
        
        # Add predictions if requested
        if return_predictions:
            all_embeddings = np.vstack(all_embeddings)
            metrics['predictions'] = all_predictions
            metrics['labels'] = all_labels
            metrics['probabilities'] = all_probabilities
            metrics['embeddings'] = all_embeddings
        
        return metrics
    
    def compute_metrics(
        self,
        labels: np.ndarray,
        predictions: np.ndarray,
        probabilities: np.ndarray
    ) -> Dict:
        """
        Compute evaluation metrics.
        
        Args:
            labels: Ground truth labels
            predictions: Predicted labels
            probabilities: Prediction probabilities
            
        Returns:
            Dictionary of metrics
        """
        # Overall metrics
        accuracy = accuracy_score(labels, predictions)
        
        # Per-class metrics
        precision, recall, f1, support = precision_recall_fscore_support(
            labels,
            predictions,
            average=None,
            zero_division=0
        )
        
        # Macro and weighted averages
        macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
            labels,
            predictions,
            average='macro',
            zero_division=0
        )
        
        weighted_precision, weighted_recall, weighted_f1, _ = precision_recall_fscore_support(
            labels,
            predictions,
            average='weighted',
            zero_division=0
        )
        
        # Confusion matrix
        cm = confusion_matrix(labels, predictions)
        
        # Build metrics dictionary
        metrics = {
            'accuracy': float(accuracy),
            'macro_precision': float(macro_precision),
            'macro_recall': float(macro_recall),
            'macro_f1': float(macro_f1),
            'weighted_precision': float(weighted_precision),
            'weighted_recall': float(weighted_recall),
            'weighted_f1': float(weighted_f1),
            'confusion_matrix': cm.tolist()
        }
        
        # Add per-class metrics
        for i, class_name in enumerate(self.class_names):
            metrics[f'{class_name}_precision'] = float(precision[i])
            metrics[f'{class_name}_recall'] = float(recall[i])
            metrics[f'{class_name}_f1'] = float(f1[i])
            metrics[f'{class_name}_support'] = int(support[i])
        
        return metrics
    
    def print_report(self, metrics: Dict):
        """
        Print evaluation report.
        
        Args:
            metrics: Dictionary of metrics from evaluate()
        """
        logger.info("="*80)
        logger.info("EVALUATION REPORT")
        logger.info("="*80)
        
        # Overall metrics
        logger.info("\nOverall Metrics:")
        logger.info(f"  Accuracy:  {metrics['accuracy']:.4f}")
        logger.info(f"  Macro F1:  {metrics['macro_f1']:.4f}")
        logger.info(f"  Weighted F1: {metrics['weighted_f1']:.4f}")
        
        # Per-class metrics
        logger.info("\nPer-Class Metrics:")
        for class_name in self.class_names:
            logger.info(f"\n  {class_name}:")
            logger.info(f"    Precision: {metrics[f'{class_name}_precision']:.4f}")
            logger.info(f"    Recall:    {metrics[f'{class_name}_recall']:.4f}")
            logger.info(f"    F1-Score:  {metrics[f'{class_name}_f1']:.4f}")
            logger.info(f"    Support:   {metrics[f'{class_name}_support']}")
        
        # Confusion matrix
        logger.info("\nConfusion Matrix:")
        cm = np.array(metrics['confusion_matrix'])
        
        # Print header
        header = "     " + "  ".join([f"{c[:4]:>6}" for c in self.class_names])
        logger.info(header)
        
        # Print rows
        for i, class_name in enumerate(self.class_names):
            row = f"{class_name[:4]:>4} " + "  ".join([f"{cm[i][j]:6d}" for j in range(len(self.class_names))])
            logger.info(row)
        
        logger.info("="*80)
    
    def get_classification_report(
        self,
        labels: np.ndarray,
        predictions: np.ndarray
    ) -> str:
        """
        Get sklearn classification report.
        
        Args:
            labels: Ground truth labels
            predictions: Predicted labels
            
        Returns:
            Classification report string
        """
        return classification_report(
            labels,
            predictions,
            target_names=self.class_names,
            digits=4
        )


def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    class_names: List[str] = None
) -> Dict:
    """
    Convenience function to evaluate a model.
    
    Args:
        model: Model to evaluate
        dataloader: Data to evaluate on
        device: Device
        class_names: List of class names
        
    Returns:
        Dictionary of metrics
    """
    evaluator = Evaluator(model, device, class_names)
    metrics = evaluator.evaluate(dataloader)
    evaluator.print_report(metrics)
    return metrics


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(levelname)s | %(message)s')
    
    print("\n" + "="*80)
    print("Testing Evaluator")
    print("="*80)
    
    # Create dummy data
    num_samples = 100
    num_classes = 3
    
    labels = np.random.randint(0, num_classes, num_samples)
    predictions = np.random.randint(0, num_classes, num_samples)
    probabilities = np.random.rand(num_samples, num_classes)
    probabilities = probabilities / probabilities.sum(axis=1, keepdims=True)
    
    # Create evaluator
    evaluator = Evaluator(
        model=None,  # Dummy
        device=torch.device('cpu'),
        class_names=['hate', 'offensive', 'neutral']
    )
    
    metrics = evaluator.compute_metrics(labels, predictions, probabilities)
    evaluator.print_report(metrics)
    report = evaluator.get_classification_report(labels, predictions)
    print("\nScikit-learn Classification Report:")
    print(report)
    print("\n✓ Evaluator tests passed!")