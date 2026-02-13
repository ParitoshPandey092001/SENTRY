"""
Logging utilities for experiment tracking and debugging.
Provides colored console output and structured file logging.
"""

import logging
import sys
from pathlib import Path
from datetime import datetime
from typing import Optional
import json


class ColoredFormatter(logging.Formatter):
    """Custom formatter with colored output for console"""
    
    # ANSI color codes
    COLORS = {
        'DEBUG': '\033[36m',      # Cyan
        'INFO': '\033[32m',       # Green
        'WARNING': '\033[33m',    # Yellow
        'ERROR': '\033[31m',      # Red
        'CRITICAL': '\033[35m',   # Magenta
        'RESET': '\033[0m'        # Reset
    }
    
    def format(self, record):
        # Add color to levelname
        levelname = record.levelname
        if levelname in self.COLORS:
            record.levelname = f"{self.COLORS[levelname]}{levelname}{self.COLORS['RESET']}"
        
        return super().format(record)


class ExperimentLogger:
    """
    Main logger class for experiment tracking.
    Handles both console and file logging with metrics tracking.
    """
    
    def __init__(
        self,
        name: str,
        log_dir: str,
        console_level: int = logging.INFO,
        file_level: int = logging.DEBUG
    ):
        self.name = name
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # Create logger
        self.logger = logging.getLogger(name)
        self.logger.setLevel(logging.DEBUG)
        self.logger.handlers.clear()  # Clear existing handlers
        
        # Setup handlers
        self._setup_console_handler(console_level)
        self._setup_file_handler(file_level)
        
        # Metrics storage
        self.metrics_log = []
        self.metrics_file = self.log_dir / "metrics.jsonl"
        
    def _setup_console_handler(self, level: int):
        """Setup colored console handler"""
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        
        # Colored format for console
        console_format = ColoredFormatter(
            fmt='%(levelname)s | %(asctime)s | %(message)s',
            datefmt='%H:%M:%S'
        )
        console_handler.setFormatter(console_format)
        self.logger.addHandler(console_handler)
    
    def _setup_file_handler(self, level: int):
        """Setup detailed file handler"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = self.log_dir / f"train_{timestamp}.log"
        
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(level)
        
        # Detailed format for file
        file_format = logging.Formatter(
            fmt='%(levelname)-8s | %(asctime)s | %(name)s | %(funcName)s:%(lineno)d | %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        file_handler.setFormatter(file_format)
        self.logger.addHandler(file_handler)
        
        self.log_file = log_file
    
    def info(self, message: str):
        """Log info message"""
        self.logger.info(message)
    
    def debug(self, message: str):
        """Log debug message"""
        self.logger.debug(message)
    
    def warning(self, message: str):
        """Log warning message"""
        self.logger.warning(message)
    
    def error(self, message: str):
        """Log error message"""
        self.logger.error(message)
    
    def critical(self, message: str):
        """Log critical message"""
        self.logger.critical(message)
    
    def log_metrics(self, step: int, metrics: dict, phase: str = "train"):
        """
        Log metrics to both console and file.
        
        Args:
            step: Current training step/epoch
            metrics: Dictionary of metric_name -> value
            phase: 'train', 'val', or 'test'
        """
        # Format metrics for console
        metrics_str = " | ".join([f"{k}: {v:.4f}" for k, v in metrics.items()])
        self.info(f"[{phase.upper()}] Step {step} | {metrics_str}")
        
        # Store in metrics log
        log_entry = {
            "step": step,
            "phase": phase,
            "timestamp": datetime.now().isoformat(),
            **metrics
        }
        self.metrics_log.append(log_entry)
        
        # Append to JSONL file (each line is a JSON object)
        with open(self.metrics_file, 'a') as f:
            f.write(json.dumps(log_entry) + '\n')
    
    def log_hyperparameters(self, config: dict):
        """Log hyperparameters at start of training"""
        self.info("=" * 80)
        self.info("HYPERPARAMETERS")
        self.info("=" * 80)
        
        def log_dict(d, indent=0):
            for key, value in d.items():
                if isinstance(value, dict):
                    self.info("  " * indent + f"{key}:")
                    log_dict(value, indent + 1)
                else:
                    self.info("  " * indent + f"{key}: {value}")
        
        log_dict(config)
        self.info("=" * 80)
    
    def log_model_summary(self, model, sample_input=None):
        """Log model architecture summary"""
        self.info("=" * 80)
        self.info("MODEL ARCHITECTURE")
        self.info("=" * 80)
        
        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        self.info(f"Total parameters: {total_params:,}")
        self.info(f"Trainable parameters: {trainable_params:,}")
        self.info(f"Non-trainable parameters: {total_params - trainable_params:,}")
        
        # Model structure
        self.info("\nModel Structure:")
        self.info(str(model))
        self.info("=" * 80)
    
    def log_data_stats(self, stats: dict):
        """Log dataset statistics"""
        self.info("=" * 80)
        self.info("DATASET STATISTICS")
        self.info("=" * 80)
        for key, value in stats.items():
            self.info(f"{key}: {value}")
        self.info("=" * 80)
    
    def log_epoch_summary(self, epoch: int, train_metrics: dict, val_metrics: dict):
        """Log end-of-epoch summary"""
        self.info("=" * 80)
        self.info(f"EPOCH {epoch} SUMMARY")
        self.info("=" * 80)
        
        self.info("Training Metrics:")
        for k, v in train_metrics.items():
            self.info(f"  {k}: {v:.4f}")
        
        self.info("\nValidation Metrics:")
        for k, v in val_metrics.items():
            self.info(f"  {k}: {v:.4f}")
        
        self.info("=" * 80)
    
    def save_final_metrics(self, metrics: dict, filename: str = "final_results.json"):
        """Save final test metrics"""
        results_path = self.log_dir / filename
        with open(results_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        self.info(f"Final results saved to {results_path}")
    
    def close(self):
        """Close all handlers"""
        for handler in self.logger.handlers:
            handler.close()
            self.logger.removeHandler(handler)


class MetricsTracker:
    """
    Track and compute running averages of metrics during training.
    Useful for tracking loss components, accuracy, etc.
    """
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        """Reset all tracked metrics"""
        self.metrics = {}
        self.counts = {}
    
    def update(self, metrics: dict, n: int = 1):
        """
        Update metrics with new values.
        
        Args:
            metrics: Dictionary of metric_name -> value
            n: Number of samples (for weighted averaging)
        """
        for key, value in metrics.items():
            if key not in self.metrics:
                self.metrics[key] = 0.0
                self.counts[key] = 0
            
            self.metrics[key] += value * n
            self.counts[key] += n
    
    def compute(self) -> dict:
        """Compute average of all metrics"""
        return {
            key: self.metrics[key] / self.counts[key]
            for key in self.metrics.keys()
        }
    
    def get_last(self, key: str) -> float:
        """Get last value of a specific metric"""
        return self.metrics.get(key, 0.0) / max(self.counts.get(key, 1), 1)


def setup_logger(name: str, log_dir: str, config: Optional[dict] = None) -> ExperimentLogger:
    """
    Convenience function to setup logger.
    
    Args:
        name: Logger name (usually experiment name)
        log_dir: Directory to save logs
        config: Optional config dict to log
    
    Returns:
        Configured ExperimentLogger
    """
    logger = ExperimentLogger(name, log_dir)
    
    if config is not None:
        logger.log_hyperparameters(config)
    
    return logger


# Example usage and testing
if __name__ == "__main__":
    # Test logger
    logger = setup_logger(
        name="test_experiment",
        log_dir="test_logs"
    )
    
    # Test different log levels
    logger.debug("This is a debug message")
    logger.info("This is an info message")
    logger.warning("This is a warning message")
    logger.error("This is an error message")
    
    # Test metrics logging
    for step in range(5):
        metrics = {
            "loss": 0.5 - step * 0.05,
            "accuracy": 0.7 + step * 0.05,
            "f1_score": 0.65 + step * 0.06
        }
        logger.log_metrics(step, metrics, phase="train")
    
    # Test hyperparameter logging
    config = {
        "model": {
            "encoder": "distilbert",
            "hidden_dim": 768
        },
        "training": {
            "lr": 2e-5,
            "epochs": 10
        }
    }
    logger.log_hyperparameters(config)
    
    # Test data stats
    stats = {
        "train_samples": 1000,
        "val_samples": 200,
        "test_samples": 200,
        "num_classes": 3
    }
    logger.log_data_stats(stats)
    
    # Test metrics tracker
    tracker = MetricsTracker()
    for i in range(10):
        tracker.update({"loss": 0.5 - i * 0.01, "acc": 0.7 + i * 0.01})
    
    print("\nMetrics Tracker Results:")
    print(tracker.compute())
    
    logger.info("Logger test completed!")
    logger.close()