# config/config.py
from dataclasses import dataclass, field
from typing import Optional, Dict


# ================================================================
# Core Config Classes
# ================================================================

@dataclass
class DataConfig:
    data_path: str = "data/labeled_data.csv"
    text_column: str = "tweet"
    label_column: str = "label"
    num_classes: int = 3
    class_names: list = field(default_factory=lambda: ["hate", "offensive", "neutral"])
    set_size: int = 5
    min_set_size: int = 2
    train_ratio: float = 0.8
    val_ratio: float = 0.1
    test_ratio: float = 0.1
    random_seed: int = 42
    class_distribution: Optional[Dict[str, int]] = None
    label_mapping: Optional[Dict[str, int]] = None
    reverse_label_mapping: Optional[Dict[int, str]] = None


@dataclass
class ModelConfig:
    encoder_name: str = "distilbert-base-uncased"
    pooling_type: str = "mean"
    classifier_hidden_dim: int = 256
    classifier_dropout: float = 0.3
    freeze_encoder: bool = False
    max_length: int = 128

    # ================================================================
    # NEW: permutation-equivariant mapping
    # ================================================================
    use_equivariant: bool = False         # whether to enable equivariant block
    equivariant_type: str = "none"        # 'none' | 'deepsets' | 'attention'
    equivariant_layers: int = 1           # number of stacked layers
    equivariant_hidden: int = 256         # hidden size for φ/g or FFN
    equivariant_heads: int = 4            # for attention version
    equivariant_dropout: float = 0.1      # dropout in equivariant block


@dataclass
class LossConfig:
    lambda_ce: float = 1.0
    lambda_tweet_dpo: float = 0.1
    lambda_set_dpo: float = 0.5
    dpo_temperature: float = 0.1
    dpo_margin: float = 0.0


@dataclass
class TrainingConfig:
    learning_rate: float = 2e-5
    encoder_learning_rate: float = 1e-5
    weight_decay: float = 0.01
    num_epochs: int = 10
    batch_size: int = 8
    mixed_precision: bool = True
    max_grad_norm: float = 1.0
    scheduler_type: str = "linear"
    warmup_steps: int = 0
    device: str = "cuda" if __import__('torch').cuda.is_available() else "cpu"


@dataclass
class LoggingConfig:
    log_dir: str = "experiments/logs"
    checkpoint_dir: str = "experiments/checkpoints"
    experiment_name: str = "default_experiment"
    log_every_n_steps: int = 50
    exp_dir: str = "experiments/runs"


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)


# ================================================================
# Helper
# ================================================================

def get_default_config() -> Config:
    return Config()
