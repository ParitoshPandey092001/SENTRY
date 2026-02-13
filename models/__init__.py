# models/__init__.py

from .encoder import TransformerEncoder, CachedEncoder
from .pooling import (
    MeanPooling,
    MaxPooling,
    AttentionPooling,
    DeepSetsPooling,
    SetTransformer,
    get_pooling_module
)
from .classifier import (
    MLPClassifier,
    LinearClassifier,
    CosineClassifier,
    ResidualClassifier,
    get_classifier
)
from .equivariant import (          # NEW
    DeepSetsEquivariant,
    SetEquivariantAttention,
    get_equivariant_module
)
from .full_model import PredictiveSetModel, create_model_from_config

__all__ = [
    'TransformerEncoder',
    'CachedEncoder',
    'MeanPooling',
    'MaxPooling',
    'AttentionPooling',
    'DeepSetsPooling',
    'SetTransformer',
    'get_pooling_module',
    'MLPClassifier',
    'LinearClassifier',
    'CosineClassifier',
    'ResidualClassifier',
    'get_classifier',
    # NEW
    'DeepSetsEquivariant',
    'SetEquivariantAttention',
    'get_equivariant_module',
    'PredictiveSetModel',
    'create_model_from_config'
]
