"""From-scratch convolutional neural network engine (NumPy only).

No deep-learning framework, no library convolution/pooling, no autodiff:
every forward and backward pass is written by hand and verified against
numerical gradients in ``tests/``.
"""
from .errors import ConfigError, ShapeError
from .model import Sequential, analyze_architecture, expand_blocks
from .losses import CategoricalCrossEntropy, MeanSquaredError, get_loss
from .optimizers import Adam, GradientDescent, Momentum, RMSprop, make_optimizer
from .trainer import confusion_matrix, evaluate, fit

__all__ = [
    "Sequential", "analyze_architecture", "expand_blocks", "ShapeError", "ConfigError",
    "CategoricalCrossEntropy", "MeanSquaredError", "get_loss", "Adam", "GradientDescent",
    "Momentum", "RMSprop", "make_optimizer", "fit", "evaluate", "confusion_matrix",
]
