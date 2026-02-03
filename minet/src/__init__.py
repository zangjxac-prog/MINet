
"""
MINet1.0: Multi-view Interaction Network with Enhanced Features

This package provides an enhanced microbiome analysis model with:
- MLP-based abundance mapping for position encoding
- Co-occurrence attention mechanism
- Learnable beta weighting for attention-bias balance
"""

__version__ = "1.0.0"
__author__ = "Your Name"
__email__ = "your.email@example.com"

# Import main components
from .models import MINet1_0, MLPAbundanceMapper, CoOccurrenceAttention
from .data import MicrobialDataset, create_paired_data_loaders
from .utils import set_random_seed, get_optimizer, get_scheduler
from .evaluation import evaluate_model, calculate_metrics

__all__ = [
    "MINet1_0",
    "MLPAbundanceMapper",
    "CoOccurrenceAttention",
    "MicrobialDataset",
    "create_paired_data_loaders",
    "set_random_seed",
    "get_optimizer",
    "get_scheduler",
    "evaluate_model",
    "calculate_metrics",
]

