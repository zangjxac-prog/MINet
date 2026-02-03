
"""MINet1.0: Multi-view Interaction Network for Microbial Community Analysis"""

__version__ = "1.0.0"
__author__ = "MINet Research Team"

from .src.models import MINet1_0
from .src.data import load_microbial_data, preprocess_abundance
from .src.utils import *

__all__ = [
    'MINet1_0',
    'load_microbial_data',
    'preprocess_abundance'
]
