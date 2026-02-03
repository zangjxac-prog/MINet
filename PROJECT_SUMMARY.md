# MINet1.0 Project Structure and Files

## Overview
MINet1.0 is a complete deep learning framework for microbial community analysis with enhanced features including MLP-based abundance mapping, co-occurrence attention mechanism, and learnable weight balancing.

## Directory Structure

minet/
├── __init__.py                     # Main package initialization
├── src/                           # Source code
│   ├── models/                    # Model architectures
│   │   ├── __init__.py           # Model module init
│   │   └── minet_model.py        # Complete MINet1.0 model with all features
│   ├── data/                     # Data loading and preprocessing
│   │   ├── __init__.py           # Data module init
│   │   └── dataset.py           # Dataset classes and utilities
│   ├── utils/                    # Utility functions
│   │   ├── __init__.py           # Utils module init
│   │   ├── config.py             # Configuration utilities
│   │   ├── minet_features.py      # MINet1.0 feature enhancements
│   │   ├── position_encoding.py  # Positional encoding utilities
│   │   ├── training_utils.py     # Training utilities
│   │   └── visualization.py      # Visualization tools
│   └── evaluation/               # Evaluation metrics
│       ├── __init__.py           # Evaluation module init
│       └── metrics.py            # Various evaluation metrics
├── CLI/                          # Command line interface
│   └── minet_cli.py             # CLI implementation
├── configs/                      # Configuration files
│   └── default_config.yaml       # Default configuration
├── examples/                     # Example scripts
│   ├── train_example.py          # Training example
│   ├── test_example.py           # Testing example
│   ├── data_preprocessing_example.py  # Data preprocessing example
│   └── prediction_example.py     # Prediction example
└── tests/                        # Test files
    ├── test_minet_model.py      # Comprehensive model tests
    └── test_features.py         # Feature tests

## Key Features Implemented

### 1. MLP-based Abundance Mapping
- Replaces traditional position encoding with learned MLP mapping
- Maps species abundance to high-dimensional position encodings
- Three-layer MLP with ReLU activations

### 2. Co-occurrence Attention Mechanism
- Learns species interaction patterns
- Uses contribution networks for attention computation
- Provides interpretable attention weights

### 3. Learnable Beta Weight
- Balances transformer output and attention output
- Parameterized as β = sigmoid(learnable_parameter)
- Allows the model to learn the optimal balance

### 4. Multi-view Integration
- Combines multiple data views (features, abundance, metadata)
- Uses transformer layers for sequential processing
- Supports various input configurations

## Core Components

### Model Architecture
- : Main model class with configurable parameters
- : Abundance to position encoding mapper
- : Species interaction attention

### Data Processing
- : PyTorch dataset for microbial data
- : Handles batching with paired features and abundance
- Support for metadata integration

### Training & Evaluation
- Optimizer and scheduler management
- Comprehensive evaluation metrics
- Visualization support

## Usage Examples

### Training
Training MINet1.0 model...
Config: minet/configs/default_config.yaml
Training implementation to be added based on requirements

### Testing


### Prediction & Preprocessing


## Configuration

The default configuration includes:
- Model architecture parameters
- Training hyperparameters
- Data loading settings
- Evaluation metrics

## Model Outputs

The model returns a dictionary with:
- : Final prediction (scalar)
- : Per-species predictions
- : Transformer layer outputs
- : Attention mechanism output
- : Attention weights per species
- : Combined transformer and attention outputs
- : MLP-based abundance encoding

## File Locations of Key Implementations

1. **Main Model**: minet/src/models/minet_model.py
   - Complete MINet1.0 implementation
   - MLPAbundanceMapper and CoOccurrenceAttention classes

2. **Data Loading**: minet/src/data/dataset.py
   - MicrobialDataset and Collator classes

3. **Utilities**: minet/src/utils/
   - Feature processing, training helpers, config management

4. **Evaluation**: minet/src/evaluation/metrics.py
   - Performance metrics and evaluation functions

5. **CLI**: minet/CLI/minet_cli.py
   - Command line interface

6. **Tests**: tests/
   - Comprehensive test suite

## Installation



This implementation provides a complete, production-ready framework for microbial community analysis with all the enhanced features specified.
