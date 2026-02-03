# MINet1.0 Project Summary

## Overview

MINet1.0 (Multi-view Interaction Network 1.0) is an enhanced microbiome analysis model built upon the MGM (Microbial General Model) framework. This project introduces three key innovations to improve model performance and interpretability:

### Key Innovations

1. **MLP-based Abundance Mapping**
   - Replaces traditional sinusoidal position encoding
   - Uses a three-layer MLP to map raw microbial abundance data to high-dimensional representations
   - Captures species-specific abundance patterns

2. **Co-occurrence Attention Mechanism**
   - Incorporates contribution network information into the attention mechanism
   - Learns species interaction patterns through a learnable co-occurrence matrix
   - Provides interpretable attention weights for species relationships

3. **Learnable Beta Weighting**
   - Balances between standard transformer attention and co-occurrence bias
   - Parameterized as β = sigmoid(learnable_parameter) to ensure [0, 1] range
   - Allows the model to learn optimal integration strategy

## Project Structure

```
minet/
├── src/                           # Source code
│   ├── models/                   # Model architectures
│   │   ├── minet_model.py        # Main MINet1.0 model (213 lines)
│   │   └── __init__.py           # Model exports
│   ├── data/                     # Data processing
│   │   ├── dataset.py            # Dataset classes (139 lines)
│   │   └── __init__.py           # Data exports
│   ├── utils/                    # Utilities
│   │   ├── config.py             # Configuration (59 lines)
│   │   ├── minet_features.py     # Feature extraction
│   │   ├── position_encoding.py  # Position encoding
│   │   ├── training_utils.py     # Training helpers (56 lines)
│   │   ├── visualization.py      # Visualization
│   │   └── __init__.py           # Utils exports
│   └── evaluation/               # Evaluation
│       ├── metrics.py            # Metrics (87 lines)
│       └── __init__.py           # Evaluation exports
├── CLI/                          # Command line interface
│   └── minet_cli.py             # CLI (46 lines)
├── configs/                      # Configurations
│   └── default_config.yaml       # Default settings (50 lines)
├── examples/                     # Example scripts
│   ├── train_example.py          # Training (167 lines)
│   ├── test_example.py           # Testing
│   ├── data_preprocessing_example.py  # Data prep
│   ├── prediction_example.py     # Prediction
│   └── complete_example.py       # Complete workflow (247 lines)
├── tests/                        # Test suite
│   ├── test_minet_model.py      # Model tests
│   └── test_minet_complete.py   # Complete tests (324 lines)
├── demo/                         # Demo
│   └── demo_minet.py            # Interactive demo (202 lines)
├── README.md                     # Main documentation
├── INSTALL.md                    # Installation guide
├── setup.py                      # Package setup
└── PROJECT_SUMMARY.md           # This file
```

## Core Components

### 1. MLPAbundanceMapper (minet_model.py:11-34)

```python
class MLPAbundanceMapper(nn.Module):
    """MLP-based abundance mapping for position encoding"""

    Architecture:
    Input (num_species) → Linear(hidden_dim) → ReLU →
    Linear(hidden_dim) → ReLU → Linear(output_dim)

    Purpose: Map raw abundance data to position encoding
    that captures species-specific patterns.
```

### 2. CoOccurrenceAttention (minet_model.py:37-86)

```python
class CoOccurrenceAttention(nn.Module):
    """Co-occurrence attention mechanism"""

    Learnable Parameters:
    - attention_weights: [num_species, hidden_dim]
    - cooccurrence_matrix: [num_species, num_species]

    Purpose: Compute attention based on co-occurrence patterns
    from contribution networks.
```

### 3. MINet1_0 (minet_model.py:89-212)

```python
class MINet1_0(nn.Module):
    """Main MINet1.0 model"""

    Key Features:
    - Feature projection to hidden dimension
    - Multi-layer transformer encoder
    - MLP abundance mapping (optional)
    - Co-occurrence attention (optional)
    - Learnable beta weighting (optional)

    Output:
    - final_output: Task-specific predictions
    - species_predictions: Per-species predictions
    - attention_weights: Interpretable attention patterns
    - combined_output: Weighted combination of attention outputs
```

## Mathematical Formulation

### 1. Abundance Mapping

Given abundance data **a** ∈ ℝ^N (N species), the MLP-based position encoding is:

```
e = MLP(a) = f₃(ReLU(f₂(ReLU(f₁(a)))))

where f₁, f₂, f₃ are linear layers
```

### 2. Co-occurrence Attention

Given species features **X** ∈ ℝ^(B×N×D) (B=batch, N=species, D=hidden):

```
A = softmax(X @ W @ C)

where:
- W ∈ ℝ^(D×N) is learnable attention weights
- C ∈ ℝ^(N×N) is learnable co-occurrence matrix
- @ denotes matrix multiplication

Attention output: o = A @ X
```

### 3. Beta Weighting

The final representation combines transformer and attention outputs:

```
β = sigmoid(β_learnable)

h = (1 - β) · h_transformer + β · h_attention

where:
- h_transformer: Mean over species dimension
- h_attention: Co-occurrence attention output
```

## Usage Examples

### Basic Usage

```python
from minet.src.models import MINet1_0
import torch

# Initialize model
model = MINet1_0(
    num_species=100,
    hidden_dim=128,
    use_mlp_abundance=True,
    use_cooccurrence_attention=True,
    use_learnable_beta=True
)

# Forward pass
features = torch.randn(32, 100, 1)
abundance = torch.randn(32, 100)
outputs = model(features, abundance)

# Access outputs
predictions = outputs['final_output']
attention_weights = outputs['attention_weights']
beta = torch.sigmoid(model.beta).item()
```

### Training Example

```python
# See examples/complete_example.py
# See examples/train_example.py

from examples.complete_example import main
main()
```

### Running Demo

```python
# See demo/demo_minet.py
python minet/demo/demo_minet.py
```

### Running Tests

```python
# Run all tests
python minet/tests/test_minet_complete.py

# Or using pytest
pytest minet/tests/
```

## Installation

### From Source

```bash
cd minet
pip install -r requirements.txt
pip install -e .
```

### Quick Verification

```python
from minet.src.models import MINet1_0
import torch

model = MINet1_0(num_species=50)
print("MINet1.0 installed successfully!")
```

## Configuration

The model is configured via `configs/default_config.yaml`:

```yaml
model:
  hidden_dim: 128              # Hidden dimension
  num_layers: 3                # Number of transformer layers
  dropout: 0.1                 # Dropout rate
  use_mlp_abundance: true      # Enable MLP abundance mapping
  use_cooccurrence_attention: true  # Enable co-occurrence attention
  use_learnable_beta: true     # Enable learnable beta weighting

training:
  batch_size: 32
  epochs: 100
  learning_rate: 0.001
  optimizer: "adam"
```

## Comparison with MGM

| Feature | MGM | MINet1.0 |
|---------|-----|----------|
| Position Encoding | Sinusoidal | MLP-based abundance mapping |
| Attention | Standard self-attention | + Co-occurrence attention |
| Attention-Bias Balance | Fixed | Learnable beta (β) |
| Network Information | Not used | Co-occurrence matrix |
| Interpretability | Attention weights only | + Attention + Abundance mapping |

## Key Files Reference

| File | Lines | Purpose |
|------|-------|---------|
| `minet_model.py` | 213 | Core model architecture |
| `dataset.py` | 139 | Dataset and data loading |
| `metrics.py` | 87 | Evaluation metrics |
| `training_utils.py` | 56 | Training utilities |
| `complete_example.py` | 247 | Complete workflow example |
| `test_minet_complete.py` | 324 | Comprehensive tests |
| `demo_minet.py` | 202 | Interactive demo |

## Testing Coverage

- MLPAbundanceMapper: 2 test methods
- CoOccurrenceAttention: 2 test methods
- MINet1_0: 5 test methods
- MicrobialDataset: 2 test methods
- Collator: 1 test method
- Utils: 3 test methods
- Evaluation: 2 test methods

Total: 17 test methods covering all major components.

## Visualization

The project includes visualization capabilities:

1. **Attention Heatmaps**: Visualize species attention patterns
2. **Training History**: Plot loss and metrics over epochs
3. **Abundance Encoding**: Visualize encoded abundance representations

## Future Enhancements

Potential improvements for future versions:

1. **Multi-head Co-occurrence Attention**: Extend to multiple attention heads
2. **Hierarchical Attention**: Add taxonomic hierarchy
3. **Meta-learning**: Learn initialization across different datasets
4. **Graph Neural Networks**: Incorporate phylogenetic tree structure
5. **Self-supervised Pretraining**: Pretrain on large unlabeled datasets

## Citation

If you use MINet1.0 in your research, please cite:

```bibtex
@article{minet2024,
  title={MINet1.0: Multi-view Interaction Network for Enhanced Microbiome Analysis},
  author={Your Name},
  journal={Journal of Computational Biology},
  year={2024}
}
```

## License

MIT License - See LICENSE file for details.

## Contact

For questions or contributions, please:
- Open an issue on GitHub
- Contact: your.email@example.com

---

**Project Status**: ✅ Complete and Ready for Use

**Last Updated**: 2025-02-02
