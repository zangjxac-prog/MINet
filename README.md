# MINet1.0: Multi-view Interaction Network for Microbial Community Analysis

MINet1.0 is a deep learning framework designed for microbial community analysis with enhanced features including MLP-based abundance mapping, co-occurrence attention mechanism, and learnable weight balancing.

## Features

- **MLP-based Abundance Mapping**: Enhanced position encoding using multi-layer perceptrons
- **Co-occurrence Attention**: Attention mechanism based on species contribution networks
- **Learnable Beta**: Balances attention and bias in the model
- **Multi-view Integration**: Combines multiple data views for improved predictions
- **Flexible Architecture**: Configurable transformer layers and parameters

## Project Structure

```
minet/
├── __init__.py                 # Main package initialization
├── src/                        # Source code
│   ├── models/                # Model architectures
│   │   ├── __init__.py
│   │   └── minet_model.py     # Main MINet1.0 model
│   ├── data/                  # Data loading and preprocessing
│   │   ├── __init__.py
│   │   └── data_loader.py     # Data loading utilities
│   ├── utils/                 # Utility functions
│   │   ├── __init__.py
│   │   ├── config.py          # Configuration utilities
│   │   ├── training_utils.py   # Training utilities
│   │   ├── visualization.py    # Visualization tools
│   │   └── minet_features.py  # MINet1.0 feature enhancements
│   └── evaluation/            # Evaluation metrics
│       ├── __init__.py
│       └── metrics.py         # Evaluation metrics
├── CLI/                       # Command line interface
│   └── minet_cli.py          # CLI implementation
├── configs/                   # Configuration files
│   └── default_config.yaml    # Default configuration
├── examples/                  # Example scripts
│   ├── train_example.py       # Training example
│   └── test_example.py        # Testing example
└── tests/                     # Test files
    ├── test_minet_model.py    # Model tests
    └── test_features.py       # Feature tests
```

## Quick Start

### Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd MGM
pip install -r requirements.txt
```

### Training a Model

1. Prepare your microbial data in CSV format
2. Configure your parameters in `configs/default_config.yaml`
3. Run the training script:
```bash
python examples/train_example.py
```

Or use the CLI:
```bash
python minet/CLI/minet_cli.py train --config minet/configs/default_config.yaml
```

### Testing the Model

Run the test example:
```bash
python examples/test_example.py
```

### Configuration

The main configuration file `configs/default_config.yaml` contains:

- `model`: Model architecture parameters
- `training`: Training parameters
- `data`: Data loading and preprocessing
- `evaluation`: Evaluation settings
- `visualization`: Plotting options

## Model Architecture

MINet1.0 consists of several key components:

1. **MLP Abundance Mapper**: Maps species abundance to position encoding
2. **Transformer Layers**: Multi-head self-attention layers
3. **Co-occurrence Attention**: Species interaction-based attention
4. **Learnable Beta**: Balances attention and transformer outputs
5. **Output Layers**: Final prediction and classification layers

## Usage Examples

### Basic Model Usage

```python
import torch
from minet.src.models import MINet1_0

# Create model
model = MINet1_0(
    num_species=100,
    hidden_dim=128,
    use_mlp_abundance=True,
    use_cooccurrence_attention=True,
    use_learnable_beta=True
)

# Forward pass
features = torch.randn(32, 100, 1)  # batch_size, num_species, 1
abundance = torch.rand(32, 100)     # batch_size, num_species
outputs = model(features, abundance)

# Access outputs
final_output = outputs["final_output"]
attention_weights = outputs["attention_weights"]
```

### Data Loading

```python
from minet.src.data import load_microbial_data, create_data_loaders

# Load data
data_dict, info_dict = load_microbial_data(
    file_path="microbial_data.csv",
    abundance_column="abundance",
    label_column="label"
)

# Create data loaders
train_loader, val_loader, test_loader = create_data_loaders(
    data_dict,
    batch_size=32,
    train_split=0.7
)
```

## Key Features

### MLP-based Abundance Mapping

Replaces traditional position encoding with a learned mapping from abundance data:
```python
class MLPAbundanceMapper(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )
```

### Co-occurrence Attention

Uses species contribution networks to compute attention:
```python
class CoOccurrenceAttention(nn.Module):
    def forward(self, species_features):
        # Compute attention using cooccurrence patterns
        attention_scores = torch.matmul(species_features, self.attention_weights.t())
        cooccurrence_scores = torch.matmul(attention_scores, self.cooccurrence_matrix)
        attention_weights = F.softmax(cooccurrence_scores, dim=-1)
        return attention_output, attention_weights
```

### Learnable Beta Balancing

Balances transformer output and attention output:
```python
beta = torch.sigmoid(self.beta)  # Learnable beta
combined_output = (1 - beta) * transformer_output + beta * attention_output
```

## Performance Metrics

The model supports various evaluation metrics:

- Classification metrics: Accuracy, Precision, Recall, F1, ROC-AUC
- Abundance metrics: MSE, MAE, R², Relative MAE
- Attention visualization: Attention weights, co-occurrence matrices

## Contributing

Please follow the contributing guidelines when submitting pull requests.

## License

This project is licensed under the MIT License.
