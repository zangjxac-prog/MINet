# MINet1.0 Installation Guide

## Prerequisites

- Python 3.8 or higher
- PyTorch 1.9 or higher
- CUDA (optional, for GPU support)

## Installation

### Option 1: From Source

1. Clone the repository:
```bash
git clone <repository-url>
cd minet
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Install the package in development mode:
```bash
pip install -e .
```

### Option 2: Direct Installation

1. Navigate to the minet directory:
```bash
cd minet
```

2. Install all requirements:
```bash
pip install torch>=1.9.0 numpy>=1.20.0 pandas>=1.3.0 scikit-learn>=0.24.0 matplotlib>=3.3.0 seaborn>=0.11.0 PyYAML>=5.4.0 tqdm>=4.60.0
```

## Verification

### Run Tests

```bash
# Run all tests
python -m pytest tests/

# Run specific test
python tests/test_minet_complete.py
```

### Quick Test

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from minet.src.models import MINet1_0
import torch

# Create model
model = MINet1_0(num_species=50, hidden_dim=64)

# Test forward pass
features = torch.randn(32, 50, 1)
outputs = model(features)

print("Model test successful!")
print(f"Output shape: {outputs['final_output'].shape}")
```

## Configuration

### GPU Support

To use GPU, ensure you have CUDA installed and set the device in your configuration:

```python
import torch
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)
```

### Environment Variables

Optional environment variables:
```bash
export CUDA_VISIBLE_DEVICES=0,1  # Specify which GPUs to use
export PYTHONPATH="${PYTHONPATH}:$(pwd)"  # Add to Python path
```

## Common Issues

### 1. CUDA Error

If you encounter CUDA errors:
```bash
# Check CUDA installation
python -c "import torch; print(torch.cuda.is_available())"
python -c "import torch; print(torch.version.cuda)"
```

Solution: Install compatible CUDA version or use CPU mode.

### 2. Import Error

If you encounter import errors:
```bash
# Ensure minet is installed correctly
python -c "from minet.src.models import MINet1_0; print('Import successful')"
```

Solution: Install with `pip install -e .` or add the path manually.

### 3. Memory Issues

If you encounter memory issues:
- Reduce batch size in configuration
- Use gradient checkpointing
- Use mixed precision training

## Performance Tips

1. **Batch Size**: Adjust based on your GPU memory
2. **Mixed Precision**: Enable for faster training
3. **Data Loading**: Use multiple workers for data loading
4. **Caching**: Cache preprocessed data if possible

## Docker Support

Optional Dockerfile for reproducible environments:

```dockerfile
FROM pytorch/pytorch:1.12.0-cuda11.3

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY minet/ ./minet/
RUN pip install -e ./minet

CMD ["python", "examples/complete_example.py"]
```

Build and run:
```bash
docker build -t minet1-0 .
docker run --gpus all minet1-0
```