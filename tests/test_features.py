import torch
import numpy as np
from pathlib import Path

# Add src to path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from utils.minet_features import MINetEnhancedFeatures

def test_minet_features():
    """Test MINet1.0 feature enhancements"""
    # Create dummy data
    batch_size = 16
    num_species = 50
    hidden_dim = 64
    feature_dim = 32
    
    # Create feature processor
    processor = MINetEnhancedFeatures(hidden_dim=hidden_dim)
    
    # Create dummy input
    features = torch.randn(batch_size, num_species, feature_dim)
    abundance_data = torch.rand(batch_size, num_species)
    metadata = {"batch": ["batch1"] * batch_size}
    
    # Process features
    outputs = processor.forward(features, abundance_data, metadata)
    
    # Check outputs
    assert "position_encoding" in outputs, "position_encoding missing"
    assert "cooccurrence_matrix" in outputs, "cooccurrence_matrix missing"
    assert "attended_features" in outputs, "attended_features missing"
    assert "attention_weights" in outputs, "attention_weights missing"
    
    # Check shapes
    assert outputs["position_encoding"].shape == (batch_size, hidden_dim)
    assert outputs["cooccurrence_matrix"].shape == (num_species, num_species)
    assert outputs["attended_features"].shape == (batch_size, hidden_dim)
    assert outputs["attention_weights"].shape == (batch_size, num_species)
    
    print("✅ All feature tests passed!")
    print(f"Feature output shapes:")
    for key, value in outputs.items():
        print(f"  {key}: {tuple(value.shape)}")

if __name__ == "__main__":
    test_minet_features()
