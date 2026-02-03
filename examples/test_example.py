"""
Example script for testing MINet1.0 model
"""

import torch
import numpy as np
from pathlib import Path

# Add project to path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "minet"))

from models import MINet1_0


def test_model_with_dummy_data():
    """Test MINet1.0 model with dummy data"""
    print("Testing MINet1.0 model with dummy data...")
    
    # Model configuration
    config = {
        "num_species": 100,
        "hidden_dim": 128,
        "num_layers": 3,
        "dropout": 0.1,
        "use_mlp_abundance": True,
        "use_cooccurrence_attention": True,
        "use_learnable_beta": True
    }
    
    # Create model
    model = MINet1_0(**config)
    
    # Create dummy data
    batch_size = 32
    num_species = config["num_species"]
    
    features = torch.randn(batch_size, num_species, 1)
    abundance_data = torch.rand(batch_size, num_species)
    
    print(f"Input shapes: features={features.shape}, abundance={abundance_data.shape}")
    
    # Forward pass
    with torch.no_grad():
        outputs = model(features, abundance_data)
    
    # Check outputs
    print("\nOutput keys:", list(outputs.keys()))
    print("\nOutput shapes:")
    for key, value in outputs.items():
        if isinstance(value, torch.Tensor):
            print(f"  {key}: {value.shape}")
    
    # Verify shapes
    assert outputs["final_output"].shape == (batch_size, 1), "Wrong final_output shape"
    assert outputs["species_predictions"].shape == (batch_size, num_species), "Wrong species_predictions shape"
    assert outputs["attention_output"].shape == (batch_size, config["hidden_dim"]), "Wrong attention_output shape"
    assert outputs["attention_weights"].shape == (batch_size, num_species), "Wrong attention_weights shape"
    
    print("\nAll tests passed!")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")


def test_abundance_mapper():
    """Test MLP abundance mapper"""
    print("\nTesting MLP Abundance Mapper...")
    
    from models import MLPAbundanceMapper
    
    num_species = 50
    hidden_dim = 64
    output_dim = 32
    
    mapper = MLPAbundanceMapper(num_species, hidden_dim, output_dim)
    
    # Test with batch data
    batch_size = 16
    abundance_data = torch.rand(batch_size, num_species)
    
    encoding = mapper(abundance_data)
    
    print(f"Input shape: {abundance_data.shape}")
    print(f"Output shape: {encoding.shape}")
    assert encoding.shape == (batch_size, output_dim), "Wrong encoding shape"
    
    print("MLP Abundance Mapper test passed!")


def test_cooccurrence_attention():
    """Test co-occurrence attention"""
    print("\nTesting Co-Occurrence Attention...")
    
    from models import CoOccurrenceAttention
    
    num_species = 50
    hidden_dim = 64
    
    attention = CoOccurrenceAttention(num_species, hidden_dim)
    
    # Test with batch data
    batch_size = 16
    species_features = torch.randn(batch_size, num_species, hidden_dim)
    
    output, weights = attention(species_features)
    
    print(f"Input shape: {species_features.shape}")
    print(f"Attention output shape: {output.shape}")
    print(f"Attention weights shape: {weights.shape}")
    
    assert output.shape == (batch_size, hidden_dim), "Wrong attention output shape"
    assert weights.shape == (batch_size, num_species), "Wrong attention weights shape"
    
    # Check weights sum to 1
    weights_sum = weights.sum(dim=-1)
    assert torch.allclose(weights_sum, torch.ones(batch_size), atol=1e-5), "Attention weights don't sum to 1"
    
    print("Co-Occurrence Attention test passed!")


if __name__ == "__main__":
    test_model_with_dummy_data()
    test_abundance_mapper()
    test_cooccurrence_attention()
    print("\nAll tests completed successfully!")
