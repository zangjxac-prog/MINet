"""
Test suite for MINet1.0 model
"""

import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "minet"))

from models import MINet1_0, MLPAbundanceMapper, CoOccurrenceAttention


def test_mlp_abundance_mapper():
    """Test MLP Abundance Mapper"""
    print("Testing MLP Abundance Mapper...")
    
    num_species = 50
    hidden_dim = 64
    output_dim = 32
    batch_size = 16
    
    mapper = MLPAbundanceMapper(num_species, hidden_dim, output_dim)
    
    # Test with batch data
    abundance_data = torch.rand(batch_size, num_species)
    encoding = mapper(abundance_data)
    
    print(f"  Input shape: {abundance_data.shape}")
    print(f"  Output shape: {encoding.shape}")
    
    assert encoding.shape == (batch_size, output_dim), f"Expected ({batch_size}, {output_dim}), got {encoding.shape}"
    
    # Test with single sample
    single_abundance = torch.rand(num_species)
    single_encoding = mapper(single_abundance)
    print(f"  Single sample output shape: {single_encoding.shape}")
    assert single_encoding.shape == (output_dim,), f"Expected ({output_dim},), got {single_encoding.shape}"
    
    print("  MLP Abundance Mapper test passed!")


def test_cooccurrence_attention():
    """Test Co-occurrence Attention"""
    print("Testing Co-occurrence Attention...")
    
    num_species = 50
    hidden_dim = 64
    batch_size = 16
    
    attention = CoOccurrenceAttention(num_species, hidden_dim)
    
    # Test forward pass
    species_features = torch.randn(batch_size, num_species, hidden_dim)
    output, weights = attention(species_features)
    
    print(f"  Input shape: {species_features.shape}")
    print(f"  Attention output shape: {output.shape}")
    print(f"  Attention weights shape: {weights.shape}")
    
    assert output.shape == (batch_size, hidden_dim), f"Expected ({batch_size}, {hidden_dim}), got {output.shape}"
    assert weights.shape == (batch_size, num_species), f"Expected ({batch_size}, {num_species}), got {weights.shape}"
    
    # Check weights sum to 1
    weights_sum = weights.sum(dim=-1)
    assert torch.allclose(weights_sum, torch.ones(batch_size), atol=1e-5), "Attention weights don't sum to 1"
    
    print("  Co-occurrence Attention test passed!")


def test_minet_model():
    """Test MINet1.0 model"""
    print("Testing MINet1.0 model...")
    
    config = {
        "num_species": 100,
        "hidden_dim": 128,
        "num_layers": 3,
        "dropout": 0.1,
        "use_mlp_abundance": True,
        "use_cooccurrence_attention": True,
        "use_learnable_beta": True
    }
    
    model = MINet1_0(**config)
    
    # Test with batch data
    batch_size = 32
    features = torch.randn(batch_size, config["num_species"], 1)
    abundance_data = torch.rand(batch_size, config["num_species"])
    
    print(f"  Input features shape: {features.shape}")
    print(f"  Input abundance shape: {abundance_data.shape}")
    
    # Forward pass
    with torch.no_grad():
        outputs = model(features, abundance_data)
    
    # Check outputs
    expected_outputs = [
        'final_output', 'species_predictions', 'transformer_output',
        'attention_output', 'attention_weights', 'combined_output',
        'abundance_encoding'
    ]
    
    for key in expected_outputs:
        assert key in outputs, f"Missing output key: {key}"
    
    # Check shapes
    assert outputs["final_output"].shape == (batch_size, 1), f"Wrong final_output shape: {outputs['final_output'].shape}"
    assert outputs["species_predictions"].shape == (batch_size, config["num_species"]), f"Wrong species_predictions shape: {outputs['species_predictions'].shape}"
    assert outputs["attention_output"].shape == (batch_size, config["hidden_dim"]), f"Wrong attention_output shape: {outputs['attention_output'].shape}"
    assert outputs["attention_weights"].shape == (batch_size, config["num_species"]), f"Wrong attention_weights shape: {outputs['attention_weights'].shape}"
    
    print(f"  Model parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print("  MINet1.0 model test passed!")


def test_model_variations():
    """Test different model configurations"""
    print("Testing model variations...")
    
    # Test without MLP abundance
    model1 = MINet1_0(
        num_species=50,
        hidden_dim=64,
        use_mlp_abundance=False,
        use_cooccurrence_attention=True,
        use_learnable_beta=True
    )
    
    features = torch.randn(16, 50, 1)
    abundance = torch.rand(16, 50)
    
    with torch.no_grad():
        outputs1 = model1(features, abundance)
    assert "final_output" in outputs1
    print("  Model without MLP abundance passed!")
    
    # Test without co-occurrence attention
    model2 = MINet1_0(
        num_species=50,
        hidden_dim=64,
        use_mlp_abundance=True,
        use_cooccurrence_attention=False,
        use_learnable_beta=True
    )
    
    with torch.no_grad():
        outputs2 = model2(features, abundance)
    assert "final_output" in outputs2
    assert "attention_output" not in outputs2
    print("  Model without co-occurrence attention passed!")
    
    # Test without learnable beta
    model3 = MINet1_0(
        num_species=50,
        hidden_dim=64,
        use_mlp_abundance=True,
        use_cooccurrence_attention=True,
        use_learnable_beta=False
    )
    
    with torch.no_grad():
        outputs3 = model3(features, abundance)
    assert "final_output" in outputs3
    print("  Model without learnable beta passed!")
    
    print("  Model variations test passed!")


def test_gradient_flow():
    """Test gradient flow through the model"""
    print("Testing gradient flow...")
    
    model = MINet1_0(
        num_species=50,
        hidden_dim=64,
        num_layers=2,
        use_mlp_abundance=True,
        use_cooccurrence_attention=True,
        use_learnable_beta=True
    )
    
    features = torch.randn(8, 50, 1, requires_grad=True)
    abundance = torch.rand(8, 50, requires_grad=True)
    
    # Forward pass
    outputs = model(features, abundance)
    
    # Compute loss
    loss = outputs["final_output"].mean()
    
    # Backward pass
    loss.backward()
    
    # Check gradients
    assert features.grad is not None, "Features gradient is None"
    assert abundance.grad is not None, "Abundance gradient is None"
    assert features.grad.abs().sum() > 0, "Features gradient is zero"
    assert abundance.grad.abs().sum() > 0, "Abundance gradient is zero"
    
    # Check model gradients
    model_grads = [p.grad.abs().sum() for p in model.parameters() if p.grad is not None]
    assert len(model_grads) > 0, "No model gradients"
    assert all(g > 0 for g in model_grads), "Some model gradients are zero"
    
    print(f"  Features gradient norm: {features.grad.norm().item():.6f}")
    print(f"  Abundance gradient norm: {abundance.grad.norm().item():.6f}")
    print("  Gradient flow test passed!")


def run_all_tests():
    """Run all tests"""
    print("\n" + "="*50)
    print("MINet1.0 Model Test Suite")
    print("="*50 + "\n")
    
    try:
        test_mlp_abundance_mapper()
        print()
        test_cooccurrence_attention()
        print()
        test_minet_model()
        print()
        test_model_variations()
        print()
        test_gradient_flow()
        
        print("\n" + "="*50)
        print("All tests passed successfully!")
        print("="*50 + "\n")
        
    except AssertionError as e:
        print(f"\nTest failed: {e}")
        raise
    except Exception as e:
        print(f"\nUnexpected error: {e}")
        raise


if __name__ == "__main__":
    run_all_tests()
