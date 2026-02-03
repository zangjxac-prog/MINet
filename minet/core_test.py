"""
Core test for MINet1.0
Minimal dependencies - only PyTorch
"""

import sys
from pathlib import Path

# Add minet to path
sys.path.insert(0, str(Path.cwd()))

try:
    import torch
    import torch.nn as nn
    print(f"[OK] PyTorch version: {torch.__version__}")
except ImportError:
    print("[FAIL] PyTorch not installed")
    sys.exit(1)

try:
    import numpy as np
    print(f"[OK] NumPy version: {np.__version__}")
except ImportError:
    print("[FAIL] NumPy not installed")
    sys.exit(1)

# Test only core model without evaluation imports
try:
    from src.models import MINet1_0, MLPAbundanceMapper, CoOccurrenceAttention
    print("[OK] Model classes imported successfully")
except Exception as e:
    print(f"[FAIL] Model import failed: {e}")
    sys.exit(1)

def test_mlp_abundance_mapper():
    """Test MLP abundance mapper"""
    print("\nTesting MLPAbundanceMapper...")
    mapper = MLPAbundanceMapper(input_dim=10, hidden_dim=20, output_dim=30)

    # Test forward pass
    x = torch.randn(5, 10)
    output = mapper(x)

    assert output.shape == (5, 30), f"Expected (5, 30), got {output.shape}"
    print("[OK] MLPAbundanceMapper test passed")

    # Test single sample
    x = torch.randn(10)
    output = mapper(x)
    assert output.shape == (30,), f"Expected (30,), got {output.shape}"
    print("[OK] Single sample test passed")


def test_cooccurrence_attention():
    """Test co-occurrence attention"""
    print("\nTesting CoOccurrenceAttention...")
    attention = CoOccurrenceAttention(num_species=10, hidden_dim=20)

    # Test forward pass
    x = torch.randn(5, 10, 20)
    output, weights = attention(x)

    assert output.shape == (5, 20), f"Expected (5, 20), got {output.shape}"
    assert weights.shape == (5, 10), f"Expected (5, 10), got {weights.shape}"

    # Check normalization
    weight_sums = weights.sum(dim=1)
    assert torch.allclose(weight_sums, torch.ones(5), atol=1e-4), "Weights don't sum to 1"
    print("[OK] CoOccurrenceAttention test passed")


def test_minet_model():
    """Test MINet1.0 model"""
    print("\nTesting MINet1.0 model...")

    # Test with all features
    model = MINet1_0(
        num_species=10,
        hidden_dim=16,
        num_layers=1,
        use_mlp_abundance=True,
        use_cooccurrence_attention=True,
        use_learnable_beta=True
    )

    # Test forward pass
    features = torch.randn(4, 10, 1)
    abundance = torch.randn(4, 10)
    outputs = model(features, abundance)

    # Check outputs
    assert 'final_output' in outputs
    assert 'species_predictions' in outputs
    assert 'transformer_output' in outputs
    assert 'attention_output' in outputs
    assert 'attention_weights' in outputs
    assert 'combined_output' in outputs
    assert 'abundance_encoding' in outputs

    assert outputs['final_output'].shape == (4, 1)
    assert outputs['species_predictions'].shape == (4, 10)
    assert outputs['attention_weights'].shape == (4, 10)
    print("[OK] Full model test passed")

    # Test without abundance
    outputs = model(features)
    assert 'abundance_encoding' not in outputs
    assert 'attention_output' in outputs
    print("[OK] Model without abundance test passed")

    # Test without co-occurrence
    model_no_co = MINet1_0(
        num_species=10,
        hidden_dim=16,
        use_cooccurrence_attention=False
    )
    outputs = model_no_co(features)
    assert 'attention_output' not in outputs
    print("[OK] Model without co-occurrence test passed")


def test_beta_learning():
    """Test beta parameter learning"""
    print("\nTesting beta parameter learning...")
    model = MINet1_0(num_species=10, hidden_dim=16)

    # Check beta is learnable
    beta_initial = torch.sigmoid(model.beta).item()
    print(f"Initial beta: {beta_initial:.3f}")

    # Simulate gradient updates
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    dummy_loss = torch.randn(1) * 0.1

    for _ in range(5):
        optimizer.zero_grad()
        dummy_loss.backward()
        optimizer.step()

    beta_final = torch.sigmoid(model.beta).item()
    print(f"Final beta: {beta_final:.3f}")
    assert abs(beta_final - beta_initial) > 0.01, "Beta should change after optimization"
    print("[OK] Beta learning test passed")


def test_parameter_count():
    """Test model parameter counting"""
    print("\nTesting model parameter counting...")
    model = MINet1_0(num_species=20, hidden_dim=32)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print("[OK] Parameter counting test passed")


def main():
    """Run all tests"""
    print("MINet1.0 Core Test")
    print("=" * 50)

    test_mlp_abundance_mapper()
    test_cooccurrence_attention()
    test_minet_model()
    test_beta_learning()
    test_parameter_count()

    print("\n" + "=" * 50)
    print("[SUCCESS] All tests passed!")
    print("\nMINet1.0 core functionality verified.")
    print("Ready for training and deployment.")


if __name__ == "__main__":
    main()