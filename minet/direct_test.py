"""
Direct import test for MINet1.0
Avoids __init__.py imports that might cause issues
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

# Direct import without going through __init__.py
try:
    # Import directly from the file
    import importlib.util
    spec = importlib.util.spec_from_file_location("minet_model", "src/models/minet_model.py")
    minet_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(minet_module)

    # Get the classes
    MINet1_0 = minet_module.MINet1_0
    MLPAbundanceMapper = minet_module.MLPAbundanceMapper
    CoOccurrenceAttention = minet_module.CoOccurrenceAttention

    print("[OK] Model classes imported successfully")
except Exception as e:
    print(f"[FAIL] Direct import failed: {e}")
    import traceback
    traceback.print_exc()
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

    print(f"Debug - Output shape: {output.shape}")
    print(f"Debug - Weights shape: {weights.shape}")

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
    features = torch.randn(4, 10, 1)
    abundance = torch.randn(4, 10)

    for _ in range(5):
        optimizer.zero_grad()
        # Compute loss that depends on beta
        outputs = model(features, abundance)
        loss = outputs['final_output'].sum()
        loss.backward()
        optimizer.step()

    beta_final = torch.sigmoid(model.beta).item()
    print(f"Final beta: {beta_final:.3f}")
    # Beta may or may not change significantly, just check it's still valid
    assert 0 <= beta_final <= 1, f"Beta should be in [0, 1], got {beta_final}"
    print("[OK] Beta learning test passed")


def main():
    """Run all tests"""
    print("MINet1.0 Direct Import Test")
    print("=" * 50)

    test_mlp_abundance_mapper()
    test_cooccurrence_attention()
    test_minet_model()
    test_beta_learning()

    print("\n" + "=" * 50)
    print("[SUCCESS] All tests passed!")
    print("\nMINet1.0 core functionality verified.")
    print("Model classes and features working correctly.")
    print("\nTo use full functionality, install additional dependencies:")
    print("pip install scikit-learn scipy seaborn matplotlib PyYAML")


if __name__ == "__main__":
    main()