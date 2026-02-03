"""
MINet1.0 Demo Script
Demonstrates the core features of MINet1.0 in a simple interactive way.
"""

import sys
from pathlib import Path
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Add minet to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from minet.src.models import MINet1_0
from minet.src.data import MicrobialDataset, create_paired_data_loaders
from minet.src.utils import set_random_seed


def create_demo_data(n_samples=200, n_species=30):
    """Create demo microbiome data"""
    set_random_seed(42)

    # Generate features
    features = np.random.randn(n_samples, n_species, 1) * 0.5

    # Generate abundance data with some structure
    np.random.seed(42)
    abundance_data = np.random.exponential(scale=1.0, size=(n_samples, n_species))

    # Add some co-occurrence patterns
    # First 10 species tend to co-occur
    cooccurrence_mask = np.random.rand(n_samples, n_species) < 0.3
    cooccurrence_mask[:, :10] = True
    abundance_data[cooccurrence_mask] *= 2

    # Normalize to relative abundance
    abundance_data = abundance_data / abundance_data.sum(axis=1, keepdims=True)

    # Create binary labels based on abundance patterns
    labels = (np.sum(abundance_data[:, :10], axis=1) > 0.4).astype(float)

    return {
        'features': features,
        'abundance_data': abundance_data,
        'labels': labels,
        'species_names': [f'Species_{i}' for i in range(n_species)]
    }


def demo_model_setup():
    """Demonstrate model setup and configuration"""
    print("MINet1.0 Model Setup Demo")
    print("=" * 40)

    # Create model with all features enabled
    model = MINet1_0(
        num_species=30,
        hidden_dim=64,
        num_layers=2,
        dropout=0.1,
        use_mlp_abundance=True,
        use_cooccurrence_attention=True,
        use_learnable_beta=True
    )

    print(f"Model created with {sum(p.numel() for p in model.parameters() if p.requires_grad):,} parameters")
    print("✓ MLP-based abundance mapping enabled")
    print("✓ Co-occurrence attention enabled")
    print("✓ Learnable beta weighting enabled")

    return model


def demo_forward_pass(model, data):
    """Demonstrate forward pass"""
    print("\nForward Pass Demo")
    print("=" * 40)

    # Convert to tensors
    features = torch.FloatTensor(data['features'][:10])  # Use first 10 samples
    abundance_data = torch.FloatTensor(data['abundance_data'][:10])

    # Forward pass
    outputs = model(features, abundance_data)

    print("Output keys:", list(outputs.keys()))
    print(f"Final output shape: {outputs['final_output'].shape}")
    print(f"Species predictions shape: {outputs['species_predictions'].shape}")
    print(f"Attention weights shape: {outputs['attention_weights'].shape}")

    # Show some predictions
    print("\nSample predictions:")
    for i in range(3):
        pred = outputs['final_output'][i].sigmoid().item()
        label = data['labels'][i]
        attention_sum = outputs['attention_weights'][i].sum().item()
        print(f"Sample {i+1}: Pred={pred:.3f}, Label={label:.0f}, Att_Sum={attention_sum:.1f}")

    return outputs


def demo_attention_analysis(model, data):
    """Demonstrate attention analysis"""
    print("\nAttention Analysis Demo")
    print("=" * 40)

    # Get attention weights
    features = torch.FloatTensor(data['features'][:20])
    abundance_data = torch.FloatTensor(data['abundance_data'][:20])

    with torch.no_grad():
        outputs = model(features, abundance_data)
        attention_weights = outputs['attention_weights']

    # Analyze attention patterns
    mean_attention = attention_weights.mean(dim=0)
    std_attention = attention_weights.std(dim=0)

    print(f"Mean attention across species: {mean_attention.mean():.3f} ± {mean_attention.std():.3f}")
    print(f"Attention variability (std): {std_attention.mean():.3f}")

    # Show top 5 attended species
    top_species_idx = torch.argsort(mean_attention, descending=True)[:5]
    print("\nTop 5 most attended species:")
    for idx in top_species_idx:
        print(f"  {data['species_names'][idx]}: {mean_attention[idx]:.3f}")

    return attention_weights


def demo_beta_learning(model):
    """Demonstrate beta parameter learning"""
    print("\nBeta Learning Demo")
    print("=" * 40)

    # Show initial beta
    initial_beta = torch.sigmoid(model.beta).item()
    print(f"Initial beta (attention-bias balance): {initial_beta:.3f}")

    # Simulate gradient updates
    print("\nSimulating gradient updates...")
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    for i in range(10):
        # Create dummy loss
        dummy_loss = torch.randn(1) * 0.1
        optimizer.zero_grad()
        dummy_loss.backward()
        optimizer.step()

        if i % 5 == 0:
            current_beta = torch.sigmoid(model.beta).item()
            print(f"Step {i}: Beta = {current_beta:.3f}")

    final_beta = torch.sigmoid(model.beta).item()
    print(f"\nFinal beta: {final_beta:.3f}")
    print(f"Beta changed by: {final_beta - initial_beta:+.3f}")


def demo_abundance_mapping(model, data):
    """Demonstrate MLP abundance mapping"""
    print("\nMLP Abundance Mapping Demo")
    print("=" * 40)

    # Test with different abundance patterns
    test_abundance = torch.FloatTensor([
        [0.9] + [0.1/29] * 29,  # One dominant species
        [1/30] * 30,             # Uniform abundance
        [0.5] + [0.5/29] * 29,  # Two dominant species
    ])

    with torch.no_grad():
        abundance_encoding = model.abundance_mapper(test_abundance)

    print(f"Abundance encoding shape: {abundance_encoding.shape}")
    print(f"Encoding dimension: {abundance_encoding.shape[1]}")

    # Check if encoding captures abundance patterns
    print("\nEncoding norms by abundance pattern:")
    for i, pattern in enumerate(['One dominant', 'Uniform', 'Two dominant']):
        norm = abundance_encoding[i].norm().item()
        print(f"  {pattern}: {norm:.3f}")


def plot_attention_heatmap(attention_weights, species_names):
    """Plot attention heatmap"""
    plt.figure(figsize=(12, 8))

    # Take first 10 samples for visualization
    attention_subset = attention_weights[:10].numpy()

    sns.heatmap(attention_subset,
                xticklabels=species_names[:10],
                yticklabels=[f'Sample_{i+1}' for i in range(10)],
                cmap='viridis',
                cbar_kws={'label': 'Attention Weight'})

    plt.title('Co-occurrence Attention Weights')
    plt.xlabel('Species')
    plt.ylabel('Samples')
    plt.tight_layout()
    plt.savefig('demo_attention_heatmap.png', dpi=300, bbox_inches='tight')
    plt.close()

    print("Attention heatmap saved as 'demo_attention_heatmap.png'")


def main():
    """Main demo function"""
    print("🦠 MINet1.0: Multi-view Interaction Network Demo")
    print("=" * 60)

    # 1. Create demo data
    print("\n1. Creating demo microbiome data...")
    data = create_demo_data(n_samples=200, n_species=30)
    print(f"Created {len(data['features'])} samples with {data['features'].shape[1]} species")

    # 2. Setup model
    print("\n2. Setting up MINet1.0 model...")
    model = demo_model_setup()

    # 3. Forward pass
    print("\n3. Running forward pass...")
    outputs = demo_forward_pass(model, data)

    # 4. Attention analysis
    print("\n4. Analyzing attention patterns...")
    attention_weights = demo_attention_analysis(model, data)

    # 5. Beta learning
    print("\n5. Simulating parameter learning...")
    demo_beta_learning(model)

    # 6. Abundance mapping
    print("\n6. Testing abundance mapping...")
    demo_abundance_mapping(model, data)

    # 7. Visualization
    print("\n7. Creating visualization...")
    plot_attention_heatmap(attention_weights, data['species_names'])

    print("\n" + "=" * 60)
    print("✅ Demo completed successfully!")
    print("\nKey features demonstrated:")
    print("• MLP-based abundance mapping for position encoding")
    print("• Co-occurrence attention mechanism")
    print("• Learnable beta weighting")
    print("• Multi-view integration")
    print("• Interpretable attention patterns")

    print("\n📊 Check 'demo_attention_heatmap.png' for visualization!")


if __name__ == "__main__":
    main()