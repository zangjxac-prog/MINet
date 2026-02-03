"""
Example script for making predictions with trained MINet1.0
"""

import torch
import numpy as np
import pandas as pd
from pathlib import Path
import sys

# Add project to path
sys.path.insert(0, str(Path(__file__).parent.parent / "minet"))

from models import MINet1_0
from utils import load_config
import matplotlib.pyplot as plt
import seaborn as sns


def create_prediction_data():
    """Create prediction data for demonstration"""
    np.random.seed(42)
    num_samples = 50
    num_species = 20
    
    # Create test data
    features = np.random.poisson(lam=5.0, size=(num_samples, num_species))
    abundance = np.random.exponential(scale=1.0, size=(num_samples, num_species))
    
    # Create metadata
    metadata = {
        "sample_id": [f"test_sample_{i}" for i in range(num_samples)],
        "batch": ["batch_test"] * num_species,
        "group": ["prediction_group"] * num_species
    }
    
    return features, abundance, metadata


def load_trained_model(config_path, model_path):
    """Load trained model"""
    # Load configuration
    config = load_config(config_path)
    
    # Create model
    model = MINet1_0(
        num_species=config["data"]["num_features"],
        hidden_dim=config["model"]["hidden_dim"],
        num_layers=config["model"]["num_layers"],
        dropout=config["model"]["dropout"],
        use_mlp_abundance=config["model"]["use_mlp_abundance"],
        use_cooccurrence_attention=config["model"]["use_cooccurrence_attention"],
        use_learnable_beta=config["model"]["use_learnable_beta"]
    )
    
    # Load weights
    model.load_state_dict(torch.load(model_path))
    model.eval()
    
    return model


def make_predictions(model, features, abundance_data):
    """Make predictions with the model"""
    device = next(model.parameters()).device
    
    # Prepare inputs
    features_tensor = torch.FloatTensor(features).unsqueeze(2).to(device)
    abundance_tensor = torch.FloatTensor(abundance_data).to(device)
    
    # Make predictions
    with torch.no_grad():
        outputs = model(features_tensor, abundance_tensor)
    
    # Extract predictions
    final_predictions = outputs["final_output"].cpu().numpy()
    species_predictions = outputs["species_predictions"].cpu().numpy()
    attention_weights = outputs["attention_weights"].cpu().numpy()
    
    return {
        "final_predictions": final_predictions,
        "species_predictions": species_predictions,
        "attention_weights": attention_weights,
        "outputs": outputs
    }


def analyze_predictions(predictions):
    """Analyze prediction results"""
    print("\nPrediction Analysis:")
    print("=" * 50)
    
    # Final predictions
    final_preds = predictions["final_predictions"]
    print(f"Final predictions - Mean: {np.mean(final_preds):.4f}, Std: {np.std(final_preds):.4f}")
    print(f"Min: {np.min(final_preds):.4f}, Max: {np.max(final_preds):.4f}")
    
    # Species predictions
    species_preds = predictions["species_predictions"]
    print(f"\nSpecies predictions shape: {species_preds.shape}")
    print(f"Mean per species: {np.mean(species_preds, axis=0)[:5]}...")  # First 5 species
    
    # Attention weights
    attention_weights = predictions["attention_weights"]
    print(f"\nAttention weights - Mean: {np.mean(attention_weights):.4f}, Std: {np.std(attention_weights):.4f}")
    print(f"Max attention weight: {np.max(attention_weights):.4f}")
    
    # Top attention weights per sample
    top_attentions = np.max(attention_weights, axis=1)
    print(f"\nTop attention weights per sample: {top_attentions[:5]}...")  # First 5 samples


def save_predictions(predictions, output_file="predictions.csv"):
    """Save predictions to CSV"""
    # Create DataFrame
    num_samples = predictions["final_predictions"].shape[0]
    
    # Final predictions
    df = pd.DataFrame({
        "sample_id": [f"sample_{i}" for i in range(num_samples)],
        "final_prediction": predictions["final_predictions"].flatten()
    })
    
    # Species predictions
    for i in range(predictions["species_predictions"].shape[1]):
        df[f"species_{i}_prediction"] = predictions["species_predictions"][:, i]
    
    # Top attention weights
    df["top_attention_weight"] = np.max(predictions["attention_weights"], axis=1)
    
    # Save to CSV
    df.to_csv(output_file, index=False)
    print(f"\nPredictions saved to {output_file}")
    
    return df


def visualize_predictions(predictions, save_dir="plots"):
    """Create visualizations"""
    import os
    os.makedirs(save_dir, exist_ok=True)
    
    # 1. Final predictions histogram
    plt.figure(figsize=(10, 6))
    plt.hist(predictions["final_predictions"], bins=30, alpha=0.7, edgecolor='black')
    plt.xlabel("Final Prediction")
    plt.ylabel("Frequency")
    plt.title("Distribution of Final Predictions")
    plt.grid(True, alpha=0.3)
    plt.savefig(f"{save_dir}/final_predictions_distribution.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Attention weights heatmap
    plt.figure(figsize=(12, 8))
    sns.heatmap(predictions["attention_weights"].T, cmap="viridis", cbar=True)
    plt.xlabel("Sample")
    plt.ylabel("Species")
    plt.title("Attention Weights Heatmap")
    plt.savefig(f"{save_dir}/attention_weights_heatmap.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. Species predictions vs final predictions
    plt.figure(figsize=(10, 6))
    plt.scatter(predictions["final_predictions"], 
               np.mean(predictions["species_predictions"], axis=1),
               alpha=0.7)
    plt.xlabel("Final Prediction")
    plt.ylabel("Mean Species Prediction")
    plt.title("Final vs Mean Species Predictions")
    plt.grid(True, alpha=0.3)
    plt.savefig(f"{save_dir}/predictions_scatter.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\nVisualizations saved to {save_dir}/")


def main():
    """Main prediction example"""
    print("MINet1.0 Prediction Example")
    print("=" * 50)
    
    # Configuration
    config_path = "minet/configs/default_config.yaml"
    
    # Create prediction data
    print("\nCreating prediction data...")
    features, abundance, metadata = create_prediction_data()
    print(f"Features shape: {features.shape}")
    print(f"Abundance shape: {abundance.shape}")
    
    # Note: In a real scenario, you would load a trained model here
    print("\nNote: This example shows how to use the prediction pipeline.")
    print("In practice, you would load a trained model with:")
    print("  model = load_trained_model(config_path, 'path/to/trained_model.pth')")
    
    # For demonstration, create a model and make random predictions
    print("\nCreating demo model...")
    model = MINet1_0(
        num_species=features.shape[1],
        hidden_dim=64,
        num_layers=2,
        dropout=0.1
    )
    
    # Make predictions
    print("\nMaking predictions...")
    predictions = make_predictions(model, features, abundance)
    
    # Analyze predictions
    analyze_predictions(predictions)
    
    # Save predictions
    predictions_df = save_predictions(predictions)
    
    # Visualize
    print("\nCreating visualizations...")
    visualize_predictions(predictions)
    
    print("\nPrediction example completed!")


if __name__ == "__main__":
    main()
