"""
Example script for data preprocessing
"""

import pandas as pd
import numpy as np
from pathlib import Path
import sys

# Add project to path
sys.path.insert(0, str(Path(__file__).parent.parent / "minet"))

from data import load_microbial_data, preprocess_abundance, create_data_loaders


def create_sample_data(output_file="sample_microbial_data.csv"):
    """Create sample microbial data for demonstration"""
    print("Creating sample microbial data...")
    
    # Create synthetic data
    np.random.seed(42)
    num_samples = 100
    num_species = 20
    
    # Generate species abundances
    abundance_data = np.random.exponential(scale=1.0, size=(num_samples, num_species))
    
    # Generate features (could be gene counts, OTU counts, etc.)
    feature_data = np.random.poisson(lam=abundance_data)
    
    # Generate metadata
    batch = np.random.choice(["batch1", "batch2", "batch3"], size=num_samples)
    group = np.random.choice(["control", "treatment"], size=num_samples)
    
    # Create DataFrame
    df = pd.DataFrame({
        # Sample IDs
        "sample_id": [f"sample_{i}" for i in range(num_samples)],
        
        # Metadata
        "batch": batch,
        "group": group,
        
        # Abundance data
        **{f"species_{i}": abundance_data[:, i] for i in range(num_species)},
        
        # Feature data
        **{f"feature_{i}": feature_data[:, i] for i in range(num_species)},
        
        # Labels (binary classification)
        "label": np.random.randint(0, 2, size=num_samples)
    })
    
    # Save to CSV
    df.to_csv(output_file, index=False)
    print(f"Sample data saved to {output_file}")
    
    return df


def preprocess_data_example():
    """Example of data preprocessing"""
    print("\nData Preprocessing Example")
    print("=" * 40)
    
    # Create sample data
    sample_data = create_sample_data()
    
    # Load data
    data_dict, info_dict = load_microbial_data(
        file_path="sample_microbial_data.csv",
        feature_columns=[f"feature_{i}" for i in range(20)],
        abundance_column="species_0",  # Use one species as abundance reference
        label_column="label",
        normalize_features=True,
        normalize_abundance=True
    )
    
    print(f"\nData Info:")
    print(f"  Number of samples: {info_dict['num_samples']}")
    print(f"  Number of features: {info_dict['num_features']}")
    print(f"  Feature columns: {info_dict['feature_columns'][:5]}...")  # Show first 5
    print(f"  Label column: {info_dict['label_column']}")
    
    # Preprocess abundance data with different methods
    print("\nAbundance Preprocessing Methods:")
    
    # Original data
    original_abundance = data_dict["abundance_data"]
    
    # Log transform
    log_abundance = preprocess_abundance(original_abundance, method="log_transform")
    print(f"  Log transform - Original mean: {np.mean(original_abundance):.4f}, Transformed mean: {np.mean(log_abundance):.4f}")
    
    # Z-score
    z_abundance = preprocess_abundance(original_abundance, method="z_score")
    print(f"  Z-score - Mean: {np.mean(z_abundance):.4f}, Std: {np.std(z_abundance):.4f}")
    
    # Min-Max
    mm_abundance = preprocess_abundance(original_abundance, method="minmax")
    print(f"  Min-Max - Min: {np.min(mm_abundance):.4f}, Max: {np.max(mm_abundance):.4f}")
    
    # CLR
    clr_abundance = preprocess_abundance(original_abundance, method="clr")
    print(f"  CLR - Mean: {np.mean(clr_abundance):.4f}, Std: {np.std(clr_abundance):.4f}")
    
    # Create data loaders
    print("\nCreating Data Loaders:")
    train_loader, val_loader, test_loader = create_data_loaders(
        data_dict,
        batch_size=16,
        train_split=0.7,
        val_split=0.15,
        test_split=0.15
    )
    
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Validation batches: {len(val_loader)}")
    print(f"  Test batches: {len(test_loader)}")
    
    # Check a batch
    print("\nExample batch:")
    batch = next(iter(train_loader))
    print(f"  Features shape: {batch['features'].shape}")
    print(f"  Labels shape: {batch['labels'].shape}")


if __name__ == "__main__":
    preprocess_data_example()
