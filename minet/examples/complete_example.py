"""
Complete example of using MINet1.0
This script demonstrates the full workflow from data loading to model training and evaluation.
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from pathlib import Path
import sys

# Add minet to path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Import MINet1.0 components
from minet.src.models import MINet1_0
from minet.src.data import MicrobialDataset, create_paired_data_loaders
from minet.src.utils import (
    get_optimizer,
    get_scheduler,
    set_random_seed,
    save_checkpoint,
    load_checkpoint
)
from minet.src.evaluation import evaluate_model, calculate_metrics, calculate_abundance_metrics


def create_synthetic_data(n_samples=1000, n_species=100, n_features=50):
    """Create synthetic microbiome data for demonstration"""
    np.random.seed(42)
    torch.manual_seed(42)

    # Create features (first n_species columns)
    features = np.random.randn(n_samples, n_species, 1)

    # Create abundance data (next n_species columns)
    abundance_data = np.random.exponential(scale=1.0, size=(n_samples, n_species))

    # Normalize abundance to relative abundance
    abundance_data = abundance_data / abundance_data.sum(axis=1, keepdims=True)

    # Create labels (binary classification task)
    labels = (np.sum(abundance_data[:, :10], axis=1) > 0.3).astype(float)

    # Create metadata
    metadata = {
        'sample_ids': [f'sample_{i}' for i in range(n_samples)],
        'species_names': [f'species_{i}' for i in range(n_species)]
    }

    return {
        'features': features,
        'abundance_data': abundance_data,
        'labels': labels,
        'metadata': metadata
    }


def main():
    print("MINet1.0 Complete Example")
    print("=" * 50)

    # 1. Create synthetic data
    print("\n1. Creating synthetic data...")
    data = create_synthetic_data(n_samples=1000, n_species=50)

    print(f"Features shape: {data['features'].shape}")
    print(f"Abundance data shape: {data['abundance_data'].shape}")
    print(f"Labels shape: {data['labels'].shape}")
    print(f"Positive samples: {np.sum(data['labels'])}/{len(data['labels'])}")

    # 2. Initialize model
    print("\n2. Initializing MINet1.0 model...")

    # Configuration
    config = {
        'model': {
            'hidden_dim': 64,
            'num_layers': 2,
            'dropout': 0.1,
            'use_mlp_abundance': True,
            'use_cooccurrence_attention': True,
            'use_learnable_beta': True
        },
        'training': {
            'batch_size': 32,
            'epochs': 10,
            'learning_rate': 0.001,
            'optimizer': 'adam',
            'scheduler': 'step',
            'scheduler_params': {
                'step_size': 3,
                'gamma': 0.5
            }
        }
    }

    # Create model
    model = MINet1_0(
        num_species=data['features'].shape[1],
        hidden_dim=config['model']['hidden_dim'],
        num_layers=config['model']['num_layers'],
        dropout=config['model']['dropout'],
        use_mlp_abundance=config['model']['use_mlp_abundance'],
        use_cooccurrence_attention=config['model']['use_cooccurrence_attention'],
        use_learnable_beta=config['model']['use_learnable_beta']
    )

    print(f"Model parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    # 3. Create data loaders
    print("\n3. Creating data loaders...")
    train_loader, val_loader, test_loader = create_paired_data_loaders(
        features=data['features'],
        abundance_data=data['abundance_data'],
        labels=data['labels'],
        batch_size=config['training']['batch_size'],
        train_split=0.7,
        val_split=0.15,
        test_split=0.15,
        random_seed=42
    )

    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    print(f"Test batches: {len(test_loader)}")

    # 4. Setup training
    print("\n4. Setting up training...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)

    # Optimizer and scheduler
    optimizer = get_optimizer(
        model.parameters(),
        optimizer_name=config['training']['optimizer'],
        lr=config['training']['learning_rate']
    )

    scheduler = get_scheduler(
        optimizer,
        scheduler_name=config['training']['scheduler'],
        **config['training']['scheduler_params']
    )

    # Loss function
    criterion = nn.BCEWithLogitsLoss()

    # 5. Training loop
    print("\n5. Starting training...")
    best_val_loss = float('inf')

    for epoch in range(config['training']['epochs']):
        # Training
        model.train()
        train_loss = 0.0

        for batch in train_loader:
            optimizer.zero_grad()

            # Move to device
            features = batch['features'].to(device)
            abundance_data = batch['abundance_data'].to(device)
            labels = batch['labels'].to(device)

            # Forward pass
            outputs = model(features, abundance_data)

            # Compute loss
            loss = criterion(outputs['final_output'].squeeze(), labels.float())

            # Backward pass
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        # Validation
        model.eval()
        val_loss = 0.0

        with torch.no_grad():
            for batch in val_loader:
                features = batch['features'].to(device)
                abundance_data = batch['abundance_data'].to(device)
                labels = batch['labels'].to(device)

                outputs = model(features, abundance_data)
                loss = criterion(outputs['final_output'].squeeze(), labels.float())

                val_loss += loss.item()

        # Update scheduler
        scheduler.step()

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), 'best_model.pth')

        print(f"Epoch {epoch+1}/{config['training']['epochs']} - "
              f"Train Loss: {train_loss/len(train_loader):.4f}, "
              f"Val Loss: {val_loss/len(val_loader):.4f}")

    # 6. Load best model and evaluate
    print("\n6. Evaluating best model...")
    model.load_state_dict(torch.load('best_model.pth'))
    model.eval()

    # Test evaluation
    test_metrics = evaluate_model(model, test_loader, device)

    print("\nTest Metrics:")
    for metric, value in test_metrics.items():
        if isinstance(value, (int, float)):
            print(f"{metric}: {value:.4f}")

    # 7. Analyze attention weights
    print("\n7. Analyzing attention weights...")
    model.eval()

    # Get attention weights from first batch
    with torch.no_grad():
        batch = next(iter(test_loader))
        features = batch['features'].to(device)
        abundance_data = batch['abundance_data'].to(device)

        outputs = model(features, abundance_data)
        attention_weights = outputs['attention_weights'].cpu().numpy()

        print(f"Attention weights shape: {attention_weights.shape}")
        print(f"Mean attention per sample: {attention_weights.mean(axis=1)}")
        print(f"Attention std per sample: {attention_weights.std(axis=1)}")

    # 8. Show learned beta
    beta = torch.sigmoid(model.beta).item()
    print(f"\n8. Learned balance (beta): {beta:.3f}")
    print("   (0 = pure transformer attention, 1 = pure co-occurrence bias)")

    print("\n" + "=" * 50)
    print("MINet1.0 example completed successfully!")
    print("Check 'best_model.pth' for the trained model.")


if __name__ == "__main__":
    main()