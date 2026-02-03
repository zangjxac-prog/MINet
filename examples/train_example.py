"""
Example script for training MINet1.0
"""

import torch
import yaml
from pathlib import Path

# Add project to path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "minet"))

# Import required modules
from models import MINet1_0
from data import load_microbial_data, create_data_loaders
from utils import get_optimizer, get_scheduler, set_random_seed
from evaluation import evaluate_model
import torch.nn as nn
import torch.optim as optim


def main():
    # Configuration
    config_path = "minet/configs/default_config.yaml"
    
    # Load configuration
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    
    # Set random seed
    set_random_seed(config.get("random_seed", 42))
    
    # Device
    device = torch.device(config.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Using device: {device}")
    
    # Load data
    print("Loading data...")
    data_dict, info_dict = load_microbial_data(
        file_path=config["data"]["file_path"],
        feature_columns=config["data"].get("feature_columns"),
        abundance_column=config["data"].get("abundance_column"),
        label_column=config["data"].get("label_column"),
        normalize_features=config["data"].get("normalize_features", True),
        normalize_abundance=config["data"].get("normalize_abundance", True)
    )
    
    print(f"Loaded data: {info_dict['num_samples']} samples, {info_dict['num_features']} features")
    
    # Create data loaders
    train_loader, val_loader, test_loader = create_data_loaders(
        data_dict,
        batch_size=config["training"]["batch_size"],
        train_split=config["data"]["train_split"],
        val_split=config["data"]["val_split"],
        test_split=config["data"]["test_split"]
    )
    
    # Initialize model
    model = MINet1_0(
        num_species=info_dict["num_features"],
        hidden_dim=config["model"]["hidden_dim"],
        num_layers=config["model"]["num_layers"],
        dropout=config["model"]["dropout"],
        use_mlp_abundance=config["model"]["use_mlp_abundance"],
        use_cooccurrence_attention=config["model"]["use_cooccurrence_attention"],
        use_learnable_beta=config["model"]["use_learnable_beta"]
    ).to(device)
    
    # Print model info
    print(f"Model parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    # Optimizer and scheduler
    optimizer = get_optimizer(
        model.parameters(),
        optimizer_name=config["training"]["optimizer"],
        lr=config["training"]["learning_rate"]
    )
    
    scheduler = get_scheduler(
        optimizer,
        scheduler_name=config["training"]["scheduler"],
        **config["training"].get("scheduler_params", {})
    )
    
    # Loss function
    criterion = nn.BCEWithLogitsLoss() if info_dict["label_column"] else nn.MSELoss()
    
    # Training loop
    print("Starting training...")
    best_val_loss = float("inf")
    
    for epoch in range(config["training"]["epochs"]):
        # Training
        model.train()
        train_loss = 0.0
        
        for batch in train_loader:
            optimizer.zero_grad()
            
            features = batch["features"].to(device)
            labels = batch["labels"].to(device) if "labels" in batch else None
            
            # Forward pass
            outputs = model(features, batch.get("abundance_data"))
            
            # Compute loss
            if labels is not None:
                loss = criterion(outputs["final_output"].squeeze(), labels.float())
            else:
                # Use species predictions as loss
                loss = criterion(outputs["species_predictions"], features.squeeze())
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        # Validation
        model.eval()
        val_loss = 0.0
        
        with torch.no_grad():
            for batch in val_loader:
                features = batch["features"].to(device)
                labels = batch["labels"].to(device) if "labels" in batch else None
                
                outputs = model(features, batch.get("abundance_data"))
                
                if labels is not None:
                    loss = criterion(outputs["final_output"].squeeze(), labels.float())
                else:
                    loss = criterion(outputs["species_predictions"], features.squeeze())
                
                val_loss += loss.item()
        
        # Update scheduler
        if config["training"]["scheduler"] == "plateau":
            scheduler.step(val_loss)
        else:
            scheduler.step()
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), config["training"]["save_path"])
        
        # Print progress
        print(f"Epoch {epoch+1}/{config['training']['epochs']} - Train Loss: {train_loss/len(train_loader):.4f}, Val Loss: {val_loss/len(val_loader):.4f}")
    
    # Load best model and evaluate
    print("\nEvaluating on test set...")
    model.load_state_dict(torch.load(config["training"]["save_path"]))
    test_metrics = evaluate_model(model, test_loader, device)
    
    print("\nTest Metrics:")
    for metric, value in test_metrics.items():
        if isinstance(value, (int, float)):
            print(f"{metric}: {value:.4f}")
    
    print("Training complete!")


if __name__ == "__main__":
    main()
