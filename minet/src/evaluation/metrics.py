import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
import torch
import torch.nn.functional as F

def calculate_metrics(y_true, y_pred, y_prob=None):
    """Calculate various classification metrics"""
    metrics = {}
    
    # Basic metrics
    metrics["accuracy"] = accuracy_score(y_true, y_pred)
    metrics["precision"] = precision_score(y_true, y_pred, average="weighted")
    metrics["recall"] = recall_score(y_true, y_pred, average="weighted")
    metrics["f1"] = f1_score(y_true, y_pred, average="weighted")
    
    # ROC AUC (if probabilities available)
    if y_prob is not None:
        if len(np.unique(y_true)) == 2:
            metrics["roc_auc"] = roc_auc_score(y_true, y_prob[:, 1])
        else:
            metrics["roc_auc"] = roc_auc_score(y_true, y_prob, multi_class="ovr")
    
    # Confusion matrix
    metrics["confusion_matrix"] = confusion_matrix(y_true, y_pred)
    
    return metrics

def calculate_abundance_metrics(true_abundance, pred_abundance):
    """Calculate abundance-specific metrics"""
    metrics = {}
    
    # Continuous metrics
    metrics["mse"] = np.mean((true_abundance - pred_abundance) ** 2)
    metrics["mae"] = np.mean(np.abs(true_abundance - pred_abundance))
    metrics["r2"] = np.corrcoef(true_abundance, pred_abundance)[0, 1] ** 2
    
    # Relative abundance metrics
    true_rel = true_abundance / np.sum(true_abundance, axis=1, keepdims=True)
    pred_rel = pred_abundance / np.sum(pred_abundance, axis=1, keepdims=True)
    metrics["rel_mae"] = np.mean(np.abs(true_rel - pred_rel))
    
    return metrics

def evaluate_model(model, dataloader, device, return_predictions=False):
    """Evaluate model on dataset"""
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for batch in dataloader:
            features = batch["features"].to(device)
            labels = batch["labels"].to(device) if "labels" in batch else None
            
            # Forward pass
            outputs = model(features)
            predictions = outputs["final_output"]
            
            # Convert to numpy
            preds = predictions.cpu().numpy()
            if labels is not None:
                labels = labels.cpu().numpy()
            
            all_preds.append(preds)
            if labels is not None:
                all_labels.append(labels)
            if "species_predictions" in outputs:
                probs = outputs["species_predictions"].cpu().numpy()
                all_probs.append(probs)
    
    # Combine all predictions
    all_preds = np.vstack(all_preds)
    all_labels = np.vstack(all_labels) if all_labels else None
    all_probs = np.vstack(all_probs) if all_probs else None
    
    # Calculate metrics
    metrics = {}
    if all_labels is not None:
        y_pred = (all_preds > 0.5).astype(int)
        metrics = calculate_metrics(all_labels, y_pred, all_probs)
    
    if return_predictions:
        return metrics, all_preds, all_labels
    return metrics
