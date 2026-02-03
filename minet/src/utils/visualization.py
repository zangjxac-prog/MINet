import torch
import numpy as np
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, dendrogram
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import seaborn as sns

def plot_attention_weights(attention_weights, species_names=None, title="Attention Weights"):
    """Plot attention weights as heatmap"""
    plt.figure(figsize=(10, 6))
    
    if species_names is None:
        species_names = [f"Species {i}" for i in range(attention_weights.shape[1])]
    
    sns.heatmap(attention_weights, annot=True, cmap="YlOrRd", 
                xticklabels=species_names, yticklabels=False)
    plt.title(title)
    plt.xlabel("Species")
    plt.ylabel("Sample")
    plt.tight_layout()
    plt.show()

def plot_abundance_heatmap(abundance_data, species_names=None, sample_names=None, title="Abundance Heatmap"):
    """Plot abundance data as heatmap"""
    plt.figure(figsize=(12, 8))
    
    if species_names is None:
        species_names = [f"Species {i}" for i in range(abundance_data.shape[1])]
    if sample_names is None:
        sample_names = [f"Sample {i}" for i in range(abundance_data.shape[0])]
    
    sns.heatmap(abundance_data, annot=False, cmap="viridis",
                xticklabels=species_names, yticklabels=sample_names)
    plt.title(title)
    plt.xlabel("Species")
    plt.ylabel("Sample")
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.show()

def plot_species_cooccurrence(cooccurrence_matrix, species_names=None, title="Species Co-occurrence"):
    """Plot co-occurrence matrix as heatmap"""
    plt.figure(figsize=(10, 8))
    
    if species_names is None:
        species_names = [f"Species {i}" for i in range(cooccurrence_matrix.shape[0])]
    
    sns.heatmap(cooccurrence_matrix, annot=True, cmap="coolwarm",
                xticklabels=species_names, yticklabels=species_names)
    plt.title(title)
    plt.xlabel("Species")
    plt.ylabel("Species")
    plt.xticks(rotation=45)
    plt.yticks(rotation=45)
    plt.tight_layout()
    plt.show()

def visualize_embeddings(embeddings, labels=None, title="Embedding Visualization", method="tsne"):
    """Visualize high-dimensional embeddings"""
    if method.lower() == "tsne":
        reducer = TSNE(n_components=2, random_state=42)
        reduced_embeddings = reducer.fit_transform(embeddings)
    elif method.lower() == "pca":
        reducer = PCA(n_components=2)
        reduced_embeddings = reducer.fit_transform(embeddings)
    else:
        raise ValueError(f"Unknown visualization method: {method}")
    
    plt.figure(figsize=(10, 8))
    
    if labels is not None:
        unique_labels = np.unique(labels)
        colors = plt.cm.tab20(np.linspace(0, 1, len(unique_labels)))
        
        for i, label in enumerate(unique_labels):
            mask = labels == label
            plt.scatter(reduced_embeddings[mask, 0], reduced_embeddings[mask, 1], 
                       c=[colors[i]], label=str(label), alpha=0.6)
        
        plt.legend()
    else:
        plt.scatter(reduced_embeddings[:, 0], reduced_embeddings[:, 1], alpha=0.6)
    
    plt.title(title)
    plt.xlabel(f"{method.upper()} Component 1")
    plt.ylabel(f"{method.upper()} Component 2")
    plt.tight_layout()
    plt.show()

def plot_training_history(history, metrics=["train_loss", "val_loss"], title="Training History"):
    """Plot training history"""
    plt.figure(figsize=(12, 6))
    
    for metric in metrics:
        plt.plot(history[metric], label=metric, linewidth=2)
    
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel("Value")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
