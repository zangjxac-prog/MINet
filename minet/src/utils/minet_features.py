import torch
import numpy as np
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple

def create_position_encoding(abundance_data: torch.Tensor, encoding_dim: int) -> torch.Tensor:
    """
    Create position encoding from abundance data using MLP
    """
    batch_size, num_species = abundance_data.shape
    
    # Initialize an MLP (simplified version)
    input_dim = num_species
    hidden_dim = encoding_dim // 2
    
    # Random weight matrices (in practice, these would be learnable)
    W1 = torch.randn(input_dim, hidden_dim)
    W2 = torch.randn(hidden_dim, encoding_dim)
    b1 = torch.zeros(hidden_dim)
    b2 = torch.zeros(encoding_dim)
    
    # Forward pass through MLP
    hidden = torch.relu(torch.matmul(abundance_data, W1) + b1)
    position_encoding = torch.matmul(hidden, W2) + b2
    
    return position_encoding

def compute_cooccurrence_attention(features: torch.Tensor, 
                                  cooccurrence_matrix: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute co-occurrence attention based on contribution networks
    """
    batch_size, num_species, feature_dim = features.shape
    
    # Compute attention scores
    # Use cooccurrence matrix to modulate the importance of different species
    attention_scores = torch.zeros(batch_size, num_species)
    
    for b in range(batch_size):
        for i in range(num_species):
            # Compute weighted sum of other species using cooccurrence matrix
            weighted_features = torch.zeros(feature_dim)
            for j in range(num_species):
                if i != j:
                    weight = cooccurrence_matrix[i, j]
                    weighted_features += weight * features[b, j]
            
            # Compute attention score for species i
            attention_scores[b, i] = torch.dot(features[b, i], weighted_features)
    
    # Normalize attention scores
    attention_weights = F.softmax(attention_scores, dim=-1)
    
    # Apply attention to features
    attended_features = torch.zeros(batch_size, feature_dim)
    for b in range(batch_size):
        attended_features[b] = torch.sum(attention_weights[b].unsqueeze(1) * features[b], dim=0)
    
    return attended_features, attention_weights

def learnable_beta_attention(attention_output: torch.Tensor, 
                          transformer_output: torch.Tensor,
                          use_learnable_beta: bool = True) -> torch.Tensor:
    """
    Apply learnable beta to balance attention and bias
    """
    batch_size, feature_dim = transformer_output.shape
    
    if use_learnable_beta:
        # Learnable parameter (in practice, this would be a nn.Parameter)
        beta = torch.sigmoid(torch.randn(1))  # Random value for demonstration
    else:
        # Fixed value
        beta = torch.tensor(0.5)
    
    # Combine outputs
    combined_output = (1 - beta) * transformer_output + beta * attention_output
    
    return combined_output

def compute_contribution_network(features: torch.Tensor, 
                               metadata: Optional[Dict] = None) -> torch.Tensor:
    """
    Compute contribution network for species interactions
    """
    num_species = features.shape[1]
    
    # Initialize cooccurrence matrix
    cooccurrence_matrix = torch.zeros(num_species, num_species)
    
    # Compute pairwise correlations
    for i in range(num_species):
        for j in range(num_species):
            if i != j:
                # Simple correlation-based cooccurrence
                correlation = torch.corrcoef(torch.stack([features[:, i], features[:, j]]))[0, 1]
                cooccurrence_matrix[i, j] = correlation
    
    # Normalize
    cooccurrence_matrix = (cooccurrence_matrix - cooccurrence_matrix.min()) / \
                         (cooccurrence_matrix.max() - cooccurrence_matrix.min())
    
    return cooccurrence_matrix

class MINetEnhancedFeatures:
    """
    Enhanced features for MINet1.0
    """
    def __init__(self, hidden_dim: int = 128):
        self.hidden_dim = hidden_dim
    
    def forward(self, features: torch.Tensor, 
                abundance_data: torch.Tensor,
                metadata: Optional[Dict] = None) -> Dict[str, torch.Tensor]:
        """
        Process features with MINet1.0 enhancements
        """
        batch_size, num_species, input_dim = features.shape
        
        outputs = {}
        
        # 1. MLP-based abundance mapping for position encoding
        position_encoding = create_position_encoding(
            abundance_data.view(batch_size, num_species), 
            self.hidden_dim
        )
        outputs["position_encoding"] = position_encoding
        
        # 2. Compute co-occurrence matrix
        cooccurrence_matrix = compute_contribution_network(
            abundance_data.view(batch_size, num_species)
        )
        outputs["cooccurrence_matrix"] = cooccurrence_matrix
        
        # 3. Apply co-occurrence attention
        attended_features, attention_weights = compute_cooccurrence_attention(
            features, cooccurrence_matrix
        )
        outputs["attended_features"] = attended_features
        outputs["attention_weights"] = attention_weights
        
        return outputs


def extract_minet_features(features: torch.Tensor,
                          abundance_data: torch.Tensor,
                          metadata: Optional[Dict] = None,
                          hidden_dim: int = 128) -> Dict[str, torch.Tensor]:
    """
    Extract MINet1.0 enhanced features

    Args:
        features: Input features [batch_size, num_species, input_dim]
        abundance_data: Abundance data [batch_size, num_species]
        metadata: Optional metadata dictionary
        hidden_dim: Hidden dimension for encoding

    Returns:
        Dictionary containing enhanced features
    """
    # Use the MINetEnhancedFeatures class
    feature_extractor = MINetEnhancedFeatures(hidden_dim)
    return feature_extractor(features, abundance_data, metadata)
