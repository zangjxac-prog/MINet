"""
MINet1.0: Multi-view Interaction Network Model with Enhanced Features
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple


class MLPAbundanceMapper(nn.Module):
    """
    MLP-based abundance mapping for position encoding
    Replaces the original microbial abundance mapping
    """
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )
    
    def forward(self, abundance_data: torch.Tensor) -> torch.Tensor:
        """
        Map abundance data to position encoding
        Args:
            abundance_data: [batch_size, num_species] or [num_species]
        Returns:
            position_encoding: [batch_size, output_dim] or [output_dim]
        """
        return self.mlp(abundance_data)


class CoOccurrenceAttention(nn.Module):
    """
    Co-occurrence attention mechanism based on contribution networks
    """
    def __init__(self, num_species: int, hidden_dim: int):
        super().__init__()
        self.num_species = num_species
        self.hidden_dim = hidden_dim
        
        # Learnable attention weights
        self.attention_weights = nn.Parameter(torch.randn(num_species, hidden_dim))
        self.cooccurrence_matrix = nn.Parameter(torch.randn(num_species, num_species))
        
        # Initialize weights
        nn.init.xavier_uniform_(self.attention_weights)
        nn.init.xavier_uniform_(self.cooccurrence_matrix)
    
    def forward(self, species_features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute co-occurrence attention
        Args:
            species_features: [batch_size, num_species, hidden_dim]
        Returns:
            attention_output: [batch_size, hidden_dim]
            attention_weights: [batch_size, num_species]
        """
        batch_size = species_features.size(0)

        # Compute attention scores by comparing each species' features with attention weights
        # species_features: [batch_size, num_species, hidden_dim]
        # attention_weights: [num_species, hidden_dim]

        # Expand attention weights to [batch_size, num_species, hidden_dim]
        expanded_attention_weights = self.attention_weights.unsqueeze(0).expand(batch_size, -1, -1)

        # Compute attention scores as dot product
        attention_scores = (species_features * expanded_attention_weights).sum(dim=-1)  # [batch_size, num_species]

        # Apply co-occurrence influence
        cooccurrence_scores = attention_scores * self.cooccurrence_matrix.mean(dim=1, keepdim=True).t()

        # Normalize attention weights
        attention_weights = F.softmax(cooccurrence_scores, dim=-1)  # [batch_size, num_species]

        # Apply attention to species features using weighted sum
        attention_output = torch.sum(attention_weights.unsqueeze(-1) * species_features, dim=1)  # [batch_size, hidden_dim]

        return attention_output, attention_weights


class MINet1_0(nn.Module):
    """
    MINet1.0: Multi-view Interaction Network with enhanced features
    """
    def __init__(
        self,
        num_species: int,
        hidden_dim: int = 128,
        num_layers: int = 3,
        dropout: float = 0.1,
        use_mlp_abundance: bool = True,
        use_cooccurrence_attention: bool = True,
        use_learnable_beta: bool = True
    ):
        super().__init__()
        self.num_species = num_species
        self.hidden_dim = hidden_dim
        self.use_mlp_abundance = use_mlp_abundance
        self.use_cooccurrence_attention = use_cooccurrence_attention
        self.use_learnable_beta = use_learnable_beta
        
        # Feature projection
        self.feature_projection = nn.Linear(1, hidden_dim)
        
        # Transformer layers
        self.transformer_layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=8,
                dim_feedforward=hidden_dim * 4,
                dropout=dropout,
                activation='gelu'
            ) for _ in range(num_layers)
        ])
        
        # MLP abundance mapper
        if use_mlp_abundance:
            self.abundance_mapper = MLPAbundanceMapper(
                input_dim=num_species,
                hidden_dim=hidden_dim,
                output_dim=hidden_dim
            )
        
        # Co-occurrence attention
        if use_cooccurrence_attention:
            self.cooccurrence_attention = CoOccurrenceAttention(
                num_species=num_species,
                hidden_dim=hidden_dim
            )
        
        # Learnable beta for attention-bias balance
        if use_learnable_beta:
            self.beta = nn.Parameter(torch.tensor(0.5))
        
        # Output layers
        self.output_projection = nn.Linear(hidden_dim, num_species)
        self.classifier = nn.Linear(num_species, 1)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
    
    def forward(
        self,
        features: torch.Tensor,
        abundance_data: Optional[torch.Tensor] = None,
        metadata: Optional[Dict] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass for MINet1.0
        Args:
            features: [batch_size, num_species, 1] - Input features
            abundance_data: [batch_size, num_species] - Species abundance data
            metadata: Additional metadata (optional)
        Returns:
            Dictionary containing various outputs
        """
        batch_size = features.size(0)
        
        # Project features
        projected_features = self.feature_projection(features)  # [batch_size, num_species, hidden_dim]
        projected_features = self.dropout(projected_features)
        
        # Apply transformer layers
        transformer_output = projected_features
        for layer in self.transformer_layers:
            transformer_output = layer(transformer_output)
        
        # Multi-view integration
        outputs = {'transformer_output': transformer_output}
        
        # Add abundance-based position encoding
        if self.use_mlp_abundance and abundance_data is not None:
            abundance_encoding = self.abundance_mapper(abundance_data)  # [batch_size, hidden_dim]
            abundance_encoding = abundance_encoding.unsqueeze(1).expand(-1, self.num_species, -1)
            transformer_output = transformer_output + abundance_encoding
            outputs['abundance_encoding'] = abundance_encoding
        
        # Apply co-occurrence attention
        if self.use_cooccurrence_attention:
            attention_output, attention_weights = self.cooccurrence_attention(transformer_output)
            
            # Learnable beta to balance attention and bias
            if self.use_learnable_beta:
                beta = torch.sigmoid(self.beta)
            else:
                beta = torch.tensor(0.5, device=features.device)
            
            # Combine transformer output with attention
            combined_output = (1 - beta) * transformer_output.mean(dim=1) + beta * attention_output
            outputs['attention_output'] = attention_output
            outputs['attention_weights'] = attention_weights
            outputs['combined_output'] = combined_output
        else:
            combined_output = transformer_output.mean(dim=1)
            outputs['combined_output'] = combined_output
        
        # Final predictions
        species_predictions = self.output_projection(combined_output)  # [batch_size, num_species]
        final_output = self.classifier(species_predictions)  # [batch_size, 1]
        
        outputs['species_predictions'] = species_predictions
        outputs['final_output'] = final_output
        
        return outputs
