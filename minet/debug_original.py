"""
Debug original CoOccurrenceAttention implementation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple

# Copy the exact implementation from the original file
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

        # Compute attention scores using co-occurrence patterns
        print(f"species_features shape: {species_features.shape}")
        print(f"attention_weights shape: {self.attention_weights.shape}")

        # Use the corrected implementation
        attention_scores = torch.matmul(species_features, self.attention_weights)  # [batch_size, num_species]
        print(f"attention_scores shape: {attention_scores.shape}")

        # Apply co-occurrence matrix - better approach
        cooccurrence_scores = torch.matmul(
            attention_scores,
            self.cooccurrence_matrix
        )
        print(f"cooccurrence_scores shape: {cooccurrence_scores.shape}")

        # Normalize attention weights
        attention_weights = F.softmax(cooccurrence_scores, dim=-1)
        print(f"attention_weights shape: {attention_weights.shape}")

        # Apply attention to species features
        attention_output = torch.matmul(
            attention_weights.unsqueeze(1),  # [batch_size, 1, num_species]
            species_features  # [batch_size, num_species, hidden_dim]
        )
        print(f"attention_output after matmul: {attention_output.shape}")

        attention_output = attention_output.squeeze(1)  # [batch_size, hidden_dim]
        print(f"attention_output after squeeze: {attention_output.shape}")

        return attention_output, attention_weights

def debug_original():
    print("Debugging original CoOccurrenceAttention implementation...")

    # Create attention module
    attention = CoOccurrenceAttention(num_species=10, hidden_dim=20)

    # Test input: [batch_size, num_species, hidden_dim]
    x = torch.randn(5, 10, 20)
    print(f"\nInput shape: {x.shape}")

    # Forward pass with debug
    output, weights = attention(x)

    print(f"\nFinal output shape: {output.shape}")
    print(f"Final weights shape: {weights.shape}")

if __name__ == "__main__":
    debug_original()