"""
Test only CoOccurrenceAttention independently
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple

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
        attention_scores = torch.matmul(
            species_features.view(batch_size, self.num_species, self.hidden_dim),
            self.attention_weights.t()
        )  # [batch_size, num_species]

        # Apply co-occurrence matrix
        cooccurrence_scores = torch.matmul(
            attention_scores,
            self.cooccurrence_matrix
        )  # [batch_size, num_species]

        # Normalize attention weights
        attention_weights = F.softmax(cooccurrence_scores, dim=-1)

        # Apply attention to species features
        attention_output = torch.matmul(
            attention_weights.unsqueeze(1),
            species_features
        ).squeeze(1)  # [batch_size, hidden_dim]

        return attention_output, attention_weights

def test_attention():
    print("Testing CoOccurrenceAttention independently...")

    # Create attention module
    attention = CoOccurrenceAttention(num_species=10, hidden_dim=20)

    # Test input: [batch_size, num_species, hidden_dim]
    x = torch.randn(5, 10, 20)
    print(f"Input shape: {x.shape}")

    # Forward pass
    output, weights = attention(x)

    print(f"Output shape: {output.shape}")
    print(f"Weights shape: {weights.shape}")

    # Check output shapes
    assert output.shape == (5, 20), f"Expected (5, 20), got {output.shape}"
    assert weights.shape == (5, 10), f"Expected (5, 10), got {weights.shape}"

    # Check normalization
    weight_sums = weights.sum(dim=1)
    print(f"Weight sums: {weight_sums}")
    assert torch.allclose(weight_sums, torch.ones(5), atol=1e-4), "Weights don't sum to 1"

    print("[SUCCESS] CoOccurrenceAttention test passed!")

if __name__ == "__main__":
    import torch.nn as nn
    test_attention()