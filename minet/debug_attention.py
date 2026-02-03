"""
Debug CoOccurrenceAttention step by step
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class CoOccurrenceAttention(nn.Module):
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

    def forward(self, species_features: torch.Tensor):
        batch_size = species_features.size(0)

        print(f"Input shape: {species_features.shape}")

        # Step 1: Compute attention scores
        attention_scores = torch.matmul(
            species_features.view(batch_size, self.num_species, self.hidden_dim),
            self.attention_weights.t()
        )
        print(f"Step 1 - attention_scores shape: {attention_scores.shape}")

        # Step 2: Apply co-occurrence matrix
        cooccurrence_scores = torch.matmul(
            attention_scores,
            self.cooccurrence_matrix
        )
        print(f"Step 2 - cooccurrence_scores shape: {cooccurrence_scores.shape}")

        # Step 3: Normalize attention weights
        attention_weights = F.softmax(cooccurrence_scores, dim=-1)
        print(f"Step 3 - attention_weights shape: {attention_weights.shape}")

        # Step 4: Apply attention to species features
        print(f"species_features shape before matmul: {species_features.shape}")
        print(f"attention_weights shape before matmul: {attention_weights.shape}")

        attention_output = torch.matmul(
            attention_weights.unsqueeze(1),
            species_features
        )
        print(f"After matmul - attention_output shape: {attention_output.shape}")

        attention_output = attention_output.squeeze(1)
        print(f"After squeeze - attention_output shape: {attention_output.shape}")

        return attention_output, attention_weights

def debug_attention():
    print("Debugging CoOccurrenceAttention step by step...")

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
    debug_attention()