import math

import torch
from torch import nn


class TokenPositionEmbedding(nn.Module):
    """Embed token IDs and add a fixed sinusoidal encoding for each position."""

    def __init__(self, vocab_size: int, model_dim: int, max_sequence_length: int) -> None:
        super().__init__()
        if min(vocab_size, model_dim, max_sequence_length) < 1:
            raise ValueError("Vocabulary size, model dimension, and sequence length must be positive.")

        self.token_embedding = nn.Embedding(vocab_size, model_dim)

        positions = torch.arange(max_sequence_length, dtype=torch.float32).unsqueeze(1)
        even_channels = torch.arange(0, model_dim, 2, dtype=torch.float32)
        frequencies = torch.exp(-math.log(10000.0) * even_channels / model_dim)
        angles = positions * frequencies

        positional_encoding = torch.empty(max_sequence_length, model_dim, dtype=torch.float32)
        positional_encoding[:, 0::2] = torch.sin(angles)
        positional_encoding[:, 1::2] = torch.cos(angles[:, : model_dim // 2])
        self.register_buffer("positional_encoding", positional_encoding, persistent=False)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Map [batch, time] token IDs to [batch, time, model_dim] embeddings."""
        if token_ids.ndim != 2:
            raise ValueError("Expected token IDs with shape [batch, time].")

        sequence_length = token_ids.size(1)
        if sequence_length > self.positional_encoding.size(0):
            raise ValueError("Input sequence exceeds the configured context length.")

        token_embeddings = self.token_embedding(token_ids)
        return token_embeddings + self.positional_encoding[:sequence_length]
