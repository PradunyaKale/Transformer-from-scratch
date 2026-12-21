import math

import torch
from torch import nn


def causal_scaled_dot_product_attention(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return attended values and weights for Q, K, and V shaped [..., time, head_dim]."""
    scores = (query @ key.transpose(-2, -1)) / math.sqrt(query.size(-1))
    sequence_length = query.size(-2)
    future_positions = torch.ones(
        (sequence_length, sequence_length), dtype=torch.bool, device=query.device
    ).triu(diagonal=1)
    masked_scores = scores.masked_fill(future_positions, float("-inf"))
    weights = torch.softmax(masked_scores, dim=-1)
    return weights @ value, weights


class CausalSelfAttention(nn.Module):
    """Apply a single causal attention head to a batch of token embeddings."""

    def __init__(self, model_dim: int) -> None:
        super().__init__()
        if model_dim < 1:
            raise ValueError("Model dimension must be positive.")

        self.query = nn.Linear(model_dim, model_dim)
        self.key = nn.Linear(model_dim, model_dim)
        self.value = nn.Linear(model_dim, model_dim)

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Map [batch, time, model_dim] to the same shape."""
        attended, _ = causal_scaled_dot_product_attention(
            self.query(embeddings), self.key(embeddings), self.value(embeddings)
        )
        return attended


class CausalMultiHeadAttention(nn.Module):
    """Apply causal attention in parallel heads and project their merged outputs."""

    def __init__(self, model_dim: int, num_heads: int) -> None:
        super().__init__()
        if model_dim < 1 or num_heads < 1:
            raise ValueError("Model dimension and number of heads must be positive.")
        if model_dim % num_heads != 0:
            raise ValueError("Model dimension must be divisible by the number of heads.")

        self.num_heads = num_heads
        self.head_dim = model_dim // num_heads
        self.qkv = nn.Linear(model_dim, 3 * model_dim)
        self.output_projection = nn.Linear(model_dim, model_dim)

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Map [batch, time, model_dim] to the same shape."""
        batch_size, sequence_length, model_dim = embeddings.shape

        projections = self.qkv(embeddings).reshape(
            batch_size, sequence_length, 3, self.num_heads, self.head_dim
        )
        # Separate Q, K, and V into [batch, heads, time, head_dim] tensors.
        query, key, value = projections.permute(2, 0, 3, 1, 4).unbind(dim=0)
        attended, _ = causal_scaled_dot_product_attention(query, key, value)

        merged = attended.transpose(1, 2).reshape(batch_size, sequence_length, model_dim)
        return self.output_projection(merged)
