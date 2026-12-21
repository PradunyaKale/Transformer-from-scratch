import torch
from torch import nn

from attention import CausalMultiHeadAttention


class DecoderBlock(nn.Module):
    """A pre-normalized decoder block with causal attention and a feed-forward network."""

    def __init__(self, model_dim: int, num_heads: int, feed_forward_dim: int) -> None:
        super().__init__()
        if feed_forward_dim < 1:
            raise ValueError("Feed-forward dimension must be positive.")

        self.attention = CausalMultiHeadAttention(model_dim, num_heads)
        self.attention_norm = nn.LayerNorm(model_dim)
        self.feed_forward = nn.Sequential(
            nn.Linear(model_dim, feed_forward_dim),
            nn.GELU(),
            nn.Linear(feed_forward_dim, model_dim),
        )
        self.feed_forward_norm = nn.LayerNorm(model_dim)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Map [batch, time, model_dim] to the same shape."""
        hidden_states = hidden_states + self.attention(self.attention_norm(hidden_states))
        return hidden_states + self.feed_forward(self.feed_forward_norm(hidden_states))
