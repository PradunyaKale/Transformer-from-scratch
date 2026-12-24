import torch
from torch import nn

from attention import MultiHeadAttention


def _feed_forward(model_dim: int, hidden_dim: int) -> nn.Sequential:
    if hidden_dim < 1:
        raise ValueError("Feed-forward dimension must be positive.")
    return nn.Sequential(
        nn.Linear(model_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, model_dim),
    )


class EncoderBlock(nn.Module):
    """A post-normalized encoder block with bidirectional self-attention."""

    def __init__(self, model_dim: int, num_heads: int, feed_forward_dim: int) -> None:
        super().__init__()
        self.self_attention = MultiHeadAttention(model_dim, num_heads)
        self.self_attention_norm = nn.LayerNorm(model_dim)
        self.feed_forward = _feed_forward(model_dim, feed_forward_dim)
        self.feed_forward_norm = nn.LayerNorm(model_dim)

    def forward(
        self, source: torch.Tensor, *, source_padding_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Encode source states. True mask entries mark padded source positions."""
        attended = self.self_attention(source, key_padding_mask=source_padding_mask)
        source = self.self_attention_norm(source + attended)
        return self.feed_forward_norm(source + self.feed_forward(source))


class Seq2SeqDecoderBlock(nn.Module):
    """A post-normalized decoder block with causal and cross-attention."""

    def __init__(self, model_dim: int, num_heads: int, feed_forward_dim: int) -> None:
        super().__init__()
        self.self_attention = MultiHeadAttention(model_dim, num_heads)
        self.self_attention_norm = nn.LayerNorm(model_dim)
        self.cross_attention = MultiHeadAttention(model_dim, num_heads)
        self.cross_attention_norm = nn.LayerNorm(model_dim)
        self.feed_forward = _feed_forward(model_dim, feed_forward_dim)
        self.feed_forward_norm = nn.LayerNorm(model_dim)

    def forward(
        self,
        target: torch.Tensor,
        encoded_source: torch.Tensor,
        *,
        target_padding_mask: torch.Tensor | None = None,
        source_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Decode target states against the source. True mask entries mark padding."""
        attended = self.self_attention(
            target, is_causal=True, key_padding_mask=target_padding_mask
        )
        target = self.self_attention_norm(target + attended)

        attended_source = self.cross_attention(
            target, encoded_source, key_padding_mask=source_padding_mask
        )
        target = self.cross_attention_norm(target + attended_source)
        return self.feed_forward_norm(target + self.feed_forward(target))
