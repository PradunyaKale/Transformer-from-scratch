import math

import torch
from torch import nn
from torch.nn import functional as F


def scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    is_causal: bool = False,
    blocked_positions: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return attended values and weights. True mask entries block attention."""
    scores = (query @ key.transpose(-2, -1)) / math.sqrt(query.size(-1))
    if is_causal:
        future_positions = torch.ones(
            (query.size(-2), key.size(-2)), dtype=torch.bool, device=query.device
        ).triu(diagonal=1)
        blocked_positions = (
            future_positions if blocked_positions is None else future_positions | blocked_positions
        )

    if blocked_positions is None:
        weights = torch.softmax(scores, dim=-1)
    else:
        scores = scores.masked_fill(blocked_positions, float("-inf"))
        # Keep softmax finite when an entire query row is masked.
        scores = scores.masked_fill(blocked_positions.all(dim=-1, keepdim=True), 0.0)
        weights = torch.softmax(scores, dim=-1).masked_fill(blocked_positions, 0.0)
    return weights @ value, weights


def causal_scaled_dot_product_attention(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return scaled_dot_product_attention(query, key, value, is_causal=True)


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


class MultiHeadAttention(nn.Module):
    """Apply multi-head self-attention or cross-attention and project the merged result."""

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

    def _split_heads(self, projections: torch.Tensor) -> torch.Tensor:
        return projections.unflatten(-1, (self.num_heads, self.head_dim)).transpose(1, 2)

    def forward(
        self,
        query_inputs: torch.Tensor,
        key_value_inputs: torch.Tensor | None = None,
        *,
        is_causal: bool = False,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return one output per query. The [batch, key_time] mask is True for padding."""
        batch_size, query_length, model_dim = query_inputs.shape
        if key_value_inputs is None:
            query, key, value = self.qkv(query_inputs).chunk(3, dim=-1)
        else:
            if (
                key_value_inputs.ndim != 3
                or key_value_inputs.size(0) != batch_size
                or key_value_inputs.size(-1) != model_dim
            ):
                raise ValueError("Query and key/value inputs must share batch size and model dimension.")
            # Use slices of the same projection parameters for the two input streams.
            query = F.linear(query_inputs, self.qkv.weight[:model_dim], self.qkv.bias[:model_dim])
            key, value = F.linear(
                key_value_inputs, self.qkv.weight[model_dim:], self.qkv.bias[model_dim:]
            ).chunk(2, dim=-1)

        blocked_positions = None
        if key_padding_mask is not None:
            if key_padding_mask.shape != key.shape[:2] or key_padding_mask.dtype != torch.bool:
                raise ValueError("Expected a boolean padding mask with shape [batch, key_time].")
            blocked_positions = key_padding_mask[:, None, None, :]

        attended, _ = scaled_dot_product_attention(
            self._split_heads(query),
            self._split_heads(key),
            self._split_heads(value),
            is_causal=is_causal,
            blocked_positions=blocked_positions,
        )
        merged = attended.transpose(1, 2).reshape(batch_size, query_length, model_dim)
        return self.output_projection(merged)


class CausalMultiHeadAttention(MultiHeadAttention):
    """Apply causal self-attention with the decoder-only model's existing interface."""

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        return super().forward(embeddings, is_causal=True)
