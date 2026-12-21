import torch
from torch import nn

from decoder import DecoderBlock
from embeddings import TokenPositionEmbedding


class DecoderOnlyTransformer(nn.Module):
    """Predict the next token at each position using two causal decoder blocks."""

    def __init__(
        self,
        vocab_size: int,
        model_dim: int = 64,
        num_heads: int = 4,
        feed_forward_dim: int = 256,
        max_sequence_length: int = 32,
    ) -> None:
        super().__init__()
        self.embedding = TokenPositionEmbedding(vocab_size, model_dim, max_sequence_length)
        self.blocks = nn.Sequential(
            DecoderBlock(model_dim, num_heads, feed_forward_dim),
            DecoderBlock(model_dim, num_heads, feed_forward_dim),
        )
        self.final_norm = nn.LayerNorm(model_dim)
        self.vocab_projection = nn.Linear(model_dim, vocab_size)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Map [batch, time] token IDs to [batch, time, vocab_size] logits."""
        hidden_states = self.blocks(self.embedding(token_ids))
        return self.vocab_projection(self.final_norm(hidden_states))
