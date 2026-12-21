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
        self.max_sequence_length = max_sequence_length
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

    @torch.no_grad()
    def generate(self, token_ids: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
        """Append greedy next-token predictions to a batch of nonempty prompts."""
        if token_ids.ndim != 2 or token_ids.size(1) == 0:
            raise ValueError("Expected token IDs with shape [batch, time] and a nonempty prompt.")
        if max_new_tokens < 0:
            raise ValueError("Maximum number of new tokens must be nonnegative.")

        for _ in range(max_new_tokens):
            context = token_ids[:, -self.max_sequence_length :]
            next_token_logits = self(context)[:, -1, :]
            next_token = next_token_logits.argmax(dim=-1, keepdim=True)
            token_ids = torch.cat((token_ids, next_token), dim=1)
        return token_ids
