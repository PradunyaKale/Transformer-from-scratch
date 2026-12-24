import torch
from torch import nn

from embeddings import TokenPositionEmbedding
from seq2seq_blocks import EncoderBlock, Seq2SeqDecoderBlock


class EncoderDecoderTransformer(nn.Module):
    """Predict target tokens from a source sequence and shifted target inputs."""

    def __init__(
        self,
        source_vocab_size: int,
        target_vocab_size: int,
        *,
        pad_id: int,
        model_dim: int = 64,
        num_heads: int = 4,
        feed_forward_dim: int = 256,
        max_sequence_length: int = 32,
    ) -> None:
        super().__init__()
        if not 0 <= pad_id < min(source_vocab_size, target_vocab_size):
            raise ValueError("The shared padding ID must be valid in both vocabularies.")

        self.pad_id = pad_id
        self.max_sequence_length = max_sequence_length
        self.source_embedding = TokenPositionEmbedding(
            source_vocab_size, model_dim, max_sequence_length
        )
        self.target_embedding = TokenPositionEmbedding(
            target_vocab_size, model_dim, max_sequence_length
        )
        self.encoder_blocks = nn.ModuleList(
            EncoderBlock(model_dim, num_heads, feed_forward_dim) for _ in range(2)
        )
        self.decoder_blocks = nn.ModuleList(
            Seq2SeqDecoderBlock(model_dim, num_heads, feed_forward_dim) for _ in range(2)
        )
        self.vocab_projection = nn.Linear(model_dim, target_vocab_size)

    def encode(self, source_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the encoded source states and their padding mask."""
        source_padding_mask = source_ids.eq(self.pad_id)
        source = self.source_embedding(source_ids)
        for block in self.encoder_blocks:
            source = block(source, source_padding_mask=source_padding_mask)
        return source, source_padding_mask

    def decode(
        self,
        decoder_input_ids: torch.Tensor,
        encoded_source: torch.Tensor,
        source_padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return target-vocabulary logits using the states and mask from encode."""
        target_padding_mask = decoder_input_ids.eq(self.pad_id)
        target = self.target_embedding(decoder_input_ids)
        for block in self.decoder_blocks:
            target = block(
                target,
                encoded_source,
                target_padding_mask=target_padding_mask,
                source_padding_mask=source_padding_mask,
            )
        return self.vocab_projection(target)

    def forward(self, source_ids: torch.Tensor, decoder_input_ids: torch.Tensor) -> torch.Tensor:
        """Return raw logits of shape [batch, target_length, target_vocab_size]."""
        encoded_source, source_padding_mask = self.encode(source_ids)
        return self.decode(decoder_input_ids, encoded_source, source_padding_mask)

    @torch.no_grad()
    def generate(
        self, source_ids: torch.Tensor, *, bos_id: int, eos_id: int, max_new_tokens: int
    ) -> torch.Tensor:
        """Generate greedily, returning BOS, generated tokens, and any padding after EOS."""
        if source_ids.ndim != 2 or min(source_ids.shape) < 1:
            raise ValueError("Expected a nonempty source batch with shape [batch, time].")
        if not 0 <= max_new_tokens <= self.max_sequence_length:
            raise ValueError("Maximum new tokens must be within the model's context length.")

        encoded_source, source_padding_mask = self.encode(source_ids)
        prefix = source_ids.new_full((source_ids.size(0), 1), bos_id)
        finished = torch.zeros_like(prefix, dtype=torch.bool)
        for _ in range(max_new_tokens):
            logits = self.decode(prefix, encoded_source, source_padding_mask)
            next_ids = logits[:, -1].argmax(dim=-1, keepdim=True)
            next_ids = next_ids.masked_fill(finished, self.pad_id)
            prefix = torch.cat((prefix, next_ids), dim=1)
            finished = finished | next_ids.eq(eos_id)
            if finished.all():
                break
        return prefix
