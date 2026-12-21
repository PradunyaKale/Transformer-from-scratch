import torch

from tokenizer import CharacterTokenizer


def sample_batch(
    tokens: torch.Tensor,
    batch_size: int,
    sequence_length: int,
    *,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if tokens.ndim != 1:
        raise ValueError("Expected a one-dimensional tensor of token IDs.")
    if batch_size < 1 or sequence_length < 1:
        raise ValueError("Batch size and sequence length must be positive.")
    if len(tokens) <= sequence_length:
        raise ValueError("Need at least sequence_length + 1 tokens.")

    starts = torch.randint(
        len(tokens) - sequence_length,
        (batch_size,),
        device=tokens.device,
        generator=generator,
    )
    offsets = torch.arange(sequence_length + 1, device=tokens.device)
    windows = tokens[starts[:, None] + offsets]
    return windows[:, :-1], windows[:, 1:]


if __name__ == "__main__":
    toy_text = "abc" * 100
    tokenizer = CharacterTokenizer(toy_text)
    tokens = torch.tensor(tokenizer.encode(toy_text), dtype=torch.long)
    inputs, targets = sample_batch(
        tokens, batch_size=2, sequence_length=6, generator=torch.Generator().manual_seed(42)
    )

    print(f"Vocabulary: {tokenizer.vocab_size} characters")
    print(f"Batch shape: {tuple(inputs.shape)}")
    for input_row, target_row in zip(inputs.tolist(), targets.tolist()):
        print(f"Input:  {tokenizer.decode(input_row)} {input_row}")
        print(f"Target: {tokenizer.decode(target_row)} {target_row}")
