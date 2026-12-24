from collections.abc import Sequence
from typing import NamedTuple

import torch
from torch.nn.utils.rnn import pad_sequence

from tokenizer import CharacterTokenizer


class ReversalBatch(NamedTuple):
    source_ids: torch.Tensor
    decoder_input_ids: torch.Tensor
    target_ids: torch.Tensor


def make_reversal_batch(sources: Sequence[str], tokenizer: CharacterTokenizer) -> ReversalBatch:
    """Build right-padded source, shifted decoder input, and label tensors."""
    if not sources or any(not source for source in sources):
        raise ValueError("A reversal batch needs at least one source and no empty sources.")
    if not tokenizer.special_token_ids:
        raise ValueError("Construct the tokenizer with add_sequence_tokens=True.")

    pad_id = tokenizer.special_token_ids["<pad>"]
    bos_id = tokenizer.special_token_ids["<bos>"]
    eos_id = tokenizer.special_token_ids["<eos>"]
    source_rows = []
    decoder_rows = []
    target_rows = []
    for source in sources:
        source_ids = tokenizer.encode(source)
        reversed_ids = source_ids[::-1]
        source_rows.append(torch.tensor(source_ids, dtype=torch.long))
        decoder_rows.append(torch.tensor([bos_id, *reversed_ids], dtype=torch.long))
        target_rows.append(torch.tensor([*reversed_ids, eos_id], dtype=torch.long))

    return ReversalBatch(
        pad_sequence(source_rows, batch_first=True, padding_value=pad_id),
        pad_sequence(decoder_rows, batch_first=True, padding_value=pad_id),
        pad_sequence(target_rows, batch_first=True, padding_value=pad_id),
    )


if __name__ == "__main__":
    tokenizer = CharacterTokenizer("abc", add_sequence_tokens=True)
    batch = make_reversal_batch(["abc", "ba"], tokenizer)
    print(f"Special token IDs: {tokenizer.special_token_ids}")
    for name, rows in zip(batch._fields, batch):
        for row in rows.tolist():
            print(f"{name}: {row} ({tokenizer.decode(row)})")
