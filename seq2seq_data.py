from collections.abc import Sequence
from typing import NamedTuple

import torch
from torch.nn.utils.rnn import pad_sequence

from tokenizer import CharacterTokenizer


class Seq2SeqBatch(NamedTuple):
    source_ids: torch.Tensor
    decoder_input_ids: torch.Tensor
    target_ids: torch.Tensor


ReversalBatch = Seq2SeqBatch


def make_reversal_batch(sources: Sequence[str], tokenizer: CharacterTokenizer) -> ReversalBatch:
    return make_pair_batch([(source, source[::-1]) for source in sources], tokenizer)


def make_pair_batch(
    pairs: Sequence[tuple[str, str]], tokenizer: CharacterTokenizer
) -> Seq2SeqBatch:
    """Build right-padded source, shifted decoder input, and label tensors."""
    if not pairs or any(not source for source, _ in pairs):
        raise ValueError("A batch needs at least one pair and no empty sources.")
    if not tokenizer.special_token_ids:
        raise ValueError("Construct the tokenizer with add_sequence_tokens=True.")

    pad_id = tokenizer.special_token_ids["<pad>"]
    bos_id = tokenizer.special_token_ids["<bos>"]
    eos_id = tokenizer.special_token_ids["<eos>"]
    source_rows = []
    decoder_rows = []
    target_rows = []
    for source, target in pairs:
        source_ids = tokenizer.encode(source)
        target_ids = tokenizer.encode(target)
        source_rows.append(torch.tensor(source_ids, dtype=torch.long))
        decoder_rows.append(torch.tensor([bos_id, *target_ids], dtype=torch.long))
        target_rows.append(torch.tensor([*target_ids, eos_id], dtype=torch.long))

    return Seq2SeqBatch(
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
