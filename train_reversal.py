import argparse
from itertools import product
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import torch
from torch.nn import functional as F

from seq2seq_data import ReversalBatch, make_reversal_batch
from seq2seq_model import EncoderDecoderTransformer
from tokenizer import CharacterTokenizer


def train_step(
    model: EncoderDecoderTransformer, optimizer: torch.optim.Optimizer, batch: ReversalBatch
) -> float:
    optimizer.zero_grad(set_to_none=True)
    logits = model(batch.source_ids, batch.decoder_input_ids)
    loss = F.cross_entropy(
        logits.flatten(0, 1), batch.target_ids.flatten(), ignore_index=model.pad_id
    )
    loss.backward()
    optimizer.step()
    return loss.item()


@torch.no_grad()
def count_exact_matches(
    model: EncoderDecoderTransformer, batch: ReversalBatch, bos_id: int, eos_id: int
) -> int:
    """Count complete greedy reversals, including an EOS at the correct position."""
    encoded_source, source_mask = model.encode(batch.source_ids)
    prefix = batch.source_ids.new_full((len(batch.source_ids), 1), bos_id)
    finished = prefix.eq(eos_id)
    # A reversal can emit one character per source position, followed by EOS.
    for _ in range(batch.source_ids.size(1) + 1):
        logits = model.decode(prefix, encoded_source, source_mask)
        next_ids = logits[:, -1].argmax(dim=-1, keepdim=True)
        next_ids = next_ids.masked_fill(finished, model.pad_id)
        prefix = torch.cat((prefix, next_ids), dim=1)
        finished = finished | next_ids.eq(eos_id)

    return prefix[:, 1:].eq(batch.target_ids).all(dim=1).sum().item()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate the encoder-decoder on reversal.")
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--output", type=Path, default=Path("artifacts/reversal_transformer.pt"))
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")

    torch.set_num_threads(2)
    torch.manual_seed(42)
    alphabet = "abc"
    max_source_length = 6
    tokenizer = CharacterTokenizer(alphabet, add_sequence_tokens=True)
    pad_id = tokenizer.special_token_ids["<pad>"]
    bos_id = tokenizer.special_token_ids["<bos>"]
    eos_id = tokenizer.special_token_ids["<eos>"]
    config = dict(
        source_vocab_size=tokenizer.vocab_size,
        target_vocab_size=tokenizer.vocab_size,
        pad_id=pad_id,
        model_dim=64,
        num_heads=4,
        feed_forward_dim=256,
        max_sequence_length=max_source_length + 1,
    )

    # Partition unique strings before sampling any batches, keeping each length in both splits.
    split_rng = Random(42)
    train_sources = []
    test_sources = []
    for length in range(2, max_source_length + 1):
        sources = ["".join(chars) for chars in product(alphabet, repeat=length)]
        split_rng.shuffle(sources)
        split = len(sources) * 4 // 5
        train_sources.extend(sources[:split])
        test_sources.extend(sources[split:])
    print(f"Unique sources: {len(train_sources)} train, {len(test_sources)} held out", flush=True)

    batch_rng = Random(42)
    fixed_sources = batch_rng.sample(train_sources, 8)
    fixed_batch = make_reversal_batch(fixed_sources, tokenizer)
    toy_model = EncoderDecoderTransformer(**config)
    optimizer = torch.optim.AdamW(toy_model.parameters(), lr=0.003)
    for _ in range(100):
        train_step(toy_model, optimizer, fixed_batch)

    toy_model.eval()
    correct = count_exact_matches(toy_model, fixed_batch, bos_id, eos_id)
    print(f"Fixed-batch exact match after 100 steps: {correct}/{len(fixed_sources)}", flush=True)
    if correct != len(fixed_sources):
        raise RuntimeError("The model did not overfit the fixed reversal batch.")

    model = EncoderDecoderTransformer(**config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    batch_size = 64
    for step in range(1, args.steps + 1):
        batch = make_reversal_batch(batch_rng.sample(train_sources, batch_size), tokenizer)
        loss = train_step(model, optimizer, batch)
        if step == 1 or step % 300 == 0 or step == args.steps:
            print(f"Step {step}: training cross-entropy {loss:.6f}", flush=True)

    model.eval()
    correct = 0
    for start in range(0, len(test_sources), batch_size):
        batch = make_reversal_batch(test_sources[start : start + batch_size], tokenizer)
        correct += count_exact_matches(model, batch, bos_id, eos_id)
    print(f"Held-out exact match: {correct}/{len(test_sources)} ({correct / len(test_sources):.2%})")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temporary_dir:
        checkpoint = Path(temporary_dir) / "checkpoint.pt"
        torch.save(
            {
                "model_config": config,
                "model_state": model.state_dict(),
                "tokenizer_vocabulary": tokenizer.vocabulary,
                "special_token_ids": tokenizer.special_token_ids,
            },
            checkpoint,
        )
        checkpoint.replace(args.output)
    print(f"Saved model and tokenizer to {args.output}")


if __name__ == "__main__":
    main()
