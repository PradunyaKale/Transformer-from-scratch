import argparse
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.nn import functional as F

from data import sample_batch
from model import DecoderOnlyTransformer
from tokenizer import CharacterTokenizer


@torch.no_grad()
def evaluate(model: DecoderOnlyTransformer, tokens: torch.Tensor, batch_size: int) -> float:
    """Average loss over every next-character target within this split."""
    model.eval()
    context_length = model.max_sequence_length
    num_targets = len(tokens) - 1
    full_length = num_targets // context_length * context_length
    full_tokens = tokens[: full_length + 1]
    inputs = full_tokens[:-1].reshape(-1, context_length)
    targets = full_tokens[1:].reshape(-1, context_length)

    loss_sum = 0.0
    for start in range(0, len(inputs), batch_size):
        end = start + batch_size
        logits = model(inputs[start:end])
        loss_sum += F.cross_entropy(
            logits.flatten(0, 1), targets[start:end].flatten(), reduction="sum"
        ).item()

    if full_length < num_targets:
        tail = tokens[full_length:]
        logits = model(tail[:-1].unsqueeze(0))
        loss_sum += F.cross_entropy(logits.squeeze(0), tail[1:], reduction="sum").item()
    return loss_sum / num_targets


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a character Transformer on UTF-8 text.")
    parser.add_argument("corpus", type=Path, help="Path to the UTF-8 corpus")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--output", type=Path, default=Path("artifacts/transformer.pt"))
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    if args.corpus.resolve() == args.output.resolve():
        parser.error("the checkpoint must have a different path from the corpus")

    torch.set_num_threads(2)
    torch.manual_seed(42)
    text = args.corpus.read_text(encoding="utf-8")
    train_end = len(text) * 8 // 10
    validation_end = len(text) * 9 // 10
    train_text = text[:train_end]
    validation_text = text[train_end:validation_end]
    test_text = text[validation_end:]
    context_length = 32
    if len(train_text) <= context_length or min(len(validation_text), len(test_text)) < 2:
        parser.error("corpus is too short for a 32-character context and an 80/10/10 split")

    unknown_character = "\ufffd"
    tokenizer = CharacterTokenizer(train_text, unknown_character=unknown_character)
    train, validation, test = (
        torch.tensor(tokenizer.encode(split), dtype=torch.long)
        for split in (train_text, validation_text, test_text)
    )
    print(f"Characters by split: train={len(train)}, validation={len(validation)}, test={len(test)}")

    model_config = dict(
        vocab_size=tokenizer.vocab_size,
        model_dim=64,
        num_heads=4,
        feed_forward_dim=256,
        max_sequence_length=context_length,
    )
    model = DecoderOnlyTransformer(**model_config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    batch_size = 32
    initial_validation_loss = evaluate(model, validation, batch_size)
    print(f"Initial validation loss: {initial_validation_loss:.6f}", flush=True)

    best_validation_loss = float("inf")
    best_weights = None
    best_step = 0
    model.train()
    for step in range(1, args.steps + 1):
        inputs, targets = sample_batch(train, batch_size, context_length)
        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        loss.backward()
        optimizer.step()

        if step % 100 == 0 or step == args.steps:
            validation_loss = evaluate(model, validation, batch_size)
            print(f"Step {step}: validation loss {validation_loss:.6f}", flush=True)
            if validation_loss < best_validation_loss:
                best_validation_loss = validation_loss
                best_weights = deepcopy(model.state_dict())
                best_step = step
            model.train()

    if best_weights is None:
        raise RuntimeError("Training ended without a finite validation loss.")
    model.load_state_dict(best_weights)
    test_loss = evaluate(model, test, batch_size)
    print(f"Best validation loss: {best_validation_loss:.6f} at step {best_step}")
    print(f"Held-out test loss: {test_loss:.6f}")

    checkpoint = {
        "model_config": model_config,
        "model_state": best_weights,
        "tokenizer_vocabulary": tokenizer.vocabulary,
        "unknown_character": unknown_character,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp_dir:
        staged_checkpoint = Path(temp_dir) / "checkpoint.pt"
        torch.save(checkpoint, staged_checkpoint)
        staged_checkpoint.replace(args.output)
    print(f"Saved model and tokenizer to {args.output}")


if __name__ == "__main__":
    main()
