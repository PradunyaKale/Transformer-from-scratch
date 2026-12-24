import argparse
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import torch

from seq2seq_data import make_pair_batch
from seq2seq_model import EncoderDecoderTransformer
from tokenizer import CharacterTokenizer
from train_reversal import train_step

DEFAULT_DATASET = Path("data/pairs.jsonl")
DEFAULT_STEPS = 1000
UNKNOWN_CHARACTER = "\ufffd"


def load_pairs(path: Path) -> list[tuple[str, str]]:
    pairs = {}
    with path.open(encoding="utf-8-sig") as dataset:
        for line_number, line in enumerate(dataset, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Line {line_number}: invalid JSON ({error.msg}).") from error
            if (
                not isinstance(row, dict)
                or not isinstance(row.get("input"), str)
                or not row["input"].strip()
                or not isinstance(row.get("output"), str)
            ):
                raise ValueError(f"Line {line_number}: expected a nonempty input string and an output string.")
            pairs[row["input"], row["output"]] = None
    return list(pairs)


def split_pairs(pairs: list[tuple[str, str]]) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    sources = list(dict.fromkeys(source for source, _ in pairs))
    if len(sources) < 2:
        raise ValueError("The dataset needs at least two distinct inputs for a train/test split.")
    Random(42).shuffle(sources)
    test_sources = set(sources[: max(1, round(len(sources) * 0.2))])
    train, test = [], []
    for pair in pairs:
        split = test if pair[0] in test_sources else train
        split.append(pair)
    return train, test


@dataclass(frozen=True)
class Prediction:
    text: str
    ended: bool
    contains_special_tokens: bool


@dataclass(frozen=True)
class EvaluationRow:
    source: str
    expected: str
    prediction: Prediction

    @property
    def matched(self) -> bool:
        return (
            self.prediction.ended
            and not self.prediction.contains_special_tokens
            and self.expected == self.prediction.text
        )


@dataclass
class TrainingResult:
    model: EncoderDecoderTransformer
    tokenizer: CharacterTokenizer
    config: dict[str, int]
    train_count: int
    rows: list[EvaluationRow]

    @property
    def match_count(self) -> int:
        return sum(row.matched for row in self.rows)


def generate_predictions(
    model: EncoderDecoderTransformer, tokenizer: CharacterTokenizer, sources: list[str]
) -> list[Prediction]:
    if any(not source.strip() for source in sources):
        raise ValueError("Enter a nonempty input.")
    if any(len(source) > model.max_sequence_length for source in sources):
        raise ValueError(f"Input exceeds the model's {model.max_sequence_length}-character limit.")
    ids = tokenizer.special_token_ids
    source_ids = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(tokenizer.encode(source), dtype=torch.long) for source in sources],
        batch_first=True,
        padding_value=ids["<pad>"],
    )
    generated = model.generate(
        source_ids,
        bos_id=ids["<bos>"],
        eos_id=ids["<eos>"],
        max_new_tokens=model.max_sequence_length,
    )
    predictions = []
    special_ids = set(ids.values())
    for tokens in generated[:, 1:].tolist():
        ended = ids["<eos>"] in tokens
        if ended:
            tokens = tokens[: tokens.index(ids["<eos>"])]
        predictions.append(Prediction(tokenizer.decode(tokens), ended, bool(special_ids.intersection(tokens))))
    return predictions


def train_and_evaluate(
    dataset: Path,
    steps: int = DEFAULT_STEPS,
    report: Callable[[int, float | None], None] | None = None,
) -> TrainingResult:
    if steps < 1:
        raise ValueError("Training steps must be positive.")
    pairs = load_pairs(dataset)
    train, test = split_pairs(pairs)
    torch.set_num_threads(2)
    torch.manual_seed(42)
    characters = {char for pair in train for text in pair for char in text}
    tokenizer = CharacterTokenizer(
        "".join(sorted(characters)), unknown_character=UNKNOWN_CHARACTER, add_sequence_tokens=True
    )
    context_length = max(32, max(max(len(source), len(target) + 1) for source, target in pairs))
    config = dict(
        source_vocab_size=tokenizer.vocab_size,
        target_vocab_size=tokenizer.vocab_size,
        pad_id=tokenizer.special_token_ids["<pad>"],
        model_dim=64,
        num_heads=4,
        feed_forward_dim=256,
        max_sequence_length=context_length,
    )
    model = EncoderDecoderTransformer(**config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    rng = Random(42)
    batch_size = min(32, len(train))
    for step in range(1, steps + 1):
        batch = make_pair_batch(rng.sample(train, batch_size), tokenizer)
        loss = train_step(model, optimizer, batch)
        if report is not None and (step == 1 or step % 25 == 0 or step == steps):
            report(step, loss)

    if report is not None:
        report(steps, None)
    model.eval()
    rows = []
    for start in range(0, len(test), 32):
        chunk = test[start : start + 32]
        predictions = generate_predictions(model, tokenizer, [source for source, _ in chunk])
        rows.extend(
            EvaluationRow(source, target, prediction)
            for (source, target), prediction in zip(chunk, predictions)
        )
    return TrainingResult(model, tokenizer, config, len(train), rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and test on a JSONL file of input/output pairs.")
    parser.add_argument("dataset", nargs="?", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--output", type=Path, default=Path("artifacts/pairs_transformer.pt"))
    args = parser.parse_args()
    if args.dataset.resolve() == args.output.resolve():
        parser.error("the checkpoint must have a different path from the dataset")

    def report(step: int, loss: float | None) -> None:
        if loss is None:
            print("Evaluating held-out inputs...", flush=True)
        elif step == 1 or step % 100 == 0 or step == args.steps:
            print(f"Step {step}: training loss {loss:.6f}", flush=True)

    try:
        result = train_and_evaluate(args.dataset, args.steps, report)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    total = len(result.rows)
    print(f"Pairs: {result.train_count} train, {total} test")
    print(f"Exact match: {result.match_count}/{total} ({result.match_count / total:.2%})")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp_dir:
        checkpoint = Path(temp_dir) / "checkpoint.pt"
        torch.save(
            {
                "model_config": result.config,
                "model_state": result.model.state_dict(),
                "tokenizer_vocabulary": result.tokenizer.vocabulary,
                "special_token_ids": result.tokenizer.special_token_ids,
                "unknown_character": UNKNOWN_CHARACTER,
            },
            checkpoint,
        )
        checkpoint.replace(args.output)
    print(f"Saved model and tokenizer to {args.output}")


if __name__ == "__main__":
    main()
