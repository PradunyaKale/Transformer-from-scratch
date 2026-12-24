import argparse
from pathlib import Path
import sys

import torch

from seq2seq_model import EncoderDecoderTransformer
from tokenizer import CharacterTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Reverse a string with the trained Transformer.")
    parser.add_argument("source", help="Input string using the checkpoint's character vocabulary")
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/reversal_transformer.pt"))
    parser.add_argument("--max-new-tokens", type=int, help="Token limit, including EOS")
    parser.add_argument("--show-tokens", action="store_true", help="Include BOS and EOS in the output")
    args = parser.parse_args()
    if not args.source:
        parser.error("provide a nonempty source string")

    torch.set_num_threads(2)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    tokenizer = CharacterTokenizer(checkpoint["tokenizer_vocabulary"], add_sequence_tokens=True)
    if tokenizer.special_token_ids != checkpoint["special_token_ids"]:
        parser.error("the checkpoint's special token IDs do not match the tokenizer")

    model = EncoderDecoderTransformer(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    if len(args.source) > model.max_sequence_length:
        parser.error(f"source cannot exceed {model.max_sequence_length} characters")
    try:
        source_ids = torch.tensor([tokenizer.encode(args.source)], dtype=torch.long)
    except KeyError as error:
        parser.error(f"character {error.args[0]!r} is outside the checkpoint vocabulary")

    max_new_tokens = args.max_new_tokens
    if max_new_tokens is None:
        max_new_tokens = min(len(args.source) + 1, model.max_sequence_length)
    if not 1 <= max_new_tokens <= model.max_sequence_length:
        parser.error(f"--max-new-tokens must be between 1 and {model.max_sequence_length}")

    bos_id = tokenizer.special_token_ids["<bos>"]
    eos_id = tokenizer.special_token_ids["<eos>"]
    tokens = model.generate(
        source_ids, bos_id=bos_id, eos_id=eos_id, max_new_tokens=max_new_tokens
    )[0].tolist()
    reached_eos = tokens[-1] == eos_id
    if args.show_tokens:
        print(tokenizer.decode(tokens))
    else:
        print(tokenizer.decode(tokens[1:-1] if reached_eos else tokens[1:]))
    if not reached_eos:
        print("Reached the token limit before EOS.", file=sys.stderr)


if __name__ == "__main__":
    main()
