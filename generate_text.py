import argparse
from pathlib import Path

import torch

from model import DecoderOnlyTransformer
from tokenizer import CharacterTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate text from a trained Transformer.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("prompt")
    parser.add_argument("--tokens", type=int, default=80)
    args = parser.parse_args()
    if not args.prompt or args.tokens < 0:
        parser.error("provide a nonempty prompt and a nonnegative token count")

    torch.set_num_threads(2)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    tokenizer = CharacterTokenizer(
        checkpoint["tokenizer_vocabulary"], unknown_character=checkpoint["unknown_character"]
    )
    model = DecoderOnlyTransformer(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    prompt_ids = torch.tensor([tokenizer.encode(args.prompt)], dtype=torch.long)
    generated = model.generate(prompt_ids, max_new_tokens=args.tokens)
    continuation = generated[0, prompt_ids.size(1) :].tolist()
    print(args.prompt + tokenizer.decode(continuation))


if __name__ == "__main__":
    main()
