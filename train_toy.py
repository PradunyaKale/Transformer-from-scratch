import torch
from torch import nn

from data import sample_batch
from model import DecoderOnlyTransformer
from tokenizer import CharacterTokenizer


def main() -> None:
    # One CPU thread avoids parallelism overhead for this tiny batch.
    torch.set_num_threads(1)
    torch.manual_seed(42)

    text = "abc" * 100
    tokenizer = CharacterTokenizer(text)
    tokens = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    inputs, targets = sample_batch(tokens, batch_size=2, sequence_length=6)
    flat_targets = targets.flatten()

    model = DecoderOnlyTransformer(vocab_size=tokenizer.vocab_size)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)

    with torch.no_grad():
        initial_loss = loss_fn(model(inputs).flatten(0, 1), flat_targets).item()
    print(f"Initial cross-entropy: {initial_loss:.6f}")

    num_steps = 50
    model.train()
    for _ in range(num_steps):
        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        loss = loss_fn(logits.flatten(0, 1), flat_targets)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        logits = model(inputs)
        final_loss = loss_fn(logits.flatten(0, 1), flat_targets).item()
        correct = (logits.argmax(dim=-1) == targets).sum().item()

    print(f"Cross-entropy after {num_steps} steps: {final_loss:.6f}")
    print(f"Correct next characters: {correct}/{targets.numel()}")
    if not (final_loss < min(initial_loss, 0.01) and correct == targets.numel()):
        raise RuntimeError("Expected loss below 0.01 and every toy-batch prediction to be correct.")

    prompt = "ab"
    expected_continuation = "cabcabcabcab"
    prompt_ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long)
    generated_ids = model.generate(prompt_ids, max_new_tokens=len(expected_continuation))
    generated = tokenizer.decode(generated_ids[0].tolist())
    print(f"Generation from {prompt!r}: {generated!r}")
    if generated != prompt + expected_continuation:
        raise RuntimeError(f"Expected generation to produce {prompt + expected_continuation!r}.")


if __name__ == "__main__":
    main()
