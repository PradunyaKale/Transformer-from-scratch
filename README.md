# Transformer from Scratch

Two small Transformers built in PyTorch with multi-head attention and sinusoidal positional encoding. The decoder-only model learns to continue text one character at a time. The encoder–decoder model learns to reverse an input string.

## Setup

Use Python 3.12. Run these commands in PowerShell from a directory where you want to clone the project. If you already have the repository, start in the project folder and skip the clone and `cd` commands.

```powershell
git clone https://github.com/PradunyaKale/Transformer-from-scratch.git
cd Transformer-from-scratch
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu -r requirements.txt
```

## Decoder-only Transformer

This model uses two decoder blocks, four attention heads, and a 32-character context.

### Verify the toy model

```powershell
.\.venv\Scripts\python.exe train_toy.py
```

The script trains on one fixed batch from `abcabc...`. It checks that all 12 next-character predictions are correct and that the prompt `ab` generates `abcabcabcabcab` in full, including the prompt.

### Download the corpus

Download [Tiny Shakespeare](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare) to the local `artifacts` directory. You can also pass your own UTF-8 text file to the training script.

```powershell
New-Item -ItemType Directory -Force artifacts | Out-Null
Invoke-WebRequest -Uri "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt" -OutFile "artifacts/tinyshakespeare.txt"
```

### Train and evaluate

```powershell
.\.venv\Scripts\python.exe train_corpus.py artifacts/tinyshakespeare.txt --steps 500 --output artifacts/transformer.pt
```

The script starts from fresh weights and splits the text into contiguous training (80%), validation (10%), and test (10%) sections before sampling any training batches. It builds the character vocabulary from the training section, trains with cross-entropy and AdamW, and checks validation loss every 100 steps and at the final step. It selects the trained weights with the lowest validation loss, evaluates them on the held-out test section, and saves the weights, model settings, and tokenizer vocabulary together.

Reference results for a 500-step CPU run on Tiny Shakespeare:

| Metric | Cross-entropy per character |
| --- | ---: |
| Initial validation loss | 4.2890 |
| Best validation loss | 2.0590 |
| Held-out test loss | 2.1213 |

### Generate text

```powershell
.\.venv\Scripts\python.exe generate_text.py artifacts/transformer.pt "To be" --tokens 40
```

The script loads the checkpoint and appends 40 characters to the prompt, choosing the highest-scoring character at each step. The model uses the most recent 32 characters as context. The checkpoint and downloaded corpus stay in the Git-ignored `artifacts` directory.

## Encoder–decoder Transformer

This model uses two encoder blocks and two decoder blocks. The decoder uses cross-attention to read the encoded source. The reversal script generates its own dataset of strings of 2–6 characters from `a`, `b`, and `c`, so it needs only the shared setup above.

### Train and evaluate on sequence reversal

```powershell
.\.venv\Scripts\python.exe train_reversal.py --steps 1200 --output artifacts/reversal_transformer.pt
```

The script first checks whether the model can overfit one fixed batch of eight examples. It then trains a fresh model with AdamW and cross-entropy, ignoring padded target tokens in the loss. The split contains 869 unique training sequences and 220 held-out sequences.

Evaluation runs automatically at the end of training. Each prediction starts from `<bos>` and generates one token at a time from the source and its own previous predictions. An exact match requires the full reversed string and `<eos>` at the correct position. The reference CPU run scored **8/8** on the fixed batch after 100 steps and **220/220** on the held-out set after 1,200 steps. The script saves the trained model and tokenizer vocabulary to `artifacts/reversal_transformer.pt`.

### Generate from the saved checkpoint

```powershell
.\.venv\Scripts\python.exe generate_reversal.py ccacbb --checkpoint artifacts/reversal_transformer.pt --show-tokens
```

For the held-out input `ccacbb`, the reference checkpoint prints `<bos>bbcacc<eos>`. Omit `--show-tokens` to print just `bbcacc`. The generator encodes the source once and stops at `<eos>` or the token limit. Use `--max-new-tokens` to set that limit explicitly, counting `<eos>` as one token.
