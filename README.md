# Transformer from Scratch

A small decoder-only Transformer that learns to predict the next character. The model implements causal multi-head attention and sinusoidal positional encoding in PyTorch. It uses two decoder blocks, four attention heads, and a 32-character context.

## Setup

Use Python 3.12. Run these commands in PowerShell from a directory where you want to clone the project. If you already have the repository, start in the project folder and skip the clone and `cd` commands.

```powershell
git clone https://github.com/PradunyaKale/Transformer-from-scratch.git
cd Transformer-from-scratch
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu -r requirements.txt
```

## Verify the toy model

```powershell
.\.venv\Scripts\python.exe train_toy.py
```

The script trains on one fixed batch from `abcabc...`. It checks that all 12 next-character predictions are correct and that the prompt `ab` generates `abcabcabcabcab` in full, including the prompt.

## Download the corpus

Download [Tiny Shakespeare](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare) to the local `artifacts` directory. You can also pass your own UTF-8 text file to the training script.

```powershell
New-Item -ItemType Directory -Force artifacts | Out-Null
Invoke-WebRequest -Uri "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt" -OutFile "artifacts/tinyshakespeare.txt"
```

## Train and evaluate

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

## Generate text

```powershell
.\.venv\Scripts\python.exe generate_text.py artifacts/transformer.pt "To be" --tokens 40
```

The script loads the checkpoint and appends 40 characters to the prompt, choosing the highest-scoring character at each step. The model uses the most recent 32 characters as context. The checkpoint and downloaded corpus stay in the Git-ignored `artifacts` directory.
