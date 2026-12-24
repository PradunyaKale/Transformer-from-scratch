# Transformer from Scratch

Two small Transformers built in PyTorch. The decoder-only model learns to continue text one character at a time. The encoder–decoder model learns to transform source text into target text, with examples for sequence reversal and date normalization. A Streamlit dashboard trains, evaluates, and runs the encoder–decoder on custom text pairs.

## Streamlit screenshots

**Dataset upload and training controls**

![Streamlit dashboard with a JSONL dataset uploaded and training controls visible](docs/images/streamlit-training.png)

**Held-out evaluation and generation**

![Streamlit dashboard showing exact-match metrics, individual test results, and a generated date](docs/images/streamlit-evaluation.png)

The screenshots show a run on a separately uploaded dataset, `pairs_combined.jsonl`. That run matched 4,531 of 4,800 held-out pairs (94.4%). The bundled sample and its reference results are documented below.

## Setup

Use Python 3.12. Run these commands in PowerShell from a directory where you want to clone the project. If you already have the repository, start in the project folder and skip the clone and `cd` commands.

```powershell
git clone https://github.com/PradunyaKale/Transformer-from-scratch.git
cd Transformer-from-scratch
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu -r requirements.txt
```

## Project methodology

| Stage | Decoder-only | Encoder–decoder |
| --- | --- | --- |
| Prepare data | Encode text as character IDs and create input windows with targets shifted one position ahead. The corpus run keeps contiguous 80/10/10 training, validation, and test sections. | Encode source and target text separately. Start the decoder input with `BOS`, end the labels with `EOS`, and pad batches with `PAD`. The JSONL workflow assigns distinct inputs to an approximately 80/20 train/test split. Repeated inputs stay together. |
| Build the model | Add sinusoidal positions to learned token embeddings, then apply two causal decoder blocks and project to vocabulary logits. | Embed both sequences. Two encoder blocks attend to the source, and two decoder blocks combine causal target self-attention with cross-attention over the source. A projection produces target-vocabulary logits. |
| Train | Fit the model with AdamW and next-character cross-entropy. For the corpus run, use validation loss to select the checkpoint. | Fit with AdamW and cross-entropy over the target sequence, excluding padding from the loss. Only the training pairs supply weight updates and vocabulary characters in the JSONL workflow. |
| Evaluate and generate | Measure cross-entropy on the held-out corpus. For generation, append one predicted character at a time. | Encode each held-out source once and generate from `BOS`. Count an exact match when the entire output matches the label and generation ends with `EOS` at the correct position. |

Inspect the token IDs and shifted labels in both toy pipelines:

```powershell
.\.venv\Scripts\python.exe data.py
.\.venv\Scripts\python.exe seq2seq_data.py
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

## Train on your own input–output pairs

Each line of a UTF-8 JSONL file is one JSON object with a nonempty `input` string and an `output` string. The included [sample](data/pairs.jsonl) contains 336 date-normalization examples for days 1–28 in 2026. To keep your own dataset local, save it under `data/local/`, which Git ignores. You can upload or pass its path to the same workflow.

```jsonl
{"input":"27 March 2026","output":"2026-03-27"}
{"input":"5 April 2026","output":"2026-04-05"}
```

Provide one file for training and testing. The trainer creates both splits from that file and requires at least two distinct inputs. The bundled sample splits into 269 training and 67 test pairs. Its held-out result measures performance on the date range and input format represented in the sample.

Launch the browser interface with Streamlit from the project folder:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-ui.txt
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py --server.address 127.0.0.1
```

Open [http://127.0.0.1:8501](http://127.0.0.1:8501) if the browser does not open automatically. Press `Ctrl+C` in PowerShell to stop the server.

The Tkinter desktop interface is also available:

```powershell
.\.venv\Scripts\python.exe pairs_ui.py
```

1. Upload a JSONL file in Streamlit, pick one in the desktop app, or use the default `data/pairs.jsonl`. Leave the sample at 1,000 training steps for the reference run.
2. Click **Train and test**. The app splits distinct inputs roughly 80/20, keeps all rows for the same input together, and builds the vocabulary from the training split. After training, it displays the exact-match percentage, counts, and predictions for each test pair.
3. Enter text and click **Generate** to try the model from the current session. With the sample data, `27 March 2026` generates `2026-03-27`.

Exact match requires the entire generated output to equal the expected text, including case and whitespace, with `EOS` at the end. The reference run correctly predicted **67 of 67** held-out sample pairs.

To train and evaluate from PowerShell instead, run the command below. It prints the metrics and saves a checkpoint to `artifacts/pairs_transformer.pt`.

```powershell
.\.venv\Scripts\python.exe train_pairs.py data/pairs.jsonl --steps 1000
```

## File hierarchy

```text
Transformer-from-scratch/
├── attention.py             # Scaled dot-product, multi-head, and cross-attention
├── embeddings.py            # Token embeddings and sinusoidal positions
├── tokenizer.py             # Character IDs and special tokens
├── data.py                  # Decoder-only next-character batches
├── decoder.py               # Decoder-only block
├── model.py                 # Decoder-only Transformer
├── train_toy.py              # Decoder-only fixed-batch check
├── train_corpus.py           # Decoder-only corpus training and evaluation
├── generate_text.py          # Decoder-only checkpoint generation
├── seq2seq_data.py           # Paired batches and reversal examples
├── seq2seq_blocks.py         # Encoder and encoder–decoder blocks
├── seq2seq_model.py          # Encoder–decoder Transformer and greedy generation
├── train_reversal.py         # Reversal training and held-out evaluation
├── generate_reversal.py      # Generation from a trained reversal checkpoint
├── train_pairs.py            # JSONL loading, training, and exact-match evaluation
├── streamlit_app.py          # Browser UI for custom pairs
├── pairs_ui.py               # Tkinter desktop UI for custom pairs
├── requirements.txt          # PyTorch dependency
├── requirements-ui.txt       # Streamlit dependency
├── data/
│   ├── pairs.jsonl           # Tracked sample dataset
│   ├── dates.jsonl           # Local date dataset, ignored
│   └── local/                # Optional private datasets, ignored
├── docs/images/              # Screenshots used in this README
├── artifacts/                # Downloaded corpus and checkpoints, ignored
├── ss/                       # Raw screenshots, ignored
├── .gitignore                # Local-only paths and generated files
└── README.md
```
