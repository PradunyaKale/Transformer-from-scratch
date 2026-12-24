from pathlib import Path
from queue import Empty, Queue
from threading import Thread
import tkinter as tk
from tkinter import filedialog, ttk

from train_pairs import (
    DEFAULT_DATASET,
    DEFAULT_STEPS,
    TrainingResult,
    generate_predictions,
    train_and_evaluate,
)


class PairsApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.result: TrainingResult | None = None
        self.events = Queue()
        self.dataset = tk.StringVar(value=str(DEFAULT_DATASET))
        self.steps = tk.StringVar(value=str(DEFAULT_STEPS))
        self.status = tk.StringVar(value="Choose a JSONL file, then train and test.")
        self.score = tk.StringVar(value="Exact match: —")
        self.counts = tk.StringVar()
        self.prediction_status = tk.StringVar()

        root.title("Transformer Pair Trainer")
        root.geometry("1000x760")
        root.minsize(760, 660)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(0, weight=1)

        style = ttk.Style(root)
        style.configure("Title.TLabel", font=("Segoe UI", 22, "bold"))
        style.configure("Metric.TLabel", font=("Segoe UI", 16, "bold"))
        style.configure("Treeview", rowheight=26)

        body = ttk.Frame(root, padding=20)
        body.grid(sticky="nsew")
        body.columnconfigure(0, weight=1)
        body.rowconfigure(2, weight=1)
        ttk.Label(body, text="Transformer Pair Trainer", style="Title.TLabel").grid(sticky="w")

        dataset_panel = ttk.LabelFrame(body, text="Dataset and training", padding=12)
        dataset_panel.grid(row=1, sticky="ew", pady=(12, 10))
        dataset_panel.columnconfigure(1, weight=1)
        ttk.Label(dataset_panel, text="JSONL file").grid(row=0, column=0, sticky="w")
        ttk.Entry(dataset_panel, textvariable=self.dataset).grid(
            row=0, column=1, columnspan=2, sticky="ew", padx=8
        )
        ttk.Button(dataset_panel, text="Browse…", command=self._browse).grid(row=0, column=3)
        ttk.Label(dataset_panel, text="Training steps").grid(row=1, column=0, sticky="w", pady=8)
        ttk.Spinbox(dataset_panel, from_=1, to=100000, width=9, textvariable=self.steps).grid(
            row=1, column=1, sticky="w", padx=8
        )
        self.train_button = ttk.Button(dataset_panel, text="Train and test", command=self._start)
        self.train_button.grid(row=1, column=3, sticky="e")
        self.progress = ttk.Progressbar(dataset_panel, mode="determinate")
        self.progress.grid(row=2, columnspan=4, sticky="ew")
        ttk.Label(dataset_panel, textvariable=self.status, wraplength=680).grid(
            row=3, columnspan=4, sticky="w", pady=(6, 0)
        )

        evaluation = ttk.LabelFrame(body, text="Held-out evaluation", padding=12)
        evaluation.grid(row=2, sticky="nsew")
        evaluation.columnconfigure(0, weight=1)
        evaluation.rowconfigure(2, weight=1)
        ttk.Label(evaluation, textvariable=self.score, style="Metric.TLabel").grid(sticky="w")
        ttk.Label(evaluation, textvariable=self.counts).grid(row=1, sticky="w", pady=(2, 8))
        self.table = ttk.Treeview(
            evaluation, columns=("input", "expected", "predicted", "match"), show="headings", height=6
        )
        for column, title, width in (
            ("input", "Input", 230),
            ("expected", "Expected output", 200),
            ("predicted", "Model output", 200),
            ("match", "Exact match", 105),
        ):
            self.table.heading(column, text=title)
            self.table.column(column, width=width, stretch=column != "match")
        self.table.grid(row=2, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(evaluation, orient="vertical", command=self.table.yview)
        scrollbar.grid(row=2, column=1, sticky="ns")
        self.table.configure(yscrollcommand=scrollbar.set)

        prediction = ttk.LabelFrame(body, text="Try an input", padding=12)
        prediction.grid(row=3, sticky="ew", pady=(10, 0))
        prediction.columnconfigure(0, weight=1)
        prediction.columnconfigure(1, weight=1)
        ttk.Label(prediction, text="Input text").grid(row=0, column=0, sticky="w")
        ttk.Label(prediction, text="Model output").grid(row=0, column=1, sticky="w", padx=(10, 0))
        self.source = tk.Text(prediction, height=3, width=30, wrap="word", font=("Segoe UI", 11))
        self.source.grid(row=1, column=0, sticky="ew", pady=4)
        self.source.insert("1.0", "27 March 2026")
        self.output = tk.Text(
            prediction, height=3, width=30, wrap="word", font=("Segoe UI", 11), state="disabled"
        )
        self.output.grid(row=1, column=1, sticky="ew", padx=(10, 0), pady=4)
        self.generate_button = ttk.Button(prediction, text="Generate", command=self._generate, state="disabled")
        self.generate_button.grid(row=2, column=0, sticky="w")
        ttk.Label(prediction, textvariable=self.prediction_status, wraplength=460).grid(
            row=2, column=1, sticky="w", padx=(10, 0)
        )

        root.after(100, self._poll)

    def _browse(self) -> None:
        selected = filedialog.askopenfilename(filetypes=[("JSON Lines", "*.jsonl"), ("All files", "*.*")])
        if selected:
            self.dataset.set(selected)

    def _start(self) -> None:
        try:
            steps = int(self.steps.get())
            if steps < 1:
                raise ValueError
        except ValueError:
            self.status.set("Enter a positive whole number for training steps.")
            return
        dataset = Path(self.dataset.get())
        self.train_button.configure(state="disabled")
        self.generate_button.configure(state="disabled")
        self.progress.configure(maximum=steps, value=0)
        self.status.set(f"Reading {dataset.name}…")
        Thread(target=self._train, args=(dataset, steps), daemon=True).start()

    def _train(self, dataset: Path, steps: int) -> None:
        def report(step: int, loss: float | None) -> None:
            self.events.put(("progress", (step, steps, loss)))

        try:
            result = train_and_evaluate(dataset, steps, report)
        except Exception as error:
            self.events.put(("error", str(error)))
        else:
            self.events.put(("result", result))

    def _poll(self) -> None:
        try:
            while True:
                event, payload = self.events.get_nowait()
                if event == "progress":
                    step, steps, loss = payload
                    self.progress.configure(value=step)
                    message = (
                        "Evaluating held-out inputs…" if loss is None
                        else f"Training step {step:,} of {steps:,}  |  Loss {loss:.4f}"
                    )
                    self.status.set(message)
                    continue
                if event == "error":
                    self.status.set(f"Training failed: {payload}")
                else:
                    self._show_result(payload)
                self.train_button.configure(state="normal")
                self.generate_button.configure(state="normal" if self.result else "disabled")
        except Empty:
            pass
        self.root.after(100, self._poll)

    def _show_result(self, result: TrainingResult) -> None:
        self.result = result
        total = len(result.rows)
        matches = result.match_count
        self.score.set(f"Exact match: {matches / total:.1%}")
        self.counts.set(
            f"Train: {result.train_count:,}   Test: {total:,}   "
            f"Matched: {matches:,}   Mismatched: {total - matches:,}"
        )
        self.table.delete(*self.table.get_children())
        for row in result.rows:
            self.table.insert(
                "", "end", values=(row.source, row.expected, row.prediction.text, "Yes" if row.matched else "No")
            )
        self._set_output("")
        self.prediction_status.set("")
        self.status.set("Training and evaluation complete. You can now generate an output.")

    def _set_output(self, text: str) -> None:
        self.output.configure(state="normal")
        self.output.delete("1.0", "end")
        self.output.insert("1.0", text)
        self.output.configure(state="disabled")

    def _generate(self) -> None:
        if self.result is None:
            return
        source = self.source.get("1.0", "end-1c")
        try:
            prediction = generate_predictions(self.result.model, self.result.tokenizer, [source])[0]
        except ValueError as error:
            self._set_output("")
            self.prediction_status.set(str(error))
            return
        self._set_output(prediction.text)
        self.prediction_status.set("" if prediction.ended else "Reached the token limit before EOS.")


if __name__ == "__main__":
    window = tk.Tk()
    PairsApp(window)
    window.mainloop()
