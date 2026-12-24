from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import streamlit as st

from train_pairs import DEFAULT_DATASET, DEFAULT_STEPS, generate_predictions, train_and_evaluate


@st.cache_resource
def training_lock():
    return Lock()


def train(dataset: Path, steps: int):
    status = st.empty()
    progress = st.progress(0)

    def report(step: int, loss: float | None) -> None:
        progress.progress(step / steps)
        if loss is None:
            status.info("Evaluating held-out inputs…")
        else:
            status.caption(f"Step {step:,} of {steps:,} · Training loss {loss:.4f}")

    status.caption("Reading dataset…")
    try:
        return train_and_evaluate(dataset, steps, report)
    finally:
        status.empty()
        progress.empty()


def main() -> None:
    st.set_page_config(page_title="Transformer Pair Trainer", layout="wide")
    st.html("""
        <style>
          .pair-hero {
            background: linear-gradient(115deg, #14263f 0%, #164958 100%);
            color: #f8fafc; border-radius: 20px; padding: 1.75rem 2rem;
            margin: 0 0 .75rem;
          }
          .pair-hero h1 { color: inherit; font-size: clamp(1.8rem, 4vw, 2.5rem); padding: 0; }
          .pair-hero p { color: #d4e4eb; margin: .45rem 0 0; }
        </style>
        <header class="pair-hero">
          <h1>Transformer Pair Trainer</h1>
          <p>Train an encoder–decoder on your text pairs and try it on new inputs.</p>
        </header>
    """)

    with st.container(border=True):
        st.subheader("Dataset and training")
        dataset_column, steps_column = st.columns([3, 1])
        with dataset_column:
            upload = st.file_uploader(
                "Upload a JSONL dataset", type=["jsonl"],
                help='Each line must contain an "input" string and an "output" string.',
            )
            dataset_name = upload.name if upload is not None else DEFAULT_DATASET.as_posix()
            if upload is None:
                st.caption(f"Using the bundled date sample · {dataset_name}")
        with steps_column:
            steps = st.number_input("Training steps", min_value=1, value=DEFAULT_STEPS, step=100)
            st.caption("Train / test split: about 80 / 20 by distinct input")
            run = st.button("Train and test", type="primary")

        if run:
            lock = training_lock()
            if not lock.acquire(blocking=False):
                st.info("Another training run is active. Try again when it finishes.")
            else:
                try:
                    if upload is None:
                        result = train(Path(__file__).parent / DEFAULT_DATASET, steps)
                    else:
                        with TemporaryDirectory() as directory:
                            dataset = Path(directory) / "upload.jsonl"
                            dataset.write_bytes(upload.getvalue())
                            result = train(dataset, steps)
                    st.session_state["training_result"] = (dataset_name, steps, result)
                    st.session_state.pop("prediction", None)
                except (OSError, ValueError, RuntimeError) as error:
                    st.error(f"Training could not finish: {error}")
                finally:
                    lock.release()

    trained = st.session_state.get("training_result")
    evaluation, inference = st.columns([3, 2])
    with evaluation, st.container(border=True):
        st.subheader("Held-out evaluation")
        if trained is None:
            st.caption("Click Train and test to see exact-match scores and predictions here.")
        else:
            trained_name, trained_steps, result = trained
            total = len(result.rows)
            matches = result.match_count
            st.caption(f"{trained_name} · {trained_steps:,} training steps · {result.train_count:,} training pairs")
            accuracy, matched, mismatched = st.columns(3)
            accuracy.metric("Exact match", f"{matches / total:.1%}")
            matched.metric("Matched", f"{matches:,} / {total:,}")
            mismatched.metric("Mismatched", f"{total - matches:,}")
            st.dataframe(
                [
                    {
                        "Input": row.source,
                        "Expected output": row.expected,
                        "Model output": row.prediction.text,
                        "Exact match": "Yes" if row.matched else "No",
                    }
                    for row in result.rows
                ],
                hide_index=True,
                height=320,
            )

    with inference, st.container(border=True):
        st.subheader("Try the trained model")
        with st.form("inference"):
            source = st.text_area("Input text", value="27 March 2026", height=120)
            generate = st.form_submit_button("Generate", type="primary", disabled=trained is None)
        if generate and trained is not None:
            _, _, result = trained
            try:
                prediction = generate_predictions(result.model, result.tokenizer, [source])[0]
                st.session_state["prediction"] = prediction
            except ValueError as error:
                st.session_state.pop("prediction", None)
                st.error(str(error))
        if "prediction" in st.session_state:
            prediction = st.session_state["prediction"]
            st.caption("Model output")
            st.code(prediction.text, language=None, wrap_lines=True)
            if not prediction.ended:
                st.warning("Reached the token limit before EOS.")


if __name__ == "__main__":
    main()
