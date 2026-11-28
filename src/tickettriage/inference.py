"""Load a verified local predictor and share its input and output formats."""

import hashlib
import json
from pathlib import Path

import joblib

from tickettriage.train import predict_category

MAX_TICKET_LENGTH = 10_000
MODEL_FILES = {
    "baseline": ("baseline/baseline.joblib",),
    "balanced": ("comparison/balanced.joblib",),
    "transformer": ("transformer/manifest.json", "transformer/tuned.safetensors"),
}


def validate_text(text: object) -> str:
    if not isinstance(text, str):
        raise ValueError("Ticket text must be a string.")
    if not text.strip():
        raise ValueError("Ticket text must not be empty.")
    if len(text) > MAX_TICKET_LENGTH:
        raise ValueError(f"Ticket text must be at most {MAX_TICKET_LENGTH} characters.")
    return text


def load_selected(runtime: Path):
    selection = json.loads((runtime / "comparison" / "selection.json").read_text(encoding="utf-8"))
    name = selection["champion"]
    if name not in MODEL_FILES:
        raise ValueError("Unknown model in selection record")
    for filename in MODEL_FILES[name]:
        digest = hashlib.sha256((runtime / filename).read_bytes()).hexdigest()
        if digest != selection["artifact_sha256"][filename]:
            raise ValueError(f"Selected artifact checksum mismatch: {filename}")
    if name in ("baseline", "balanced"):
        model = joblib.load(runtime / MODEL_FILES[name][0])
        return name, lambda texts: predict_category(model, texts)

    import torch

    from tickettriage.transformer import load_finetuned, probabilities

    torch.set_num_threads(4)
    model, tokenizer, labels = load_finetuned(runtime / "transformer", runtime / "encoder")

    def predict(texts):
        responses = []
        for scores in probabilities(model, tokenizer, texts):
            index = scores.argmax()
            responses.append({
                "category": {"label": labels[index], "confidence": float(scores[index])},
                "urgency": None,
            })
        return responses

    return name, predict
