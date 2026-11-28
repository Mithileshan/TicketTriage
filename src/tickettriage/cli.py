"""Predict a ticket category with the validation-selected local model."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import joblib

from tickettriage.train import predict_category


def predict_selected(runtime: Path, text: str) -> dict:
    if not text.strip():
        raise ValueError("Ticket text must not be empty")
    selection = json.loads((runtime / "comparison" / "selection.json").read_text(encoding="utf-8"))
    name = selection["champion"]
    paths = {
        "baseline": ("baseline/baseline.joblib",),
        "balanced": ("comparison/balanced.joblib",),
        "transformer": ("transformer/manifest.json", "transformer/tuned.safetensors"),
    }
    if name not in paths:
        raise ValueError("Unknown model in selection record")
    for filename in paths[name]:
        digest = hashlib.sha256((runtime / filename).read_bytes()).hexdigest()
        if digest != selection["artifact_sha256"][filename]:
            raise ValueError(f"Selected artifact checksum mismatch: {filename}")
    if name in ("baseline", "balanced"):
        model = joblib.load(runtime / paths[name][0])
        prediction = predict_category(model, [text])[0]
    else:
        import torch

        from tickettriage.transformer import load_finetuned, probabilities

        torch.set_num_threads(4)
        model, tokenizer, labels = load_finetuned(runtime / "transformer", runtime / "encoder")
        scores = probabilities(model, tokenizer, [text])[0]
        index = scores.argmax()
        prediction = {
            "category": {"label": labels[index], "confidence": float(scores[index])},
            "urgency": None,
        }
    return {"model_version": name, "prediction": prediction}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, default=Path(".runtime"))
    parser.add_argument("--text", help="Ticket text. Omit to read standard input.")
    args = parser.parse_args()
    text = sys.stdin.read() if args.text is None else args.text
    try:
        print(json.dumps(predict_selected(args.runtime, text), indent=2))
    except (OSError, ValueError) as exception:
        parser.exit(2, f"{exception}\n")


if __name__ == "__main__":
    main()
