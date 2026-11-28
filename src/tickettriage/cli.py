"""Predict a ticket category with the validation-selected local model."""

import argparse
import json
import sys
from pathlib import Path

from tickettriage.inference import load_selected, validate_text


def predict_selected(runtime: Path, text: str) -> dict:
    text = validate_text(text)
    name, predict = load_selected(runtime)
    return {"model_version": name, "prediction": predict([text])[0]}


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
