"""Select on validation, then compare frozen candidates on the publisher's test set."""

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, log_loss

from tickettriage.data import CATEGORIES, load_splits, write_split_manifest
from tickettriage.train import fit_baseline
from tickettriage.transformer import load_finetuned, probabilities

SEED = 42
CANDIDATE_ORDER = ("baseline", "balanced", "transformer")


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def expected_calibration_error(expected, actual, confidence):
    """Compute a top-label ECE with ten equal-width confidence bins."""
    bins = np.minimum((confidence * 10).astype(int), 9)
    correct = np.asarray(expected) == np.asarray(actual)
    error = 0.0
    for index in np.unique(bins):
        in_bin = bins == index
        error += in_bin.mean() * abs(correct[in_bin].mean() - confidence[in_bin].mean())
    return float(error)


def evaluate(tickets, labels, predict, all_labels):
    texts = [item.text for item in tickets]
    expected = [item.category for item in tickets]
    scores = predict(texts)
    actual = np.asarray(labels)[scores.argmax(1)]
    details = classification_report(
        expected, actual, labels=list(all_labels), output_dict=True, zero_division=0,
    )
    metrics = {
        "accuracy": accuracy_score(expected, actual),
        "macro_f1": f1_score(expected, actual, labels=list(all_labels), average="macro", zero_division=0),
        "weighted_f1": f1_score(expected, actual, labels=list(all_labels), average="weighted", zero_division=0),
        "macro_precision": details["macro avg"]["precision"],
        "macro_recall": details["macro avg"]["recall"],
        "confidence_ece_10_bins": expected_calibration_error(expected, actual, scores.max(1)),
        "class_details": {label: details[label] for label in all_labels},
        "confusion_labels": list(all_labels),
        "confusion_matrix": confusion_matrix(expected, actual, labels=list(all_labels)).tolist(),
    }
    supported = np.isin(expected, labels)
    supported_expected = np.asarray(expected)[supported]
    if supported.any():
        metrics["supported_only"] = {
            "count": int(supported.sum()),
            "accuracy": accuracy_score(supported_expected, actual[supported]),
            "macro_f1": f1_score(supported_expected, actual[supported], average="macro", zero_division=0),
            "log_loss": log_loss(supported_expected, scores[supported], labels=list(labels)),
        }
    return metrics


def timed_predictions(predict, tickets):
    for ticket in tickets[:5]:
        predict([ticket.text])
    elapsed = []
    for ticket in tickets[:32]:
        start = time.perf_counter()
        predict([ticket.text])
        elapsed.append((time.perf_counter() - start) * 1000)
    return {
        "batch_size": 1, "samples": len(elapsed), "warmup": 5,
        "p50_ms": float(np.percentile(elapsed, 50)),
        "p95_ms": float(np.percentile(elapsed, 95)),
    }


def load_candidates(root):
    baseline_path = root / "baseline" / "baseline.joblib"
    baseline_manifest = json.loads((baseline_path.parent / "manifest.json").read_text(encoding="utf-8"))
    if checksum(baseline_path) != baseline_manifest["files"][baseline_path.name]:
        raise ValueError("Baseline artifact checksum mismatch")
    baseline = joblib.load(baseline_path)
    balanced = joblib.load(root / "comparison" / "balanced.joblib")
    transformer, tokenizer, labels = load_finetuned(root / "transformer", root / "encoder")
    return {
        "baseline": (baseline.classes_.tolist(), baseline.predict_proba),
        "balanced": (balanced.classes_.tolist(), balanced.predict_proba),
        "transformer": (labels, lambda texts: probabilities(transformer, tokenizer, texts)),
    }


def run(stage, root):
    torch.set_num_threads(4)
    comparison = root / "comparison"
    comparison.mkdir(parents=True, exist_ok=True)
    splits = load_splits(root / "source", SEED)
    split_path = comparison / "splits.json"
    write_split_manifest(split_path, splits, SEED)
    for candidate in ("baseline", "transformer"):
        if split_path.read_bytes() != (root / candidate / "splits.json").read_bytes():
            raise ValueError(f"Split differs from {candidate} artifact")

    selection_path = comparison / "selection.json"
    test_path = comparison / "test.json"
    if stage == "select":
        if test_path.exists():
            raise ValueError("Model selection is frozen after official test scoring")
        model = fit_baseline(splits.train, SEED, class_weight="balanced")
        joblib.dump(model, comparison / "balanced.joblib")

    pinned_files = [
        split_path, root / "baseline" / "baseline.joblib", comparison / "balanced.joblib",
        root / "transformer" / "tuned.safetensors", root / "transformer" / "manifest.json",
    ]
    hashes = {path.relative_to(root).as_posix(): checksum(path) for path in pinned_files}
    if stage != "select":
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
        if hashes != selection["artifact_sha256"]:
            raise ValueError("Frozen model or split artifact changed after validation selection")
    candidates = load_candidates(root)

    if stage == "select":
        validation = {
            name: evaluate(splits.validation, labels, predict, labels)
            for name, (labels, predict) in candidates.items()
        }
        champion = max(CANDIDATE_ORDER, key=lambda name: validation[name]["macro_f1"])
        report = {
            "champion": champion,
            "criterion": "validation macro F1; ties prefer baseline, balanced, then transformer",
            "calibration": "audit only; raw confidences retained",
            "validation": validation,
            "artifact_sha256": hashes,
        }
        selection_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return {"champion": champion, "validation_macro_f1": {
            name: metrics["macro_f1"] for name, metrics in validation.items()
        }}

    result = {
        "champion": selection["champion"], "selection_sha256": checksum(selection_path),
        "hardware": platform.processor(), "pytorch_cpu_threads": torch.get_num_threads(),
        "test": {},
    }
    for name, (labels, predict) in candidates.items():
        metrics = evaluate(splits.test, labels, predict, CATEGORIES)
        metrics["latency"] = timed_predictions(predict, splits.test)
        result["test"][name] = metrics
    test_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return {"champion": result["champion"], "test_macro_f1": {
        name: metrics["macro_f1"] for name, metrics in result["test"].items()
    }}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "test"))
    parser.add_argument("--runtime", type=Path, default=Path(".runtime"))
    args = parser.parse_args()
    print(json.dumps(run(args.stage, args.runtime), indent=2))


if __name__ == "__main__":
    main()
