"""Select on validation, then compare frozen candidates on the publisher's test set."""

import argparse
import hashlib
import json
import platform
import time
from collections import Counter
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
FROZEN_FILES = (
    "comparison/splits.json",
    "baseline/baseline.joblib",
    "comparison/balanced.joblib",
    "transformer/tuned.safetensors",
    "transformer/manifest.json",
)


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

    hashes = {name: checksum(root / name) for name in FROZEN_FILES}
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


def verify_confusion_metrics(metrics, expected_counts):
    """Recompute classification metrics using stored test counts, without inference."""
    labels = list(expected_counts)
    matrix = np.asarray(metrics["confusion_matrix"])
    if metrics["confusion_labels"] != labels or matrix.shape != (len(labels), len(labels)):
        raise ValueError("Confusion matrix label order or dimensions do not match")
    if matrix.dtype.kind not in "iu" or (matrix < 0).any():
        raise ValueError("Confusion counts must be nonnegative integers")
    observed = matrix.sum(axis=1)
    if not np.array_equal(observed, list(expected_counts.values())):
        raise ValueError("Confusion support differs from the official split")

    correct = matrix.diagonal()
    predicted = matrix.sum(axis=0)
    precision = np.divide(correct, predicted, out=np.zeros(len(labels)), where=predicted > 0)
    recall = np.divide(correct, observed, out=np.zeros(len(labels)), where=observed > 0)
    totals = predicted + observed
    f1 = np.divide(2 * correct, totals, out=np.zeros(len(labels)), where=totals > 0)
    aggregates = {
        "accuracy": correct.sum() / observed.sum(),
        "macro_precision": precision.mean(),
        "macro_recall": recall.mean(),
        "macro_f1": f1.mean(),
        "weighted_f1": np.average(f1, weights=observed),
    }
    for metric, expected in aggregates.items():
        if not np.isclose(metrics[metric], expected, rtol=0, atol=1e-12):
            raise ValueError(f"Stored {metric} does not match the confusion matrix")
    for index, label in enumerate(labels):
        actual = metrics["class_details"][label]
        expected = (observed[index], precision[index], recall[index], f1[index])
        measured = tuple(actual[name] for name in ("support", "precision", "recall", "f1-score"))
        if not np.allclose(measured, expected, rtol=0, atol=1e-12):
            raise ValueError(f"Stored class report differs from confusion counts for {label}")


def audit_report(root):
    """Verify the frozen held-out receipt, source split and saved metric arithmetic."""
    comparison = root / "comparison"
    selection_path = comparison / "selection.json"
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    report = json.loads((comparison / "test.json").read_text(encoding="utf-8"))
    if report["selection_sha256"] != checksum(selection_path) or report["champion"] != selection["champion"]:
        raise ValueError("Held-out receipt differs from frozen validation selection")
    if {name: checksum(root / name) for name in FROZEN_FILES} != selection["artifact_sha256"]:
        raise ValueError("Frozen model or split artifact changed after validation selection")

    splits = load_splits(root / "source", SEED)
    frozen_split = json.loads((comparison / "splits.json").read_text(encoding="utf-8"))
    for partition in ("train", "validation", "test", "excluded"):
        identifiers = [record.identifier for record in getattr(splits, partition)]
        if frozen_split["partitions"][partition] != identifiers:
            raise ValueError(f"Frozen {partition} membership differs from the audited split")
    counts = Counter(record.category for record in splits.test)
    expected = {label: counts[label] for label in CATEGORIES}
    for name in CANDIDATE_ORDER:
        verify_confusion_metrics(report["test"][name], expected)
    return {
        "frozen_models_checked": len(CANDIDATE_ORDER),
        "held_out_rows": len(splits.test),
        "excluded_training_rows": len(splits.excluded),
        "source_labels": expected,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "test", "audit"))
    parser.add_argument("--runtime", type=Path, default=Path(".runtime"))
    args = parser.parse_args()
    result = audit_report(args.runtime) if args.stage == "audit" else run(args.stage, args.runtime)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
