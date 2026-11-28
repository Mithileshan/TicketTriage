"""Train and verify the category-only lexical baseline."""

import argparse
import hashlib
import json
import sys
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import joblib
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline

from tickettriage.data import CATEGORIES, Ticket, load_splits, write_split_manifest


def fit_baseline(train: tuple[Ticket, ...], seed: int, class_weight=None) -> Pipeline:
    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
        ("classifier", LogisticRegression(max_iter=1000, random_state=seed, class_weight=class_weight)),
    ])
    model.fit([ticket.text for ticket in train], [ticket.category for ticket in train])
    return model


def predict_category(model: Pipeline, texts: list[str]) -> list[dict]:
    probabilities = model.predict_proba(texts)
    predictions = []
    for row in probabilities:
        index = row.argmax()
        predictions.append({
            "category": {"label": str(model.classes_[index]), "confidence": float(row[index])},
            "urgency": None,
        })
    return predictions


def run_baseline(source: Path, output: Path, seed: int) -> dict:
    splits = load_splits(source, seed)
    model = fit_baseline(splits.train, seed)
    validation_texts = [ticket.text for ticket in splits.validation]
    expected = [ticket.category for ticket in splits.validation]
    predictions = predict_category(model, validation_texts)
    actual = [row["category"]["label"] for row in predictions]
    report = {
        "partition": "validation",
        "accuracy": accuracy_score(expected, actual),
        "macro_f1": f1_score(expected, actual, average="macro"),
        "weighted_f1": f1_score(expected, actual, average="weighted"),
        "trained_labels": model.classes_.tolist(),
        "unsupported_source_labels": sorted(set(CATEGORIES) - set(model.classes_)),
        "class_counts": {
            name: dict(sorted(Counter(ticket.category for ticket in getattr(splits, name)).items()))
            for name in ("train", "validation", "test", "excluded")
        },
    }

    output.mkdir(parents=True, exist_ok=True)
    split_path = output / "splits.json"
    write_split_manifest(split_path, splits, seed)
    model_path = output / "baseline.joblib"
    joblib.dump(model, model_path)
    manifest = {
        "schema_version": 1,
        "model_version": "baseline-v1",
        "model_family": "tfidf-logistic-regression",
        "labels": model.classes_.tolist(),
        "urgency_supported": False,
        "seed": seed,
        "python": sys.version.split()[0],
        "dependencies": {
            "scikit-learn": sklearn.__version__,
            "joblib": joblib.__version__,
            "numpy": version("numpy"),
            "scipy": version("scipy"),
        },
        "files": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (model_path, split_path)
        },
    }
    restored = joblib.load(model_path)
    if predict_category(restored, validation_texts) != predictions:
        raise RuntimeError("Saved baseline does not reproduce validation predictions")

    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (output / "validation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(".runtime/source"))
    parser.add_argument("--output", type=Path, default=Path(".runtime/baseline"))
    parser.add_argument("--seed", type=int, default=42)
    arguments = parser.parse_args()
    print(json.dumps(run_baseline(arguments.source, arguments.output, arguments.seed), indent=2))


if __name__ == "__main__":
    main()
