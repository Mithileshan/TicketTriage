"""Write a synthetic-only baseline bundle for the container smoke test."""

import argparse
import hashlib
import json
from pathlib import Path

import joblib

from tickettriage.data import Ticket
from tickettriage.train import fit_baseline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    args = parser.parse_args()
    baseline_dir = args.bundle / "baseline"
    comparison_dir = args.bundle / "comparison"
    baseline_dir.mkdir(parents=True, exist_ok=True)
    comparison_dir.mkdir(parents=True, exist_ok=True)
    tickets = (
        Ticket("1", "invoice payment receipt", "billing"),
        Ticket("2", "invoice payment update", "billing"),
        Ticket("3", "password reset access", "support"),
        Ticket("4", "lost password reset", "support"),
    )
    artifact = baseline_dir / "baseline.joblib"
    joblib.dump(fit_baseline(tickets, seed=42), artifact)
    selection = {
        "champion": "baseline",
        "artifact_sha256": {"baseline/baseline.joblib": hashlib.sha256(artifact.read_bytes()).hexdigest()},
    }
    (comparison_dir / "selection.json").write_text(json.dumps(selection) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
