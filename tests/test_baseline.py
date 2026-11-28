import joblib
import pytest

from tickettriage.data import SOURCE_SHA256, Ticket, load_splits, split_tickets, template_key
from tickettriage.train import fit_baseline, predict_category


def samples():
    category_words = {"billing": "invoice payment", "support": "reset password"}
    return tuple(
        Ticket(f"{category}-{word}", f"{text} {word}", category)
        for category, text in category_words.items()
        for word in ("alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa")
    )


def test_template_key_normalizes_width_case_and_markers():
    assert template_key("Ｆile [USER-ID]   １２٣") == "file [MASK] #"


def test_grouped_split_preserves_test_and_excludes_overlapping_source_rows():
    source_train = samples() + (Ticket("overlap", "Restore room [NAME] 11", "support"),)
    source_test = (Ticket("test", "restore room [LOCATION] 22", "support"),)
    result = split_tickets(source_train, source_test, seed=42)
    assert result == split_tickets(tuple(reversed(source_train)), source_test, seed=42)
    assert result.test == source_test
    assert tuple(ticket.identifier for ticket in result.excluded) == ("overlap",)
    groups = [{ticket.group for ticket in split} for split in (result.train, result.validation, result.test)]
    assert len(set.union(*groups)) == sum(map(len, groups))
    assert len(result.train) + len(result.validation) + len(result.excluded) == len(source_train)


def test_pinned_source_rejects_modified_content(tmp_path):
    first_source = next(iter(SOURCE_SHA256))
    (tmp_path / first_source).write_text("changed")
    with pytest.raises(ValueError, match="Source checksum mismatch"):
        load_splits(tmp_path, seed=42)


def test_baseline_artifact_roundtrip_and_confidence(tmp_path):
    model = fit_baseline(samples(), seed=42)
    test_text = ["invoice payment", "reset password"]
    predictions = predict_category(model, test_text)
    assert [item["category"]["label"] for item in predictions] == ["billing", "support"]
    assert all(0 <= item["category"]["confidence"] <= 1 for item in predictions)
    assert all(item["urgency"] is None for item in predictions)
    path = tmp_path / "model.joblib"
    joblib.dump(model, path)
    assert predict_category(joblib.load(path), test_text) == predictions


def test_cli_uses_frozen_artifact_and_rejects_tampering(tmp_path):
    import hashlib
    import json

    from tickettriage.cli import predict_selected

    baseline = tmp_path / "baseline"
    comparison = tmp_path / "comparison"
    baseline.mkdir()
    comparison.mkdir()
    model_path = baseline / "baseline.joblib"
    joblib.dump(fit_baseline(samples(), seed=42), model_path)
    (comparison / "selection.json").write_text(json.dumps({
        "champion": "baseline",
        "artifact_sha256": {"baseline/baseline.joblib": hashlib.sha256(model_path.read_bytes()).hexdigest()},
    }))

    response = predict_selected(tmp_path, "invoice payment")
    assert response["prediction"]["category"]["label"] == "billing"
    assert response["prediction"]["urgency"] is None
    with pytest.raises(ValueError, match="must not be empty"):
        predict_selected(tmp_path, " ")
    model_path.write_bytes(b"modified")
    with pytest.raises(ValueError, match="checksum mismatch"):
        predict_selected(tmp_path, "invoice payment")
