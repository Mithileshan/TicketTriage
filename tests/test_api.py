import hashlib
import json

import joblib
import pytest

from tickettriage import api
from tickettriage.data import Ticket
from tickettriage.train import fit_baseline


@pytest.fixture
def runtime(tmp_path):
    comparison = tmp_path / "comparison"
    comparison.mkdir()
    artifact = comparison / "balanced.joblib"
    samples = (
        Ticket("1", "invoice payment update", "billing"),
        Ticket("2", "payment receipt", "billing"),
        Ticket("3", "reset password access", "support"),
        Ticket("4", "lost account password", "support"),
    )
    joblib.dump(fit_baseline(samples, seed=42, class_weight="balanced"), artifact)
    (comparison / "selection.json").write_text(json.dumps({
        "champion": "balanced",
        "artifact_sha256": {"comparison/balanced.joblib": hashlib.sha256(artifact.read_bytes()).hexdigest()},
    }), encoding="utf-8")
    return tmp_path


def test_serves_ordered_predictions_from_one_verified_bundle(runtime, monkeypatch):
    loader = api.load_selected
    calls = []

    def counted_load(path):
        calls.append(path)
        return loader(path)

    monkeypatch.setattr(api, "load_selected", counted_load)
    client = api.create_app(runtime).test_client()
    assert client.get("/healthz").get_json() == {"status": "ok"}
    assert client.get("/readyz").get_json() == {"status": "ready", "model_version": "balanced"}

    response = client.post("/v1/predict", json={"text": "invoice payment"})
    assert response.status_code == 200
    assert response.headers["X-Request-ID"]
    prediction = response.get_json()["prediction"]
    assert prediction["category"]["label"] == "billing"
    assert 0 <= prediction["category"]["confidence"] <= 1
    assert prediction["urgency"] is None

    response = client.post("/v1/predict/batch", json={
        "tickets": [{"text": "lost password"}, {"text": "invoice payment"}],
    })
    assert response.status_code == 200
    assert response.get_json()["model_version"] == "balanced"
    assert [item["category"]["label"] for item in response.get_json()["predictions"]] == ["support", "billing"]
    assert calls == [runtime]


@pytest.mark.parametrize("path,payload", [
    ("/v1/predict", []),
    ("/v1/predict", {"text": None}),
    ("/v1/predict", {"text": "  "}),
    ("/v1/predict", {"text": "test", "extra": 3}),
    ("/v1/predict", {"text": "a" * 10_001}),
    ("/v1/predict/batch", {"tickets": []}),
    ("/v1/predict/batch", {"tickets": [{"text": "valid"}] * 33}),
    ("/v1/predict/batch", {"tickets": [{"text": "valid"}, {"wrong_field": True}]}),
])
def test_invalid_request_rejects_complete_payload(runtime, path, payload):
    response = api.create_app(runtime).test_client().post(path, json=payload)
    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "invalid_request"


def test_parser_enforces_json_and_body_size(runtime):
    client = api.create_app(runtime).test_client()
    malformed = client.post("/v1/predict", data="{", content_type="application/json")
    wrong_mime = client.post("/v1/predict", data="test", content_type="text/plain")
    too_large = client.post("/v1/predict", data=" " * (512 * 1024 + 1), content_type="application/json")
    for response, status, code in (
        (malformed, 400, "invalid_request"),
        (wrong_mime, 415, "unsupported_media_type"),
        (too_large, 413, "body_too_large"),
    ):
        assert response.status_code == status
        assert response.get_json()["error"]["code"] == code


def test_missing_or_corrupt_artifacts_keep_process_healthy(runtime):
    model_path = runtime / "comparison" / "balanced.joblib"
    for corruption in ("missing", "modified"):
        if corruption == "missing":
            model_path.unlink()
        else:
            model_path.write_bytes(b"modified")
        client = api.create_app(runtime).test_client()
        assert client.get("/healthz").status_code == 200
        assert client.get("/readyz").status_code == 503
        denied = client.post("/v1/predict", json={"text": "invoice"})
        assert denied.status_code == 503
        assert denied.get_json()["error"]["code"] == "model_unavailable"


def test_prediction_error_stays_private_and_correlates_log(runtime, monkeypatch, caplog):
    marker = "private test ticket marker"

    def fail(texts):
        raise RuntimeError(texts[0])

    monkeypatch.setattr(api, "load_selected", lambda path: ("baseline", fail))
    client = api.create_app(runtime).test_client()
    response = client.post("/v1/predict", json={"text": marker})
    assert response.status_code == 500
    assert response.get_json() == {"error": {"code": "internal_error", "message": "Internal server error."}}
    assert response.headers["X-Request-ID"] in caplog.text
    assert "event=prediction_error" in caplog.text
    assert marker not in caplog.text
    assert marker not in response.get_data(as_text=True)


def test_unknown_routes_and_methods_return_structured_http_errors(runtime):
    client = api.create_app(runtime).test_client()
    assert client.get("/missing").get_json()["error"]["code"] == "not_found"
    wrong_method = client.get("/v1/predict")
    assert wrong_method.status_code == 405
    assert wrong_method.get_json()["error"]["code"] == "method_not_allowed"
    assert "POST" in wrong_method.headers["Allow"]
