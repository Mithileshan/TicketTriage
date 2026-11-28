"""Serve the verification-selected ticket model as a local Flask JSON API."""

import argparse
import logging
import os
from pathlib import Path
from threading import Lock
from uuid import uuid4

from flask import Flask, g, jsonify, request
from werkzeug.exceptions import BadRequest, HTTPException, RequestEntityTooLarge, ServiceUnavailable, UnsupportedMediaType

from tickettriage.inference import load_selected, validate_text

MAX_BATCH_SIZE = 32
MAX_BODY_BYTES = 512 * 1024
ERROR_MESSAGES = {
    400: ("invalid_request", "Provide a valid JSON ticket or batch."),
    403: ("forbidden", "This request is forbidden."),
    404: ("not_found", "The requested endpoint does not exist."),
    405: ("method_not_allowed", "This method is not supported for the endpoint."),
    413: ("body_too_large", "Request body exceeds 512 KiB."),
    415: ("unsupported_media_type", "Use a JSON Content-Type."),
    503: ("model_unavailable", "The model bundle is not ready."),
}


class InvalidPayload(BadRequest):
    """A request shape error with a fixed, public message."""


def ticket_text(payload) -> str:
    if not isinstance(payload, dict) or payload.keys() != {"text"}:
        raise InvalidPayload("A ticket must be an object with exactly one field, text.")
    try:
        return validate_text(payload["text"])
    except ValueError as error:
        raise InvalidPayload(str(error)) from error


def create_app(runtime: Path | None = None) -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_BODY_BYTES
    app.logger.setLevel(logging.INFO)
    bundle = None
    inference_lock = Lock()
    runtime = Path(runtime or os.environ.get("TICKETTRIAGE_RUNTIME", ".runtime"))
    try:
        bundle = load_selected(runtime)
    except Exception as error:
        app.logger.warning("event=model_unavailable error_type=%s", type(error).__name__)

    @app.before_request
    def assign_request_id():
        g.request_id = uuid4().hex

    @app.after_request
    def log_outcome(response):
        response.headers["X-Request-ID"] = g.request_id
        app.logger.info(
            "event=request_complete request_id=%s endpoint=%s status=%s",
            g.request_id, request.endpoint or "unmatched", response.status_code,
        )
        return response

    @app.errorhandler(HTTPException)
    def http_error(error):
        code, message = ERROR_MESSAGES.get(error.code, ("request_failed", "The HTTP request failed."))
        if isinstance(error, InvalidPayload):
            message = error.description
        response = error.get_response()
        response.set_data(app.json.dumps({"error": {"code": code, "message": message}}))
        response.mimetype = "application/json"
        return response

    @app.errorhandler(Exception)
    def internal_error(error):
        app.logger.error(
            "event=prediction_error request_id=%s error_type=%s",
            g.request_id, type(error).__name__,
        )
        return jsonify(error={"code": "internal_error", "message": "Internal server error."}), 500

    def json_payload():
        if request.content_length is not None and request.content_length > MAX_BODY_BYTES:
            raise RequestEntityTooLarge()
        if not request.is_json:
            raise UnsupportedMediaType()
        return request.get_json()

    def infer(texts):
        if bundle is None:
            raise ServiceUnavailable()
        name, predict = bundle
        # Tokenizer configuration and model state belong to the one loaded predictor.
        with inference_lock:
            return name, predict(texts)

    @app.get("/healthz")
    def health():
        return jsonify(status="ok")

    @app.get("/readyz")
    def ready():
        if bundle is None:
            raise ServiceUnavailable()
        return jsonify(status="ready", model_version=bundle[0])

    @app.post("/v1/predict")
    def predict_single():
        name, predictions = infer([ticket_text(json_payload())])
        return jsonify(model_version=name, prediction=predictions[0])

    @app.post("/v1/predict/batch")
    def predict_batch():
        payload = json_payload()
        if not isinstance(payload, dict) or payload.keys() != {"tickets"}:
            raise InvalidPayload("A batch must be an object with exactly one field, tickets.")
        tickets = payload["tickets"]
        if not isinstance(tickets, list) or not 1 <= len(tickets) <= MAX_BATCH_SIZE:
            raise InvalidPayload(f"A batch must have between 1 and {MAX_BATCH_SIZE} tickets.")
        name, predictions = infer([ticket_text(ticket) for ticket in tickets])
        return jsonify(model_version=name, predictions=predictions)

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path)
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()
    logging.getLogger("werkzeug").setLevel(logging.WARNING)
    create_app(args.runtime).run(host="127.0.0.1", port=args.port, debug=False, use_reloader=False)


if __name__ == "__main__":
    main()
