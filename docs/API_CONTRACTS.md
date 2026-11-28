# API contracts

All prediction responses use JSON and include the loaded model version. The CLI uses the same validation and prediction interface.

| Method and path | Request | Successful response |
|---|---|---|
| GET /healthz | None | 200 with process health |
| GET /readyz | None | 200 when the bundle loaded, or 503 if unavailable |
| POST /v1/predict | Object with text | 200 with model_version and prediction |
| POST /v1/predict/batch | Object with tickets, a list of inputs | 200 with model_version and ordered predictions |

Example prediction shape:

```json
{
  "model_version": "example-model",
  "prediction": {
    "category": {"label": "example-category", "confidence": 0.75},
    "urgency": null
  }
}
```

The example is illustrative. The enforced limits are 10,000 characters per ticket, 32 tickets per batch, and 512 KiB per HTTP request. Empty text, malformed JSON, unknown fields, or an invalid batch item return 400 with an error object containing `code` and `message`. Oversized bodies return 413, non-JSON requests return 415, and an unavailable predictor returns 503. Unexpected errors return a generic 500 and log a request identifier without ticket text.

## Verified local service

Install the repository and prepare the frozen bundle with the [model reproduction instructions](MODEL_EVALUATION.md#reproduction). The local server binds to loopback. Start it from the repository root:

```powershell
./.venv/Scripts/python.exe -m tickettriage.api --runtime .runtime --port 5000
```

Send a sample prediction and check readiness from a second shell:

```powershell
Invoke-RestMethod http://127.0.0.1:5000/readyz
Invoke-RestMethod http://127.0.0.1:5000/v1/predict -Method Post -ContentType application/json -Body '{"text":"A shared folder no longer opens."}'
Invoke-RestMethod http://127.0.0.1:5000/v1/predict/batch -Method Post -ContentType application/json -Body '{"tickets":[{"text":"A shared folder no longer opens."},{"text":"I cannot reset my password."}]}'
```

The app checks the frozen model and loads the verified predictor at startup. Requests reuse that instance. Each batch is validated before inference and returns results in input order. Inference is serialized per process so threads share the tokenizer and model safely. This limits throughput and avoids one model copy for every request. Restart the process after restoring a missing or incompatible bundle, then check readiness.

All responses include an `X-Request-ID` header. Application logs correlate it with the matched endpoint and HTTP status, and log exception classes for internal failures. Ticket text, query strings, and exception messages stay out of application logs. The local server disables its access log. Health remains available when the model cannot load. Readiness and valid prediction requests return 503 until the process starts with a verified bundle.

The localhost smoke test exercised health, readiness, a single prediction, and ordered batch inference using the actual frozen MiniLM model. See the [service and integrity verification](MODEL_EVALUATION.md#service-and-integrity-verification) for timing and regression evidence.
