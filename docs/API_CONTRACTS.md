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

The example is illustrative. Default limits to start with are 10,000 characters per ticket, 32 tickets per batch, and 512 KiB per HTTP request. Empty text, malformed JSON, unknown fields, or an invalid batch item return 400 with an error object containing `code` and `message`. Oversized bodies return 413, non-JSON requests return 415, and an unavailable predictor returns 503. Unexpected errors return a generic 500 and log a request identifier without ticket text.

The described functionality is planned. Runtime verification is pending.
