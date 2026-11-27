# TicketTriage architecture

## Proposed components

```mermaid
flowchart LR
  S[Licensed ticket source] --> D[Dataset validation and grouped splits]
  D --> T[Baseline and transformer training]
  G[Validation split] --> T
  D --> G
  D --> E[Held-out evaluation]
  T --> E
  T --> M[Versioned model bundle]
  M --> I[Inference service]
  C[CLI or Flask client] --> I
  I --> P[Category, urgency, and scores]
```

Training runs offline. Validation selects preprocessing and model settings. A reproducible experiment records the dataset revision, split seed, label maps, and artifact versions. A separate evaluator reads the frozen test split. Its report includes aggregate and per-class results for category and, if supported, urgency.

The prediction service loads one immutable model bundle at process startup. CLI and Flask both validate input and call the same predictor. Batch requests preserve item order. The service is stateless and does not require a database. Dataset copies, checkpoints, and reports live in ignored local directories. Deployment supplies the model bundle as a read-only volume; replace it by restarting the service with a validated new bundle.

Access to source data and model artifacts is restricted to the training workflow. Ticket text may contain sensitive information. Keep text out of logs, published evaluation examples, and Git. Limit request sizes and inspect data for repeated or near-identical templates before splitting. See [decisions](ARCHITECTURE_DECISIONS.md) and [contracts](DATA_CONTRACTS.md).

## Planned repository layout

- `src/tickettriage/data.py` validates inputs, audits labels, and writes split manifests.
- `src/tickettriage/train.py` fits models and produces a model bundle.
- `src/tickettriage/evaluate.py` benchmarks frozen models on the held-out split.
- `src/tickettriage/inference.py` validates the bundle and returns predictions.
- `src/tickettriage/cli.py` provides local training, evaluation, and inference commands.
- `src/tickettriage/api.py` exposes prediction and health endpoints through Flask.
- `tests/` covers contracts, data leakage, inference, and integration.
- `.venv/`, `data/`, `artifacts/`, and `reports/` are local and ignored.
- `pyproject.toml`, `.env.example`, `Dockerfile`, and `.github/workflows/` define the reproducible runtime and verification workflow.

The described functionality is planned. Runtime verification is pending.
