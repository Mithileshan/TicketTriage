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

Access to source data and model artifacts is restricted to the training workflow. Ticket text may contain sensitive information. Keep text out of logs, published evaluation examples, and Git. Limit request sizes and inspect data for repeated or near-identical templates before splitting. See [decisions](ARCHITECTURE.md#design-decisions) and [contracts](DATA_CONTRACTS.md).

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

## Design decisions

| ID | Status | Decision and trade-off |
|---|---|---|
| TT-ADR-01 | Proposed | Compare TF-IDF logistic regression against a compact pretrained encoder on identical held-out groups. Sparse models are easier to inspect and deploy, while an encoder may better handle paraphrase at higher compute cost. |
| TT-ADR-02 | Proposed | Use separate category and urgency classifiers to support partially labeled records and different label taxonomies. A shared multi-task encoder could reduce serving cost, but it couples training and missing-label behavior. |
| TT-ADR-03 | Proposed | Use grouped splits, with temporal splitting preferred when timestamps and sample sizes support it. Random row-level splitting is simpler but risks near-duplicate leakage. |
| TT-ADR-04 | Proposed | Expose a stateless Flask interface backed by a read-only artifact bundle. A separate model server is an option when concurrency or resource measurements warrant it. |
| TT-ADR-05 | Open | Approve source provenance, license, dataset revision, and trustworthy urgency labels during TT-01.01. Category-only scope can be recorded if reliable urgency labels cannot be sourced. |
| TT-ADR-06 | Open | Select compact checkpoint, max token length, and performance budget after CPU or GPU availability and validation runs are measured. |

The described functionality is planned. Runtime verification is pending.

## System flow

### Offline data and model flow

```mermaid
flowchart TD
  A[Source snapshot and license] --> B[Schema and label audit]
  B --> C[EDA and duplicate detection]
  C --> D[Group-aware splits]
  D --> E[Fit on training split]
  D --> F[Tune on validation split]
  E --> F
  F --> G[Freeze configuration]
  G --> H[Score held-out test split]
  D --> H
  G --> I[Save serving artifact]
```

Audit provenance, usage terms, and labeling semantics before training. Reject invalid records and log aggregate counts. Group duplicates and related tickets to prevent leakage. Record split coverage for each label. Fit TF-IDF inside the training pipeline; fit calibration against validation data only. Hold out test data until configuration is frozen.

### Prediction lifecycle

```mermaid
sequenceDiagram
  participant Client
  participant API as Flask API
  participant Predictor
  participant Bundle as Loaded model bundle
  Client->>API: Submit one ticket or a batch
  API->>API: Validate JSON, size, and text
  alt Invalid request
    API-->>Client: Structured client error
  else Valid request
    API->>Predictor: Predict validated tickets
    Predictor->>Bundle: Transform text and score labels
    Bundle-->>Predictor: Scores and label mappings
    Predictor-->>API: Ordered predictions and model version
    API-->>Client: JSON response
  end
```

A model load failure makes readiness fail. Recover by restoring a compatible trusted bundle and restarting. Invalid inputs produce a consistent error, and server responses omit exception details.

The described functionality is planned. Runtime verification is pending.

## Technology stack

| Layer | Proposed technology | Role |
|---|---|---|
| Environment | Python 3.10 with a repository-local virtual environment | Isolate dependencies and provide a CPU development target |
| Baseline | scikit-learn TF-IDF and logistic regression | Establish a fast, interpretable comparison |
| Transformer | Hugging Face Transformers and PyTorch | Fine-tune a compact pretrained encoder for text classification |
| Serving | Flask and a production WSGI server | Validate JSON requests and expose the shared predictor |
| Verification | pytest, scikit-learn metrics, and GitHub Actions | Test contracts and compute reproducible evaluation |
| Deployment | Docker and a mounted model bundle | Run offline inference with explicitly provisioned artifacts |

Select exact dependency versions and encoder revision after checking platform compatibility and license terms. Keep training dependencies optional for baseline-only inference if packaging permits. Pin the dataset revision and any encoder revision in the training recipe.

The described functionality is planned. Runtime verification is pending.
