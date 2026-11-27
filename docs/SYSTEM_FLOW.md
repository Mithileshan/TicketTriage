# System flow

## Offline data and model flow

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

## Prediction lifecycle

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
