# TicketTriage — AI-Powered Support Ticket Classifier

## Project status

**Under Development — Phase 1: Classification and Model Evaluation**

The local classification pipeline and held-out evaluation are verified. See the classification checkpoint below for implemented capabilities and measured results.

## Project overview

TicketTriage will classify incoming customer support tickets by category and predict urgency from ticket text.

## Problem statement

Manual triage can delay routing and lead to inconsistent prioritization, particularly when ticket volume spikes.

## Project objectives

Automate category and urgency predictions, compare a transformer with a logistic regression baseline, and make predictions available through a REST API.

## Proposed architecture

```mermaid
flowchart TD
  A[Labeled support tickets] --> B[Prepare data and create splits]
  B --> C[Train logistic regression baseline]
  B --> D[Fine-tune pretrained transformer]
  C --> E[Benchmark on held-out test set]
  D --> E
  E --> F[Selected model behind Flask API]
  G[Incoming ticket] --> F
  F --> H[Category, urgency, and confidence scores]
```

## Technology stack

Python, Hugging Face Transformers, PyTorch, scikit-learn, and Flask.

## Planned features

- Prepare and explore a labeled support ticket dataset, including class balance and ticket length.
- Preprocess text and tokenize inputs for transformer fine-tuning.
- Train a logistic regression baseline and fine-tune a pretrained transformer for category and urgency prediction.
- Benchmark both approaches and expose real-time inference and automated scoring through a Flask REST API.

## Expected results

- Incoming tickets receive category and urgency predictions with confidence scores.
- A held-out test set provides a common basis for comparing the baseline and transformer.
- Clients can submit tickets and receive predictions through the Flask REST API.

## Planned evaluation metrics

- Accuracy, precision, recall, macro F1, and weighted F1 for each prediction task.
- Confusion matrices for category and urgency to identify frequent errors.
- Baseline versus transformer performance on the same held-out split.
- Inference latency for individual requests.

## Development roadmap

1. Define the labels, inspect the data, and establish train, validation, and test splits.
2. Train and evaluate the logistic regression baseline.
3. Fine-tune the transformer and compare both approaches on held-out data.
4. Expose the selected model through Flask and measure inference latency.

## Project documentation

The architecture and execution plan are documented. TicketTriage implementation began after DocuMind reached its verified completion checkpoint.

- [Architecture and planned repository structure](docs/ARCHITECTURE.md)
- [Project backlog](docs/PROJECT_BACKLOG.md)
- [Acceptance criteria](docs/ACCEPTANCE_CRITERIA.md)
- [Progress tracker](docs/PROGRESS_TRACKER.md)

## Verified classification checkpoint

TicketTriage trains a local TF-IDF logistic model and fine-tunes a multilingual MiniLM classifier on a leakage-reduced split of a licensed IT support dataset. MiniLM was selected on validation. On the untouched 657-ticket publisher test set it achieved **70.62% accuracy** and **0.5778 macro F1** across the seven source labels, compared with **60.27% accuracy** and **0.4189 macro F1** for the unweighted TF-IDF baseline.

The trained classifier supports six categories. The EOL category has no independent training examples after template overlap removal. The source has no urgency labels, so predictions return null for urgency. Confidence scores are uncalibrated. The local CLI, Flask service, and evaluation audit are verified. Native Waitress serving passed with the frozen MiniLM bundle. Hosted CI verified the Docker build and HTTP contract with a synthetic baseline bundle.

See [model evaluation and reproduction](docs/MODEL_EVALUATION.md) for dataset attribution, model selection, per-class outcomes, confusion matrix, and latency.

Run the Flask service with `python -m tickettriage.api --runtime .runtime` after preparing the verified bundle. See [the API contract](docs/API_CONTRACTS.md#verified-local-service) for requests and readiness instructions.

See [deployment](docs/DEPLOYMENT.md) for the locked container, isolated model mount, and synthetic-fixture CI coverage.

## Results

The Flask API classified a synthetic shared-folder ticket as Fileservice and returned its confidence. Urgency is null because the training data does not provide verified urgency labels.

![TicketTriage returning HTTP 200 and predicting Fileservice for a shared-folder request](docs/images/tickettriage-api-prediction.png)
