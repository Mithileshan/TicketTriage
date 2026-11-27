# TicketTriage — AI-Powered Support Ticket Classifier

## Project status

**Under Development — Phase 0: Project Planning and Repository Initialization**

This repository contains the project plan. The architecture, features, and evaluation below describe future work.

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

## Phase 1 planning

The architecture and execution plan are documented. TicketTriage implementation awaits DocuMind's verified completion checkpoint.

- [Architecture and planned repository structure](docs/ARCHITECTURE.md)
- [Project backlog](docs/PROJECT_BACKLOG.md)
- [Agent assignments](docs/AGENT_ASSIGNMENTS.md)
- [Roadmap](docs/DEVELOPMENT_ROADMAP.md)
- [Acceptance criteria](docs/ACCEPTANCE_CRITERIA.md)
- [Progress tracker](docs/PROGRESS_TRACKER.md)
