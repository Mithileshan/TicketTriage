# Project backlog

Project TicketTriage. Status lifecycle is BACKLOG → READY → IN_PROGRESS → DONE → TESTING → DONE. Use BLOCKED when a dependency prevents work.

## TT-01 Core classification

Story **TT-01.S1** delivers the epic outcome. Priority P0. Upstream dependency is DocuMind's verified final checkpoint.

### TT-01.01 Audit and pin source data

- Objective and implementation requirements. Verify license, checksum and label semantics. Record absent urgency labels.
- Priority and owner. P0, A2.
- Dependency. DocuMind's verified final checkpoint.
- Expected input. Dataset cards and source license.
- Expected output. Versioned source and label manifest with EDA.
- Affected files. src/tickettriage/data.py, docs/DATA_CONTRACTS.md.
- Acceptance. Approved source and category mapping are reproducible.
- Required tests. Run schema checks and EDA.
- Completion evidence. Primary release checksums, schema, counts, and overlap are recorded in [the dataset audit](DATA_CONTRACTS.md#verified-dataset-audit).
- GitHub checkpoint. Planned TT-01 verified commit.
- Current status. DONE. A0 independently verified and accepted the source checksums and audit.
- Subtask **TT-01.01.a** implements the deliverable.
- Subtask **TT-01.01.b** runs tests, records evidence, and requests review.

### TT-01.02 Establish splits and train the baseline

- Objective and implementation requirements. Check groups before partitioning and fit TF-IDF and logistic regression on training data.
- Priority and owner. P0, A2.
- Dependency. TT-01.01.
- Expected input. Validated source manifest.
- Expected output. Split manifest and baseline bundle.
- Affected files. src/tickettriage/data.py, src/tickettriage/train.py.
- Acceptance. Splits isolate groups and trained artifacts reload.
- Required tests. Test split isolation and baseline round-trip.
- Completion evidence. Four regression tests, deterministic rerun, and artifact reload passed. See the [baseline evidence](DATA_CONTRACTS.md#verified-baseline-handoff).
- GitHub checkpoint. Planned TT-01 verified commit.
- Current status. DONE. Baseline verified and accepted by A0 before transformer training.
- Subtask **TT-01.02.a** implements the deliverable.
- Subtask **TT-01.02.b** runs tests, records evidence, and requests review.

### TT-01.03 Fine-tune the transformer

- Objective and implementation requirements. Record checkpoint revision and seeds; select settings on validation data.
- Priority and owner. P0, A3.
- Dependency. TT-01.02.
- Expected input. Frozen splits and licensed compact encoder.
- Expected output. Saved classifier, tokenizer and reproducible recipe.
- Affected files. src/tickettriage/train.py.
- Acceptance. Training recipe produces a loadable model with the correct label order.
- Required tests. Run tiny fine-tuning smoke test and recorded experiment.
- Completion evidence. One pinned MiniLM run selected epoch 3 and passed safetensors reload and probability comparison. [Evidence](MODEL_EVALUATION.md).
- GitHub checkpoint. Planned TT-01 verified commit.
- Current status. DONE. Verified implementation evidence available.
- Subtask **TT-01.03.a** implements the deliverable.
- Subtask **TT-01.03.b** runs tests, records evidence, and requests review.

### TT-01.04 Verify CLI and initial evaluation

- Objective and implementation requirements. Score held-out labels with both models and report confidence and limitations.
- Priority and owner. P0, A6.
- Dependency. TT-01.03.
- Expected input. Frozen baseline and transformer bundles.
- Expected output. CLI predictions and comparative held-out report.
- Affected files. src/tickettriage/cli.py, src/tickettriage/inference.py, src/tickettriage/evaluate.py, tests/.
- Acceptance. Real sample predicts, and measured comparative results reproduce.
- Required tests. Exercise CLI and independently recompute held-out metrics.
- Completion evidence. CLI and frozen, full official test evaluation verified. See the model evaluation report. [Evidence](MODEL_EVALUATION.md).
- GitHub checkpoint. Planned TT-01 verified commit.
- Current status. DONE. Verified implementation evidence available.
- Subtask **TT-01.04.a** implements the deliverable.
- Subtask **TT-01.04.b** runs tests, records evidence, and requests review.

## TT-02 Model optimization

Story **TT-02.S1** delivers the epic outcome. Priority P1. Upstream dependency is TT-01.

### TT-02.01 Tune models and assess imbalance

- Objective and implementation requirements. Test balanced weights and scoped transformer settings against fixed validation data.
- Priority and owner. P1, A3.
- Dependency. TT-01.
- Expected input. Baseline, encoder and validation split.
- Expected output. Experiment and error analysis report.
- Affected files. src/tickettriage/train.py, src/tickettriage/evaluate.py.
- Acceptance. Selection cites measured accuracy, error patterns and runtime.
- Required tests. Rerun the selected configuration.
- Completion evidence. Class weighting and three MiniLM epoch snapshots compared on the frozen validation split. Held-out confusion matrix and error analysis documented. [Evidence](MODEL_EVALUATION.md).
- GitHub checkpoint. Planned TT-02 verified commit.
- Current status. DONE. Verified implementation evidence available.
- Subtask **TT-02.01.a** implements the deliverable.
- Subtask **TT-02.01.b** runs tests, records evidence, and requests review.

### TT-02.02 Assess calibration

- Objective and implementation requirements. Compare raw and calibrated scores when sample support permits.
- Priority and owner. P1, A3.
- Dependency. TT-02.01.
- Expected input. Validation predictions.
- Expected output. Calibration evidence and selection decision.
- Affected files. src/tickettriage/evaluate.py, src/tickettriage/inference.py.
- Acceptance. Score semantics reflect measured results.
- Required tests. Check score bounds and compare calibration error.
- Completion evidence. Ten-bin confidence error and log loss measured on validation. Kept uncalibrated scores because no dedicated calibration split was available. [Evidence](MODEL_EVALUATION.md).
- GitHub checkpoint. Planned TT-02 verified commit.
- Current status. DONE. Verified implementation evidence available.
- Subtask **TT-02.02.a** implements the deliverable.
- Subtask **TT-02.02.b** runs tests, records evidence, and requests review.

## TT-03 Inference service

Story **TT-03.S1** delivers the epic outcome. Priority P1. Upstream dependency is TT-02.

### TT-03.01 Add Flask prediction routes

- Objective and implementation requirements. Validate payloads and map errors to structured responses.
- Priority and owner. P1, A4.
- Dependency. TT-02.
- Expected input. Predictor and API contract.
- Expected output. Single and ordered batch routes.
- Affected files. src/tickettriage/api.py, tests/.
- Acceptance. Valid predictions and client failures match API contracts.
- Required tests. Run Flask contract tests.
- Completion evidence. Verified order, validation, and response shape through integration and real-bundle HTTP smoke tests. [API evidence](API_CONTRACTS.md#verified-local-service).
- GitHub checkpoint. Planned TT-03 verified commit.
- Current status. DONE. Verified evidence available.
- Subtask **TT-03.01.a** implements the deliverable.
- Subtask **TT-03.01.b** runs tests, records evidence, and requests review.

### TT-03.02 Add model readiness

- Objective and implementation requirements. Load once and surface incompatible or missing bundle as unavailable.
- Priority and owner. P1, A4.
- Dependency. TT-03.01.
- Expected input. Flask routes and bundle.
- Expected output. Health, readiness, and structured logging.
- Affected files. src/tickettriage/api.py, src/tickettriage/inference.py, tests/.
- Acceptance. Health and readiness differ, and logs omit raw tickets.
- Required tests. Test unavailable and corrupt bundle cases.
- Completion evidence. Verified one model load, healthy process with missing/corrupt bundle, readiness, and sanitized correlated application logs. [API evidence](API_CONTRACTS.md#verified-local-service).
- GitHub checkpoint. Planned TT-03 verified commit.
- Current status. DONE. Verified evidence available.
- Subtask **TT-03.02.a** implements the deliverable.
- Subtask **TT-03.02.b** runs tests, records evidence, and requests review.

## TT-04 Evaluation and reliability

Story **TT-04.S1** delivers the epic outcome. Priority P1. Upstream dependency is TT-03.

### TT-04.01 Audit leakage and model metrics

- Objective and implementation requirements. Report accuracy, precision, recall, macro and weighted F1 and confusion matrices.
- Priority and owner. P1, A6.
- Dependency. TT-03.
- Expected input. Frozen models and split.
- Expected output. Leakage checks and per-class comparison.
- Affected files. src/tickettriage/evaluate.py, tests/.
- Acceptance. Results include class support and same-split comparison.
- Required tests. Check duplicates and recompute metrics.
- Completion evidence. Audited exact split membership and recomputed per-class and aggregate metrics from the frozen confusion matrices for all candidates. [Audit evidence](MODEL_EVALUATION.md#service-and-integrity-verification).
- GitHub checkpoint. Planned TT-04 verified commit.
- Current status. DONE. Verified evidence available.
- Subtask **TT-04.01.a** implements the deliverable.
- Subtask **TT-04.01.b** runs tests, records evidence, and requests review.

### TT-04.02 Verify latency and reliability

- Objective and implementation requirements. Record warm inference conditions and p50/p95 latency.
- Priority and owner. P1, A6.
- Dependency. TT-04.01.
- Expected input. Prediction endpoints and harness.
- Expected output. Regression results and latency measurements.
- Affected files. src/tickettriage/evaluate.py, tests/.
- Acceptance. Measured performance and full regression evidence are available.
- Required tests. Run tests and repeated latency measurements.
- Completion evidence. 22 tests passed. Real-bundle localhost warmed latency was measured in two 32-request series. [Audit evidence](MODEL_EVALUATION.md#service-and-integrity-verification).
- GitHub checkpoint. Planned TT-04 verified commit.
- Current status. DONE. Verified evidence available.
- Subtask **TT-04.02.a** implements the deliverable.
- Subtask **TT-04.02.b** runs tests, records evidence, and requests review.

## TT-05 Production preparation

Story **TT-05.S1** delivers the epic outcome. Priority P2. Upstream dependency is TT-04.

### TT-05.01 Package runtime and CI

- Objective and implementation requirements. Keep local assets out of Git and mount the bundle read-only.
- Priority and owner. P2, A7.
- Dependency. TT-04.
- Expected input. Passing suite and validated bundle.
- Expected output. Pinned runtime and Docker with reproducible checks.
- Affected files. pyproject.toml, .env.example, Dockerfile, .github/workflows/.
- Acceptance. Clean environment and container smoke test pass.
- Required tests. Run CI suite and Docker startup prediction.
- Completion evidence. 22 tests passed; Waitress and isolated MiniLM bundle served real localhost requests. Linux lock resolution and synthetic fixture checks passed. Hosted Docker smoke pending. [Deployment evidence](DEPLOYMENT.md#ci-coverage-and-evidence).
- GitHub checkpoint. Planned TT-05 verified commit.
- Current status. DONE. Native serving and hosted Docker smoke passed.
- Subtask **TT-05.01.a** implements the deliverable.
- Subtask **TT-05.01.b** runs tests, records evidence, and requests review.

### TT-05.02 Review final documentation

- Objective and implementation requirements. Describe licenses, reproducibility, deployment, measured results and limitations.
- Priority and owner. P2, A8.
- Dependency. TT-05.01.
- Expected input. Verified demo and empirical results.
- Expected output. README, model and dataset documentation, interview notes.
- Affected files. README.md, docs/.
- Acceptance. Public instructions reproduce the demo.
- Required tests. Repeat documented setup and prediction.
- Completion evidence. Deployment instructions, scope, expected serving file list, and evidence reviewed. Hosted Docker link pending. [Deployment evidence](DEPLOYMENT.md#ci-coverage-and-evidence).
- GitHub checkpoint. Planned TT-05 verified commit.
- Current status. DONE. Native serving and hosted Docker smoke passed.
- Subtask **TT-05.02.a** implements the deliverable.
- Subtask **TT-05.02.b** runs tests, records evidence, and requests review.

## Development roles

| Role | Workstream | Handoff |
|---|---|---|
| A0 Project Manager | Dependencies, backlog, and epic gates | Uses accepted tests and review to update trackers |
| A1 System Architect | Label lineage, model bundle, API contracts | Hands interfaces to A2 and A4 |
| A2 Core Implementation Engineer | Data audit, baseline, artifact bundle, CLI | Hands manifests and prediction interface to A3 and A4 |
| A3 Advanced AI/ML Engineer | Fine-tuning, class imbalance, calibration | Hands reproducible reports to A6 |
| A4 Backend and Integration Engineer | Flask validation, serving and error mapping | Hands API contracts and integration coverage to A6 |
| A5 Frontend Engineer | No frontend required in the backlog | Available for API consumer walkthroughs |
| A6 QA and Evaluation Engineer | Leakage, held-out metrics, regression tests | Reports results and acceptance evidence to A0 |
| A7 DevOps Engineer | Local environment, GitHub Actions, Docker | Verifies build and deployment configuration |
| A8 Reviewer and Documentation Engineer | Code review, documentation, interview notes | Reviews epic evidence before checkpoint |

A0 assigns implementation work after dependencies are accepted. Each owner changes the paths listed in the backlog. Architecture changes go through A1 and A8 review before downstream tasks proceed.

The described functionality is planned. Runtime verification is pending.

## Milestone roadmap

| Epic | Priority | Depends on | Deliverable | Estimated cumulative scope |
|---|---|---|---|---|
| TT-01 Core classification | P0 | DocuMind completion gate | Licensed data, reproducible category and supported urgency predictions, baseline and fine-tuned model, initial held-out evaluation | ~60% |
| TT-02 Optimization | P1 | TT-01 | Validation-driven comparisons, imbalance and calibration experiments | ~75% |
| TT-03 Inference API | P1 | TT-02 | Flask single and batch prediction, validation and readiness | ~85% |
| TT-04 Evaluation and reliability | P1 | TT-03 | Leakage checks, regression coverage and report | ~95% |
| TT-05 Production preparation | P2 | TT-04 | Docker, CI, developer workflow, dataset and model documentation | ~100% |

Percentages describe estimated scope. Accepted tasks and reproducible verification determine actual completion.

The described functionality is planned. Runtime verification is pending.
