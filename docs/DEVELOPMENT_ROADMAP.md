# Development roadmap

| Epic | Priority | Depends on | Deliverable | Estimated cumulative scope |
|---|---|---|---|---|
| TT-01 Core classification | P0 | DocuMind completion gate | Licensed data, reproducible category and supported urgency predictions, baseline and fine-tuned model, initial held-out evaluation | ~60% |
| TT-02 Optimization | P1 | TT-01 | Validation-driven comparisons, imbalance and calibration experiments | ~75% |
| TT-03 Inference API | P1 | TT-02 | Flask single and batch prediction, validation and readiness | ~85% |
| TT-04 Evaluation and reliability | P1 | TT-03 | Leakage checks, regression coverage and report | ~95% |
| TT-05 Production preparation | P2 | TT-04 | Docker, CI, developer workflow, dataset and model documentation | ~100% |

Percentages describe estimated scope. Accepted tasks and reproducible verification determine actual completion.

The described functionality is planned. Runtime verification is pending.
