# Acceptance criteria

- **TT-01** Provide dataset provenance and usage terms, validated labels, grouped splits, an independently reproducible baseline and fine-tuned transformer, and a local prediction with confidence. Publish held-out comparative metrics measured from a frozen recipe. Document any unsupported urgency capability.
- **TT-02** Document comparable validation runs for class imbalance and hyperparameter changes. Include error analysis and calibration evidence where applicable. Keep a deployment candidate selected on validation performance and constraints.
- **TT-03** Validate single and batch payloads, preserve batch order, return structured failures, and distinguish process health from model readiness. Exercise both good and bad requests through Flask integration tests.
- **TT-04** Test split isolation, artifact compatibility, API correctness, and prediction stability. Record measured metrics per class and median and tail latency with their hardware, batch sizes, and warm-up conditions.
- **TT-05** Provision a licensed, pinned model bundle, build and run the container, run CI smoke tests, and reproduce the documented demo. Final README links to actual evidence.

A0 records command, environment, result, limitations, and review outcome before accepting an epic. The Epic 01 vertical slice starts with a real dataset and ends with a persisted model producing a prediction.

The described functionality is planned. Runtime verification is pending.
