# Test strategy

- **Unit** Verify schema, label mapping, text normalization, grouped deduplication, confidence bounds, bundle checksums, and response formatting.
- **Integration** Train and reload a lightweight baseline with synthetic fixtures to exercise plumbing, then verify same-input predictions. Exercise Flask single and ordered batch predictions and errors for 400, 413, 415, and 503.
- **Leakage** Assert split disjointness by group, inspect near-duplicates across partitions, and test that TF-IDF fitting and calibration use only their designated partitions.
- **Model evaluation** Run real baseline and transformer training separately from CI using the pinned licensed dataset. Freeze selection on validation data before test reporting. Report accuracy, macro and weighted F1, macro precision and recall, per-class metrics and support, and confusion matrices separately for tasks. Use a controlled warm-up and report median and p95 inference latency plus environment and batch sizes.
- **Deployment** Run a container smoke test with a trusted mounted bundle and verify readiness and a documented prediction. Use fixture bundles for CI when licensed artifacts or accelerators are unavailable.

Synthetic fixtures validate behavior only. Evaluation evidence comes from measured held-out predictions.

The described functionality is planned. Runtime verification is pending.
