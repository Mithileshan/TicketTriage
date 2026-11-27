# Architecture decisions

| ID | Status | Decision and trade-off |
|---|---|---|
| TT-ADR-01 | Proposed | Compare TF-IDF logistic regression against a compact pretrained encoder on identical held-out groups. Sparse models are easier to inspect and deploy, while an encoder may better handle paraphrase at higher compute cost. |
| TT-ADR-02 | Proposed | Use separate category and urgency classifiers to support partially labeled records and different label taxonomies. A shared multi-task encoder could reduce serving cost, but it couples training and missing-label behavior. |
| TT-ADR-03 | Proposed | Use grouped splits, with temporal splitting preferred when timestamps and sample sizes support it. Random row-level splitting is simpler but risks near-duplicate leakage. |
| TT-ADR-04 | Proposed | Expose a stateless Flask interface backed by a read-only artifact bundle. A separate model server is an option when concurrency or resource measurements warrant it. |
| TT-ADR-05 | Open | Approve source provenance, license, dataset revision, and trustworthy urgency labels during TT-01.01. Category-only scope can be recorded if reliable urgency labels cannot be sourced. |
| TT-ADR-06 | Open | Select compact checkpoint, max token length, and performance budget after CPU or GPU availability and validation runs are measured. |

The described functionality is planned. Runtime verification is pending.
