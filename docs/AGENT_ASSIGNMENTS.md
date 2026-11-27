# Agent assignments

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
