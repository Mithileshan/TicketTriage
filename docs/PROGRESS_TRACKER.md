# Progress tracker

| Item | Verified state |
|---|---|
| Project status | Phase 1 complete for portfolio use |
| Model | Multilingual MiniLM selected on validation, then scored on the 657-ticket official test after freeze |
| Quality | 70.62% accuracy, 0.5778 macro F1 and 0.6628 weighted F1 across seven source labels |
| Runtime | CLI, Flask, and native Waitress verified on the real frozen model. Warm single HTTP p50 about 31 ms. |
| CI and Docker | 22 tests, locked clean build, Compose readiness and HTTP prediction passed. Container smoke used a synthetic baseline bundle. |
| Limitations | Six trainable categories. EOL lacks an independent training group. Urgency lacks verified labels and is null. Confidence is uncalibrated. |
| Next project | AgentFlow, starting with its core workflow epic |

See the [evaluation](MODEL_EVALUATION.md), [deployment instructions](DEPLOYMENT.md), and [passing hosted workflow](https://github.com/Mithileshan/TicketTriage/actions/runs/46101045434).
