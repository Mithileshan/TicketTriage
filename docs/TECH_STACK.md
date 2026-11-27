# Technology stack

| Layer | Proposed technology | Role |
|---|---|---|
| Environment | Python 3.10 with a repository-local virtual environment | Isolate dependencies and provide a CPU development target |
| Baseline | scikit-learn TF-IDF and logistic regression | Establish a fast, interpretable comparison |
| Transformer | Hugging Face Transformers and PyTorch | Fine-tune a compact pretrained encoder for text classification |
| Serving | Flask and a production WSGI server | Validate JSON requests and expose the shared predictor |
| Verification | pytest, scikit-learn metrics, and GitHub Actions | Test contracts and compute reproducible evaluation |
| Deployment | Docker and a mounted model bundle | Run offline inference with explicitly provisioned artifacts |

Select exact dependency versions and encoder revision after checking platform compatibility and license terms. Keep training dependencies optional for baseline-only inference if packaging permits. Pin the dataset revision and any encoder revision in the training recipe.

The described functionality is planned. Runtime verification is pending.
