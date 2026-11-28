# TicketTriage model evaluation

## Dataset and scope

The category benchmark uses Leonardo Santiago Benitez Pereira's anonymized CC BY 4.0 release. The predecessor version has the same checksums for all four CSVs. It provides no independent EOL examples. The retained 657-row test set contains 58 EOL tickets, while template leakage removal excludes all 45 original EOL training rows. Models therefore predict six categories. Full-test scores still measure all seven source categories, and the report includes a separate supported-category slice. [Primary dataset v2](https://doi.org/10.5281/zenodo.7648117) · [Primary dataset v1](https://doi.org/10.5281/zenodo.7384758)

The primary source gives no urgency labels. A second CC BY 4.0 corpus documents organizational priority and messages from a curated conversation subset. Its priority policy is operational and source-specific, and its messages may occur after initial ticket intake. No validated mapping to urgency for this corpus was established. The predictor therefore returns null for urgency. [Mendeley Help Desk Tickets v3](https://doi.org/10.17632/btm76zndnt.3) · [Processed view](https://huggingface.co/datasets/tasksource/help-desk-tickets)

## Frozen protocol

1. Fit an unweighted logistic baseline and a version using inverse-frequency class weighting on the same grouped training partition.
2. Run one local CPU fine-tuning experiment with Apache-2.0 multilingual MiniLM. Freeze embeddings and the first 11 blocks, update only the final encoder block and a new linear classification head, and use attention-mask mean pooling. Run three epochs with AdamW at 0.0001, batch size 16, max 96 tokens, seed 42, and four Torch intra-op threads. Select the earliest epoch with highest validation macro F1. [Pinned pretrained encoder](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/tree/e8f8c211226b894fcb81acc59f3b34ba3efd5f42)
3. Select the candidate with highest validation macro F1. Break ties in order of unweighted logistic, class-balanced logistic, and transformer. Record the model and split hashes before held-out scoring. Audit top-label expected calibration error in 10 equal-width bins and supported-label log loss. Retain raw scores because the only development holdout is small and also used for model selection.
4. Compare the frozen candidates once on the same official test set. Include the EOL class in full-test macro metrics. Collect batch-one preprocessing and prediction latency after five warmup predictions over the first 32 test records in deterministic ID order. Do not use the test scores to tune or select a candidate.

The split and local outputs contain no raw ticket text in Git. The class-weighted baseline and epoch comparison are scoped experiments, with transformer learning rate and batch size fixed. Results apply to this source and validation protocol. They do not establish cross-organization performance or language-specific quality.

## Reproduction

Use the source files and hashes in [Data contracts](DATA_CONTRACTS.md#verified-dataset-audit). Run installation and training in the repository's own virtual environment. On Windows, starting from the repository root:

```powershell
$env:PIP_CACHE_DIR = Join-Path (Get-Location) '.runtime/pip-cache'
./.venv/Scripts/python.exe -m pip install 'torch==2.6.0+cpu' --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
./.venv/Scripts/python.exe -m pip install -e '.[test,transformer]'
$encoder = 'https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/resolve/e8f8c211226b894fcb81acc59f3b34ba3efd5f42'
[void](New-Item -ItemType Directory -Path '.runtime/encoder' -Force)
foreach ($file in @('config.json', 'model.safetensors', 'sentencepiece.bpe.model', 'special_tokens_map.json', 'tokenizer.json', 'tokenizer_config.json')) {
    curl.exe -fsSL --output ".runtime/encoder/$file" "$encoder/$file"
    if ($LASTEXITCODE -ne 0) { throw "Encoder download failed: $file" }
}
$env:HF_HOME = Join-Path (Get-Location) '.runtime/hf'
$env:HF_HUB_OFFLINE = '1'
./.venv/Scripts/python.exe -m pytest -q
./.venv/Scripts/python.exe -m tickettriage.train
./.venv/Scripts/python.exe -m tickettriage.transformer
./.venv/Scripts/python.exe -m tickettriage.evaluate select
./.venv/Scripts/python.exe -m tickettriage.evaluate test
./.venv/Scripts/python.exe -m tickettriage.cli --text 'I was locked out and need access reset.'
```

Use a fresh model-output runtime for a new independent experiment. Selection refuses to replace an existing one after test scoring, and test scoring verifies the frozen artifact hashes. The JSON reports in `.runtime/comparison/` contain per-class precision, recall, F1, support, confusion matrices, latency, and the selection hash. Treat the local joblib bundles as trusted-only files. Model weights downloaded from Hugging Face and tuned tensors are loaded from safetensors, and the offline loader verifies all encoder asset checksums. No paid APIs or accelerators are used.

## Measured results

The experiment ran locally on an Intel Core i5-12450H with PyTorch 2.6.0+cpu and Transformers 4.51.3. The single run selected epoch 3 and reloading its tuned safetensors reproduced validation probabilities. No paid services were used.

| MiniLM epoch | Training loss | Validation macro F1 | CPU wall seconds |
|---:|---:|---:|---:|
| 1 | 0.9462 | 0.5238 | 28.0 |
| 2 | 0.5254 | 0.6631 | 32.4 |
| 3 | 0.3947 | 0.7668 | 29.2 |

Validation results cover 178 examples and six trained categories.

| Model | Accuracy | Macro F1 | Top-label calibration error | Log loss |
|---|---:|---:|---:|---:|
| TF-IDF logistic | 0.6966 | 0.6078 | 0.1221 | 0.9184 |
| Class-balanced TF-IDF logistic | 0.6573 | 0.6672 | 0.1302 | 0.9550 |
| Multilingual MiniLM | 0.7865 | 0.7668 | 0.0651 | 0.6583 |

Class weighting increased validation macro F1 from 0.6078 to 0.6672 while reducing accuracy. The MiniLM candidate achieved the highest validation macro F1 and lowest observed calibration error. The freeze receipt SHA-256 is `6b65fc2aa990c4b7e02d4ad0b6f336d1382adf5223a04f69f3aaf879a9e7a3f2`. The held-out report verified the candidate and split hashes against that receipt before scoring.

| Model | Test accuracy | Macro F1 | Weighted F1 | Macro precision | Macro recall | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| TF-IDF logistic | 0.6027 | 0.4189 | 0.5428 | 0.6462 | 0.4038 | 0.50 | 0.96 |
| Class-balanced TF-IDF logistic | 0.5951 | 0.5034 | 0.5960 | 0.5206 | 0.5378 | 0.53 | 0.64 |
| Multilingual MiniLM | 0.7062 | 0.5778 | 0.6628 | 0.6225 | 0.5805 | 17.27 | 28.96 |

Full test metrics use all 657 records and seven source labels. On the 599 test records whose labels are supported, MiniLM accuracy is 0.7746 and macro F1 is 0.6889. The latency figures cover predictor calls, including tokenizer or vectorizer work, after warmup on the local CPU. They exclude server and network overhead.

### MiniLM per-class results

| Category | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Active Directory | 49 | 0.7143 | 0.2041 | 0.3175 |
| Computer-Services | 41 | 0.8333 | 0.7317 | 0.7792 |
| EOL | 58 | 0.0000 | 0.0000 | 0.0000 |
| Fileservice | 138 | 0.9241 | 0.9710 | 0.9470 |
| O365 | 92 | 0.6915 | 0.7065 | 0.6989 |
| Software | 58 | 0.5763 | 0.5862 | 0.5812 |
| Support general | 221 | 0.6181 | 0.8643 | 0.7208 |

Confusion matrix rows are true categories and columns are predictions. AD is Active Directory, CS is Computer-Services, FS is Fileservice, SW is Software, and SG is Support general.

| True category | AD | CS | EOL | FS | O365 | SW | SG |
|---|---:|---:|---:|---:|---:|---:|---:|
| AD | 10 | 0 | 0 | 6 | 5 | 4 | 24 |
| CS | 0 | 30 | 0 | 1 | 2 | 5 | 3 |
| EOL | 0 | 0 | 0 | 0 | 0 | 0 | 58 |
| FS | 0 | 0 | 0 | 134 | 0 | 2 | 2 |
| O365 | 2 | 2 | 0 | 2 | 65 | 2 | 19 |
| SW | 1 | 3 | 0 | 0 | 8 | 34 | 12 |
| SG | 1 | 1 | 0 | 2 | 14 | 12 | 191 |

The benchmark's major failure cases include unsupported EOL tickets and overlap among supported categories. Inspect the confusion matrix and template membership before changing features. Inspect model labels and artifact hashes first if prediction output changes after a deployment. The model logit vector only has six outputs, so model confidence cannot establish that an incoming ticket belongs to an unsupported category.

## Interview notes

- Explain how train-only TF-IDF, frozen validation selection, and separate held-out evaluation prevent common leakage paths.
- Explain why purge-and-group splitting preserves a standard test boundary while exposing the EOL training gap. Discuss the trade-off with fully resplitting the corpus and losing direct comparability.
- Walk through tokenization, masked pooling, final-block gradients, softmax confidence, and local safetensors reloading.
- Compare class weighting with oversampling. Select by macro F1 so each trained class has equal influence, and report the accuracy and latency costs separately.
- Discuss when to prefer the lexical model for CPU latency, and how more independent validation data could support a calibration decision.

## Service and integrity verification

The results above come from the original held-out scoring run. The subsequent audit reloaded the pinned CSVs, checked source hashes and frozen membership, verified the model and selection receipts, and recomputed accuracy, macro precision and recall, macro and weighted F1, and each per-class result from the saved confusion matrices. All three models passed. Split verification retained all 657 held-out records, and the template overlap check excluded the same 129 published training rows. The audit did not run additional model predictions on the test set.

```powershell
./.venv/Scripts/python.exe -m tickettriage.evaluate audit
./.venv/Scripts/python.exe -m pytest -q
```

The full regression suite passed all 22 cases, including HTTP validation, readiness for missing or corrupt artifacts, ordered batch predictions, sanitized errors and logs, and detection of drift in stored metrics.

A localhost smoke test used the actual frozen MiniLM bundle over HTTP through the Flask app. It confirmed health, readiness, individual predictions, confidence bounds, null urgency, and the same ordered category labels across individual and batched requests. Transport latency was measured over two series of 32 sequential single-ticket requests, with five warmup requests in each series. Three short synthetic tickets were cycled on an Intel Core i5-12450H. Each sample includes payload encoding, localhost HTTP, Flask validation, model inference, and response parsing.

| Round | p50 ms | p95 ms |
|---|---:|---:|
| 1 | 30.98 | 32.37 |
| 2 | 30.58 | 32.43 |

The timing describes the local sequential smoke workload. Per-model predictor-only timings appear above. For service debugging, check readiness before routing traffic, then correlate an individual failure with its response request ID.
