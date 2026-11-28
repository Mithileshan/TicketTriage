# Data contracts

## Training records

| Field | Type | Constraints |
|---|---|---|
| ticket_id | string | Nonempty, unique in the canonical dataset |
| text | string | Nonempty after normalization. Compose approved source fields deterministically |
| category | string | Required and recognized by the dataset-specific category map |
| urgency | string or null | Source-annotated or independently verified, using a documented mapping |
| group_id | string | Derived from conversation identifiers or duplicate grouping, used for split isolation |

Source manifests record canonical URL, exact revision, license, checksum, source field mappings, and dataset filters. Derive group IDs before splitting. Preserve label vocabulary and split membership in a manifest. Document dropped records and train-only preprocessing. Do not infer urgency ground truth from category, sentiment, keywords, or model output.

## Model bundle

The manifest contains schema and model versions, model family, label maps, preprocessing configuration, file checksums, dependency versions, dataset and split reference, and whether urgency is supported. Record train seeds and the selected validation configuration. Store model files, tokenizers or vectorizers, and any approved calibration parameters together. Load scikit-learn deserialization artifacts only from trusted sources because the serialization can execute code. Prefer a non-executable tensor format for transformer weights.

## Inference record

One input contains `text`. Each prediction returns the category label and a finite confidence score in [0, 1]. Urgency returns the same fields when available, otherwise `null`. Confidence represents a model score. Claim calibration only after held-out measurement.

The described functionality is planned. Runtime verification is pending.

## Verified dataset audit

Training will use Leonardo Santiago Benitez Pereira's primary release [Classification of IT Support Tickets, version 2](https://doi.org/10.5281/zenodo.7648117), licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The source describes real user-written tickets from an IT support provider in Florianópolis, Brazil. Three IT support professionals manually assigned categories in 2020. The author reports automated, rules-based, and manual de-identification. This audit inspected only aggregate metadata and kept ticket text in ignored local storage. Attribute the author and source when publishing evaluation derived from this dataset, and disclose any adaptations. The [Tasksource mirror revision](https://huggingface.co/datasets/tasksource/it-support-tickets/tree/e0bbdcb96c84feaa394aaae9c48f8ba4b818451b) provides a cross-reference. The training input is the primary CSV release.

| File | Rows | Fields | SHA-256 |
|---|---:|---|---|
| `X_train.csv` | 1,572 | `id`, `text` | `789712f97fb472544eeb82d8f5a142ed46e0bf254c6c34ac53a9f1575a9d460e` |
| `y_train.csv` | 1,572 | `id`, `category_truth` | `cb851ff4d5e792886504b3040bcc85a5dbf94514d31293eddd6d69fcb7278d53` |
| `X_test.csv` | 657 | `id`, `text` | `4b808bc32c57f063960a3a4e7a4a30769c96be8143649aadc86835f4cb9763e5` |
| `y_test.csv` | 657 | `id`, `category_truth` | `2b10db5e2f071e649efb3d40dd007ec62bc661f35b4afaf44117a00865760f94` |

All four downloads matched their publisher-provided MD5 checksums. Joining the UTF-8 CSVs by `id` was one-to-one within each split. No IDs occurred in both splits. All joined rows contained nonblank normalized text and a category. The source describes English, German, Portuguese, and Spanish as predominant. The files have no language field, so language-level counts and scores are unavailable from source annotations. There is no urgency field. Category predictions are supported by source labels, and urgency remains unsupported with an explicit null output.

| Category | Published train | Published test |
|---|---:|---:|
| Active Directory | 84 | 49 |
| Computer-Services | 65 | 41 |
| EOL | 45 | 58 |
| Fileservice | 546 | 138 |
| O365 | 127 | 92 |
| Software | 164 | 58 |
| Support general | 541 | 221 |

### Duplicate groups and split policy

The audit uses Unicode NFKC, case folding, and collapsed whitespace for exact normalized grouping. To form the template grouping key, replace case-insensitive bracketed spans matching the character class of letters A–Z, underscore, space, or hyphen with `[MASK]`, then replace each run matching Python's Unicode decimal digit class with `#`. Collapse whitespace again. Grouping keys serve only to detect overlap. Feed the approved ticket text into the models rather than its masked key.

- Exact normalized duplication beyond the first instance of each text occurred 621 times in published train and 104 times in published test.
- Exact normalized groups straddled the published boundary in 33 cases, affecting 119 train rows and 127 test rows.
- The broader template rule found 36 shared groups, affecting 129 train rows and 136 test rows.

Preserve all 657 published test rows. Before training or validation, exclude the 129 published-training rows whose template key appears in the test set. Split the remaining 1,443 rows into training and validation by template group and verify disjointness across all final partitions. Report comparisons using this adjusted training protocol. Template matching detects repeated forms with superficial changes and leaves paraphrase detection as a further audit. Test metrics remain row-weighted, so repeated forms within test can influence aggregate metrics. Record final class counts and actual split membership in TT-01.02.

### Verified baseline handoff

Reproduce in the project virtual environment from the repository root:

```powershell
./.venv/Scripts/python.exe -m pip install -e '.[test]'
./.venv/Scripts/python.exe -m pytest -q
./.venv/Scripts/python.exe -m tickettriage.train --seed 42
```

Place the four pinned source CSVs in `.runtime/source/` before training. The command writes `splits.json`, `baseline.joblib`, `manifest.json`, and `validation.json` under `.runtime/baseline/`. The manifest records the exact dependency versions and artifact hashes. Keep the split manifest and model local. The baseline artifact must be loaded only from trusted sources.

Using publisher release v2 and seed 42, template grouping removed 129 source-training rows. The first of five deterministic stratified group folds produced 1,265 train and 178 validation rows with disjoint groups. The test set retained all 657 publisher rows and was reserved for comparative evaluation. The TF-IDF (unigrams and bigrams) and logistic regression pipeline learns vocabulary and coefficients only from train.

| Validation metric | Measured result |
|---|---:|
| Accuracy | 0.6966 |
| Macro F1 | 0.6078 |
| Weighted F1 | 0.6686 |

All 45 EOL source-training rows match templates present in the publisher test set and were excluded. The train and validation sets therefore cover six categories. The official test set has 58 EOL rows. Report this unsupported category explicitly in the full seven-category test evaluation. A separate supported-label slice can help explain its effect. The confidence scores are uncalibrated.

Four regression tests passed. Consecutive runs produced byte-identical split, model manifest (including the model checksum), and validation report. Reloading the saved artifact reproduced all 178 validation predictions.
