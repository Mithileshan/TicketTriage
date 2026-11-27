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

## Candidate source and scope

The preferred category benchmark uses [Classification of IT Support Tickets](https://doi.org/10.5281/zenodo.7648117), distributed as [tasksource/it-support-tickets](https://huggingface.co/datasets/tasksource/it-support-tickets) under CC BY 4.0. The release describes 2,229 real anonymized tickets with seven manually assigned categories and no urgency labels. Pin and verify the dataset revision and source checksum in TT-01.01. Map `label` to category and set urgency to null. Retain the published test boundary when groups do not cross it. If overlap is found, document how groups were isolated and identify the evaluation as different from the published split.

The [Tobi-Bueck customer support dataset](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets) lists priorities under CC BY-NC 4.0, but its published card does not establish annotation provenance. Treat production urgency prediction as unsupported until a suitable source is verified.
