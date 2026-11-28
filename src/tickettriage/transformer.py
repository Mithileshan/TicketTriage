"""Fine-tune one pretrained multilingual encoder block and a ticket classifier."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from sklearn.metrics import f1_score
from torch import nn
from transformers import AutoModel, AutoTokenizer

from tickettriage.data import load_splits, write_split_manifest

ENCODER = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
ENCODER_REVISION = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
ENCODER_ASSETS = {
    "config.json": "6300193cb75e01cf80c96decef7187dfb33094d97cc1490b7ead6ff134476e4e",
    "model.safetensors": "eaa086f0ffee582aeb45b36e34cdd1fe2d6de2bef61f8a559a1bbc9bd955917b",
    "sentencepiece.bpe.model": "cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865",
    "special_tokens_map.json": "378eb3bf733eb16e65792d7e3fda5b8a4631387ca04d2015199c4d4f22ae554d",
    "tokenizer.json": "2c3387be76557bd40970cec13153b3bbf80407865484b209e655e5e4729076b8",
    "tokenizer_config.json": "5036ea374ffedd706e3bef33e2e0d6953cb868ef8a490e76e32ba0faa37a6b9b",
}
MAX_LENGTH = 96
BATCH_SIZE = 16
EPOCHS = 3


class TicketEncoder(nn.Module):
    def __init__(self, encoder: nn.Module, label_count: int):
        super().__init__()
        self.encoder = encoder
        self.encoder.requires_grad_(False)
        self.encoder.encoder.layer[-1].requires_grad_(True)
        self.classifier = nn.Linear(encoder.config.hidden_size, label_count)

    def forward(self, batch):
        features = self.encoder(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1)
        pooled = (features * mask).sum(1) / mask.sum(1).clamp_min(1)
        return self.classifier(pooled)


def load_encoder(directory: Path, label_count: int):
    for filename, checksum in ENCODER_ASSETS.items():
        with (directory / filename).open("rb") as handle:
            digest = hashlib.sha256()
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        if digest.hexdigest() != checksum:
            raise ValueError(f"Encoder asset checksum mismatch: {filename}")
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    encoder = AutoModel.from_pretrained(directory, local_files_only=True, use_safetensors=True)
    return TicketEncoder(encoder, label_count), tokenizer


def tokenize(tokenizer, texts):
    return tokenizer(
        texts, truncation=True, max_length=MAX_LENGTH, padding=True,
        return_tensors="pt",
    )


def probabilities(model, tokenizer, texts, batch_size=BATCH_SIZE):
    model.eval()
    with torch.inference_mode():
        rows = [
            model(tokenize(tokenizer, texts[start:start + batch_size])).softmax(1).numpy()
            for start in range(0, len(texts), batch_size)
        ]
    return np.concatenate(rows)


def load_finetuned(model_dir, encoder_dir):
    manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest["encoder_revision"] != ENCODER_REVISION:
        raise ValueError("Unexpected encoder revision")
    if manifest["encoder_sha256"] != ENCODER_ASSETS["model.safetensors"]:
        raise ValueError("Pretrained encoder checksum mismatch")
    tuned_path = model_dir / "tuned.safetensors"
    if hashlib.sha256(tuned_path.read_bytes()).hexdigest() != manifest["weights_sha256"]:
        raise ValueError("Tuned weight checksum mismatch")
    model, tokenizer = load_encoder(encoder_dir, len(manifest["labels"]))
    weights = load_file(tuned_path)
    block = {name.removeprefix("block."): weight for name, weight in weights.items() if name.startswith("block.")}
    classifier = {
        name.removeprefix("classifier."): weight
        for name, weight in weights.items() if name.startswith("classifier.")
    }
    model.encoder.encoder.layer[-1].load_state_dict(block)
    model.classifier.load_state_dict(classifier)
    return model, tokenizer, manifest["labels"]


def fit_transformer(source, encoder_dir, baseline_dir, output, seed):
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    splits = load_splits(source, seed)
    output.mkdir(parents=True, exist_ok=True)
    split_path = output / "splits.json"
    write_split_manifest(split_path, splits, seed)
    if split_path.read_bytes() != (baseline_dir / "splits.json").read_bytes():
        raise ValueError("Transformer split differs from the baseline split")
    labels = sorted({ticket.category for ticket in splits.train})
    label_ids = {label: index for index, label in enumerate(labels)}
    model, tokenizer = load_encoder(encoder_dir, len(labels))
    optimizer = torch.optim.AdamW(
        (weight for weight in model.parameters() if weight.requires_grad), lr=1e-4,
    )
    loss_function = nn.CrossEntropyLoss()
    generator = torch.Generator().manual_seed(seed)
    valid_texts = [ticket.text for ticket in splits.validation]
    valid_ids = [label_ids[ticket.category] for ticket in splits.validation]
    best_score = -1.0
    history = []
    weights_path = output / "tuned.safetensors"

    for epoch in range(1, EPOCHS + 1):
        started = time.perf_counter()
        model.eval()
        model.encoder.encoder.layer[-1].train()
        loss_total = 0.0
        order = torch.randperm(len(splits.train), generator=generator).tolist()
        for start in range(0, len(order), BATCH_SIZE):
            tickets = [splits.train[index] for index in order[start:start + BATCH_SIZE]]
            batch = tokenize(tokenizer, [ticket.text for ticket in tickets])
            targets = torch.tensor([label_ids[ticket.category] for ticket in tickets])
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(model(batch), targets)
            loss.backward()
            optimizer.step()
            loss_total += loss.item() * len(tickets)

        valid_scores = probabilities(model, tokenizer, valid_texts)
        macro_f1 = f1_score(valid_ids, valid_scores.argmax(1), average="macro")
        result = {
            "epoch": epoch,
            "training_loss": loss_total / len(splits.train),
            "validation_macro_f1": macro_f1,
            "elapsed_seconds": time.perf_counter() - started,
        }
        history.append(result)
        print(json.dumps(result), flush=True)
        if macro_f1 > best_score:
            best_score = macro_f1
            best_epoch = epoch
            best_predictions = valid_scores
            weights = {f"block.{key}": value.contiguous() for key, value in model.encoder.encoder.layer[-1].state_dict().items()}
            weights.update({f"classifier.{key}": value.contiguous() for key, value in model.classifier.state_dict().items()})
            save_file(weights, weights_path)

    manifest = {
        "schema_version": 1,
        "model_version": "minilm-v1",
        "model_family": "multilingual-minilm",
        "encoder": ENCODER,
        "encoder_revision": ENCODER_REVISION,
        "encoder_sha256": ENCODER_ASSETS["model.safetensors"],
        "weights_sha256": hashlib.sha256(weights_path.read_bytes()).hexdigest(),
        "labels": labels,
        "urgency_supported": False,
        "seed": seed,
        "best_epoch": best_epoch,
        "history": history,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    restored, restored_tokenizer, _ = load_finetuned(output, encoder_dir)
    np.testing.assert_allclose(probabilities(restored, restored_tokenizer, valid_texts), best_predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(".runtime/source"))
    parser.add_argument("--encoder", type=Path, default=Path(".runtime/encoder"))
    parser.add_argument("--baseline", type=Path, default=Path(".runtime/baseline"))
    parser.add_argument("--output", type=Path, default=Path(".runtime/transformer"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    fit_transformer(args.source, args.encoder, args.baseline, args.output, args.seed)


if __name__ == "__main__":
    main()
