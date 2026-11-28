"""Read the pinned ticket release and isolate repeated templates by split."""

import csv
import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from sklearn.model_selection import StratifiedGroupKFold

SOURCE_DOI = "10.5281/zenodo.7648117"
SOURCE_SHA256 = {
    "X_train.csv": "789712f97fb472544eeb82d8f5a142ed46e0bf254c6c34ac53a9f1575a9d460e",
    "y_train.csv": "cb851ff4d5e792886504b3040bcc85a5dbf94514d31293eddd6d69fcb7278d53",
    "X_test.csv": "4b808bc32c57f063960a3a4e7a4a30769c96be8143649aadc86835f4cb9763e5",
    "y_test.csv": "2b10db5e2f071e649efb3d40dd007ec62bc661f35b4afaf44117a00865760f94",
}
CATEGORIES = (
    "Active Directory", "Computer-Services", "EOL", "Fileservice",
    "O365", "Software", "Support general",
)


def template_key(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    masked = re.sub(r"\[[A-Z_ -]+\]", "[MASK]", normalized, flags=re.I)
    masked = re.sub(r"\d+", "#", masked)
    return " ".join(masked.split())


@dataclass(frozen=True)
class Ticket:
    identifier: str
    text: str
    category: str

    @property
    def group(self) -> str:
        return template_key(self.text)


@dataclass(frozen=True)
class TicketSplits:
    train: tuple[Ticket, ...]
    validation: tuple[Ticket, ...]
    test: tuple[Ticket, ...]
    excluded: tuple[Ticket, ...]


def _read_column(path: Path, name: str) -> dict[str, str]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["id", name]:
            raise ValueError(f"Unexpected fields in {path.name}")
        values = {}
        for row in reader:
            identifier = row["id"]
            value = row[name]
            if None in row or not identifier or identifier in values or not value or not value.strip():
                raise ValueError(f"Invalid record at line {reader.line_num} in {path.name}")
            values[identifier] = value
    return values


def _load_partition(source: Path, partition: str) -> tuple[Ticket, ...]:
    texts = _read_column(source / f"X_{partition}.csv", "text")
    labels = _read_column(source / f"y_{partition}.csv", "category_truth")
    if texts.keys() != labels.keys() or set(labels.values()) != set(CATEGORIES):
        raise ValueError(f"Invalid category data in {partition} partition")
    return tuple(Ticket(identifier, texts[identifier], labels[identifier]) for identifier in sorted(texts))


def split_tickets(
    source_train: tuple[Ticket, ...], source_test: tuple[Ticket, ...], seed: int,
) -> TicketSplits:
    identifiers = [ticket.identifier for ticket in (*source_train, *source_test)]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("Ticket IDs must be globally unique")

    test_groups = {ticket.group for ticket in source_test}
    candidates = tuple(
        sorted((ticket for ticket in source_train if ticket.group not in test_groups), key=lambda ticket: ticket.identifier)
    )
    excluded = tuple(
        sorted((ticket for ticket in source_train if ticket.group in test_groups), key=lambda ticket: ticket.identifier)
    )
    groups = [ticket.group for ticket in candidates]
    labels = [ticket.category for ticket in candidates]
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    train_indices, validation_indices = next(folds.split(candidates, labels, groups))
    result = TicketSplits(
        train=tuple(candidates[index] for index in train_indices),
        validation=tuple(candidates[index] for index in validation_indices),
        test=tuple(sorted(source_test, key=lambda ticket: ticket.identifier)),
        excluded=excluded,
    )
    categories = set(labels)
    train_groups = {ticket.group for ticket in result.train}
    validation_groups = {ticket.group for ticket in result.validation}
    if train_groups & validation_groups or (train_groups | validation_groups) & test_groups:
        raise ValueError("Template groups overlap partitions")
    if any({ticket.category for ticket in split} != categories for split in (result.train, result.validation)):
        raise ValueError("Train and validation must both cover all candidate labels")
    return result


def load_splits(source: Path, seed: int) -> TicketSplits:
    for filename, checksum in SOURCE_SHA256.items():
        if hashlib.sha256((source / filename).read_bytes()).hexdigest() != checksum:
            raise ValueError(f"Source checksum mismatch for {filename}")
    return split_tickets(_load_partition(source, "train"), _load_partition(source, "test"), seed)


def write_split_manifest(destination: Path, splits: TicketSplits, seed: int) -> None:
    manifest = {
        "schema_version": 1,
        "source_doi": SOURCE_DOI,
        "source_sha256": SOURCE_SHA256,
        "seed": seed,
        "policy": "purge_test_templates_then_stratified_group_5fold_first_fold",
        "partitions": {
            name: [ticket.identifier for ticket in getattr(splits, name)]
            for name in ("train", "validation", "test", "excluded")
        },
    }
    destination.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
