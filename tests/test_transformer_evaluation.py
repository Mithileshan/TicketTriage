import numpy as np
import pytest

from tickettriage.data import Ticket

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from transformers import BertConfig, BertModel

from tickettriage.evaluate import evaluate, expected_calibration_error, verify_confusion_metrics
from tickettriage.transformer import TicketEncoder


def test_encoder_trains_only_last_block_and_classifier():
    config = BertConfig(
        vocab_size=32, hidden_size=8, num_hidden_layers=2,
        num_attention_heads=2, intermediate_size=16,
    )
    model = TicketEncoder(BertModel(config), label_count=2)
    scores = model({
        "input_ids": torch.tensor([[3, 4, 0]]),
        "attention_mask": torch.tensor([[1, 1, 0]]),
    })
    assert scores.shape == (1, 2)
    scores.sum().backward()
    assert all(weight.grad is None for weight in model.encoder.encoder.layer[0].parameters())
    assert any(weight.grad is not None for weight in model.encoder.encoder.layer[-1].parameters())
    assert model.classifier.weight.grad is not None


def test_evaluation_accounts_for_unseen_label():
    tickets = (
        Ticket("1", "invoice", "billing"),
        Ticket("2", "password", "support"),
        Ticket("3", "shutdown", "unseen"),
    )
    labels = ["billing", "support"]
    result = evaluate(
        tickets, labels, lambda texts: np.array([[0.9, 0.1], [0.1, 0.9], [0.8, 0.2]]),
        (*labels, "unseen"),
    )
    assert result["accuracy"] == pytest.approx(2 / 3)
    assert result["class_details"]["unseen"]["support"] == 1
    assert result["class_details"]["unseen"]["recall"] == 0
    assert result["supported_only"]["count"] == 2
    assert result["confusion_matrix"][2] == [1, 0, 0]


def test_calibration_error_accounts_for_confidence_one():
    confidence = np.array([1.0, 0.5])
    assert expected_calibration_error(["a", "a"], ["a", "b"], confidence) == pytest.approx(0.25)


def test_saved_metrics_recompute_and_reject_drift():
    tickets = (
        Ticket("1", "invoice", "billing"),
        Ticket("2", "password", "support"),
        Ticket("3", "shutdown", "unseen"),
    )
    metrics = evaluate(
        tickets, ["billing", "support"],
        lambda texts: np.array([[0.9, 0.1], [0.1, 0.9], [0.8, 0.2]]),
        ("billing", "support", "unseen"),
    )
    official_counts = {"billing": 1, "support": 1, "unseen": 1}
    verify_confusion_metrics(metrics, official_counts)
    metrics["macro_f1"] = 1.0
    with pytest.raises(ValueError, match="macro_f1"):
        verify_confusion_metrics(metrics, official_counts)
