"""C3 label-count contracts; no model or vectorizer fitting is performed."""

import hashlib

import pytest

from src.data import PROJECT_ROOT, read_tickets
from src.text import TICKET_CATEGORIES, ticket_class_balance


def test_subset_counts_keep_brief_order_and_zero_count_classes():
    labels = ["refund_status", "late_delivery", "refund_status"]
    original = labels.copy()
    result = ticket_class_balance(labels)
    assert [row["category"] for row in result] == list(TICKET_CATEGORIES)
    rows = {row["category"]: row for row in result}
    assert rows["refund_status"]["count"] == 2
    assert rows["refund_status"]["percentage"] == pytest.approx(200 / 3)
    assert rows["late_delivery"]["count"] == 1
    assert rows["food_quality"]["count"] == 0
    assert rows["food_quality"]["percentage"] == 0.0
    assert sum(row["count"] for row in result) == len(labels)
    assert sum(row["percentage"] for row in result) == pytest.approx(100)
    assert labels == original


def test_tuple_and_empty_inputs():
    assert ticket_class_balance(("refund_status",)) == ticket_class_balance(
        ["refund_status"]
    )
    assert ticket_class_balance([]) == [
        {"category": category, "count": 0, "percentage": 0.0}
        for category in TICKET_CATEGORIES
    ]


@pytest.mark.parametrize("labels", ["refund_status", None, {"refund_status": 1}, 3])
def test_invalid_category_container_rejected(labels):
    with pytest.raises(TypeError, match="sequence"):
        ticket_class_balance(labels)


@pytest.mark.parametrize("label", [None, "", "  ", float("nan"), 1, ["refund_status"]])
def test_missing_or_invalid_labels_rejected(label):
    with pytest.raises(ValueError, match="nonempty strings"):
        ticket_class_balance([label])


@pytest.mark.parametrize("label", ["other", "Refund_status", "refund_status "])
def test_unknown_labels_are_not_silently_changed(label):
    with pytest.raises(ValueError, match="Unknown ticket categories"):
        ticket_class_balance(["late_delivery", label])


def test_all_900_tickets_have_six_equal_counts_without_mutating_inputs():
    path = PROJECT_ROOT / "data/raw/tickets.csv"
    before_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    tickets = read_tickets(path)
    original = tickets.copy(deep=True)
    result = ticket_class_balance(tickets["category"].tolist())
    assert len(result) == 6
    assert sum(row["count"] for row in result) == len(tickets) == 900
    assert all(row["count"] == 150 for row in result)
    assert all(row["percentage"] == pytest.approx(100 / 6) for row in result)
    assert tickets.equals(original)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before_hash
