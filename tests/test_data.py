"""Data contracts and rejection cases; canonical files are read-only inputs."""

import json

import pandas as pd
import pytest

from src.data import (
    PROJECT_ROOT,
    audit_orders,
    clean_orders,
    cleaning_statistics,
    read_orders,
    read_tickets,
)


@pytest.fixture
def raw_orders():
    return read_orders("data/raw/orders.csv")


def test_loaders_and_raw_audit_are_nonmutating(raw_orders):
    original = raw_orders.copy(deep=True)
    audit = audit_orders(raw_orders)
    assert audit["shape"] == (4080, 21)
    assert audit["duplicate_count"] == 80
    assert audit["dtypes"] == {
        name: str(dtype) for name, dtype in raw_orders.dtypes.items()
    }
    assert audit["missing_counts"]["restaurant_rating"] == 169
    assert audit["missing_counts"]["customer_age"] == 195
    assert sum(audit["missing_counts"].values()) == 364
    pd.testing.assert_frame_equal(
        audit["numeric_describe"], raw_orders.select_dtypes(include="number").describe()
    )
    pd.testing.assert_frame_equal(raw_orders, original)
    assert read_tickets("data/raw/tickets.csv").shape == (900, 4)


def test_loader_paths_are_repository_relative(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert read_orders("data/raw/orders.csv").shape == (4080, 21)
    temporary_csv = tmp_path / "tickets.csv"
    temporary_csv.write_text(
        "ticket_text,category\nhello,app_or_account\n", encoding="utf-8"
    )
    assert read_tickets(temporary_csv).iloc[0]["ticket_text"] == "hello"
    with pytest.raises(FileNotFoundError):
        read_orders(tmp_path / "absent.csv")


def test_cleaning_invariants_and_persisted_statistics(raw_orders):
    original = raw_orders.copy(deep=True)
    clean = clean_orders(raw_orders)
    assert clean.shape == (4000, 22)
    assert clean.isna().sum().sum() == 0
    assert clean.order_id.is_unique
    assert pd.api.types.is_datetime64_any_dtype(clean.order_date)
    assert pd.api.types.is_bool_dtype(clean.is_high_value_order)
    assert clean.refund_requested.sum() == 427
    assert clean.customer_id.nunique() == 1048
    assert clean.is_high_value_order.sum() == 410
    assert clean.loc[clean.order_value_inr.ge(4500), "is_high_value_order"].all()
    assert clean.order_value_inr.ge(4500).sum() == 8
    assert clean.restaurant_rating.isin([4.1]).any()
    unique = raw_orders.drop_duplicates(keep="first")
    expected_ids = unique.order_id.tolist()
    assert clean.order_id.tolist() == expected_ids
    indexed = clean.set_index("order_id")
    for column, expected_median in (("restaurant_rating", 4.1), ("customer_age", 41.0)):
        missing_ids = unique.loc[unique[column].isna(), "order_id"]
        assert indexed.loc[missing_ids, column].eq(expected_median).all()
    metadata = json.loads(
        (PROJECT_ROOT / "data/processed/cleaning_metadata.json").read_text(
            encoding="utf-8"
        )
    )
    for name, expected in cleaning_statistics(raw_orders).items():
        assert metadata[name] == expected
    pd.testing.assert_frame_equal(raw_orders, original)


def test_iqr_boundary_is_strict_and_no_outlier_is_deleted(raw_orders):
    sample = raw_orders.drop_duplicates().head(9).copy()
    sample["order_value_inr"] = [100, 100, 200, 200, 300, 300, 400, 700, 701]
    clean = clean_orders(sample)
    # Q1=200, Q3=400, so the upper fence is 700 exactly.
    assert clean.order_value_inr.tolist() == sample.order_value_inr.tolist()
    assert not clean.loc[clean.order_value_inr.eq(700), "is_high_value_order"].item()
    assert clean.loc[clean.order_value_inr.eq(701), "is_high_value_order"].item()


@pytest.mark.parametrize("column", ["restaurant_rating", "customer_age"])
def test_cleaning_rejects_unidentifiable_imputation(raw_orders, column):
    raw_orders[column] = float("nan")
    with pytest.raises(ValueError, match="no observed values"):
        clean_orders(raw_orders)


def test_cleaning_rejects_conflicting_ids_and_invalid_dates(raw_orders):
    conflict = raw_orders.drop_duplicates().head(2).copy()
    conflict.loc[conflict.index[1], "order_id"] = conflict.iloc[0].order_id
    with pytest.raises(ValueError, match="unique order_id"):
        clean_orders(conflict)
    invalid_date = raw_orders.copy()
    invalid_date.loc[invalid_date.index[0], "order_date"] = "31-02-2026"
    with pytest.raises(ValueError):
        clean_orders(invalid_date)


def test_cleaning_rejects_missing_columns_and_unhandled_missingness(raw_orders):
    with pytest.raises(ValueError, match="Missing required columns"):
        clean_orders(raw_orders.drop(columns="restaurant_rating"))
    raw_orders.loc[raw_orders.index[0], "city"] = None
    with pytest.raises(ValueError, match="Missing values remain"):
        clean_orders(raw_orders)
