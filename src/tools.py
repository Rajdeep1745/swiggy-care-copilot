"""E1: read-only local care tools sharing validated order lookup and inference."""

from functools import lru_cache
import re
from typing import Any

from src.data import read_orders
from src.llm import load_min_score
from src.predict import RISK_THRESHOLD, predict_one
from src.rag import load_store, retrieve

ORDER_ID = re.compile(r"ORD[0-9]{6}")
ORDER_CANDIDATE = re.compile(
    r"\b(?i:ORD)(?=[0-9]|\b|[A-Z]|[A-Za-z]*[0-9])[^\s.,!?;:()\[\]{}\"']*"
)


@lru_cache(maxsize=1)
def _orders() -> dict[str, dict[str, Any]]:
    frame = read_orders("data/processed/orders_clean.csv")
    if frame.order_id.duplicated().any():
        raise ValueError("Cleaned order IDs must be unique")
    return {row["order_id"]: row for row in frame.to_dict("records")}


def clear_tool_cache() -> None:
    """Refresh order data after an intentional artifact replacement."""
    _orders.cache_clear()


def _lookup(order_id: Any) -> dict[str, Any]:
    if not isinstance(order_id, str) or not ORDER_ID.fullmatch(order_id):
        return {"error": "Order ID must match ORD followed by exactly six digits."}
    row = _orders().get(order_id)
    return (
        dict(row) if row is not None else {"error": f"Order {order_id} was not found."}
    )


def get_order_details(order_id: str) -> dict[str, Any]:
    """Return cleaned order details and signed delay, or an ID error dictionary."""
    row = _lookup(order_id)
    if "error" in row:
        return row
    fields = (
        "order_id",
        "city",
        "payment_mode",
        "promised_eta_min",
        "actual_delivery_min",
        "order_value_inr",
        "membership_level",
    )
    return {key: row[key] for key in fields} | {
        "delay_min": row["actual_delivery_min"] - row["promised_eta_min"]
    }


def compensation_amount(delay_min: float) -> int:
    """Apply P01 inclusively; negative delay receives zero synthetic credit."""
    return 100 if delay_min >= 60 else 50 if delay_min >= 30 else 0


def check_delay_compensation(order_id: str) -> dict[str, Any]:
    """Calculate synthetic P01 eligibility; never issue a payment or refund."""
    row = _lookup(order_id)
    if "error" in row:
        return row
    delay = row["actual_delivery_min"] - row["promised_eta_min"]
    return {
        "order_id": order_id,
        "delay_min": delay,
        "compensation_inr": compensation_amount(delay),
        "policy_id": "P01",
    }


def predict_refund_risk(order_id: str) -> dict[str, Any]:
    """Score a cleaned order with cached v2 inference; flags require human review."""
    row = _lookup(order_id)
    if "error" in row:
        return row
    probability = predict_one(row)
    return {
        "order_id": order_id,
        "risk_probability": probability,
        "threshold": RISK_THRESHOLD,
        "flag": probability >= RISK_THRESHOLD,
    }


def search_policy(query: str) -> dict[str, Any]:
    """Return descending top-three policy chunks and saved D6 sufficiency."""
    if not isinstance(query, str) or not query.strip():
        return {"error": "Policy query must be a nonempty string."}
    store = load_store()
    chunks = retrieve(query, k=3, store=store)
    minimum = load_min_score(store)
    return {
        "results": chunks,
        "min_score": minimum,
        "sufficient": bool(chunks and chunks[0]["score"] >= minimum),
    }
