"""Local Part F API using saved inference artifacts and process-local sessions."""

from datetime import datetime
import logging
from threading import RLock
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.agent import run_agent
from src.memory import Memory
from src.predict import ACTIVE_VERSION, RISK_THRESHOLD, load_model, predict_one
from src.text import classify_ticket, lightly_clean_text

app = FastAPI(
    title="CareRelay — Swiggy Care Copilot",
    description=(
        "Local synthetic care support. Flags require human review. "
        "Run one worker; sessions reset on restart and are not shared across workers."
    ),
    version="1.0",
)
sessions: dict[str, Memory] = {}
# Serialize memory mutation so concurrent requests cannot interleave a session turn.
session_lock = RLock()
logger = logging.getLogger(__name__)


class InputModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)


Nonempty = Annotated[str, Field(min_length=1)]
Nonnegative = Annotated[float, Field(ge=0)]
Whole = Annotated[int, Field(ge=0)]


class RiskRequest(InputModel):
    """Complete cleaned order; the target is neither required nor accepted."""

    order_id: Annotated[str, Field(pattern=r"^ORD[0-9]{6}$")]
    customer_id: Nonempty
    order_date: str
    city: Nonempty
    city_tier: Literal["Metro", "Tier-2"]
    cuisine_category: Literal[
        "North Indian", "South Indian", "Biryani", "Fast Food", "Desserts", "Chinese"
    ]
    membership_level: Literal["Basic", "Silver", "Gold"]
    payment_mode: Literal["UPI", "Card", "Cash on Delivery", "Wallet"]
    weather: Literal["Clear", "Rain"]
    order_hour: Annotated[int, Field(ge=0, le=23)]
    items_count: Annotated[int, Field(gt=0)]
    order_value_inr: Nonnegative
    delivery_distance_km: Nonnegative
    promised_eta_min: Annotated[int, Field(gt=0)]
    actual_delivery_min: Whole
    restaurant_rating: Annotated[float, Field(ge=0, le=5)]
    customer_age: Nonnegative
    customer_tenure_days: Whole
    orders_last_90d: Whole
    avg_order_value_inr: Nonnegative
    is_high_value_order: bool

    @field_validator("customer_id", "city")
    @classmethod
    def reject_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("A nonblank string is required")
        return value

    @field_validator("order_date")
    @classmethod
    def validate_date(cls, value: str) -> str:
        for pattern in ("%Y-%m-%d", "%d-%m-%Y"):
            try:
                parsed = datetime.strptime(value, pattern)
            except ValueError:
                continue
            if parsed.strftime(pattern) == value:
                return value
        raise ValueError("Use a valid YYYY-MM-DD or DD-MM-YYYY date")


class TriageRequest(InputModel):
    text: Nonempty

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        if not lightly_clean_text(value):
            raise ValueError("Ticket text must contain words after cleaning")
        return value


class AskRequest(InputModel):
    message: Nonempty
    session_id: Nonempty

    @field_validator("message", "session_id")
    @classmethod
    def reject_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("A nonblank string is required")
        return value


@app.exception_handler(RequestValidationError)
async def invalid_payload(request: Request, error: RequestValidationError):
    """Return JSON-safe validation details without echoing supplied data."""
    return JSONResponse(
        status_code=422,
        content={
            "detail": [
                {key: item[key] for key in ("loc", "msg", "type")}
                for item in error.errors()
            ]
        },
    )


@app.exception_handler(Exception)
async def unexpected_failure(request: Request, error: Exception):
    logger.error("API operation failed: %s", type(error).__name__)
    return JSONResponse(status_code=500, content={"detail": "Care operation failed."})


def require_risk_model() -> None:
    try:
        load_model(ACTIVE_VERSION)
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise HTTPException(503, "Risk model is unavailable or incompatible.") from error


@app.get("/health")
def health():
    """Check the active risk artifact; this is not a full dependency readiness check."""
    require_risk_model()
    return {"status": "ok", "model_version": ACTIVE_VERSION}


@app.post("/predict-risk")
def risk(payload: RiskRequest):
    require_risk_model()
    try:
        probability = predict_one(payload.model_dump())
    except ValueError as error:
        raise HTTPException(
            422,
            "Order cannot be scored; check cleaned fields and known customer_id.",
        ) from error
    except (OSError, KeyError) as error:
        raise HTTPException(503, "Risk inference artifacts are unavailable.") from error
    return {
        "risk_probability": probability,
        "threshold": RISK_THRESHOLD,
        "flag": probability >= RISK_THRESHOLD,
    }


@app.post("/triage")
def triage(payload: TriageRequest):
    try:
        category, confidence = classify_ticket(payload.text)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        raise HTTPException(
            503, "Ticket inference artifacts are unavailable or incompatible."
        ) from error
    return {"category": category, "confidence": confidence}


@app.post("/ask")
def ask(payload: AskRequest):
    with session_lock:
        session = sessions.setdefault(payload.session_id, Memory())
        try:
            return run_agent(payload.message, session)
        except (OSError, ValueError, KeyError, RuntimeError) as error:
            raise HTTPException(
                503, "Care inference artifacts are unavailable or incompatible."
            ) from error
