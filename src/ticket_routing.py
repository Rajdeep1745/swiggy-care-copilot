"""C6 saved-model comparison, error selection and probability-based routing."""

from functools import lru_cache
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.data import PROJECT_ROOT, require_columns
from src.embeddings import encode_texts
from src.text import (
    TICKET_CATEGORIES,
    _ticket_table_hash,
    evaluate_ticket_classifier,
    lightly_clean_text,
    load_ticket_classifier,
)
from src.ticket_mlp import evaluate_ticket_mlp, load_ticket_mlp, prepare_ticket_mlp_data

CLASSIFIERS = ("tfidf", "mlp")
ROUTING_ARTIFACTS = (
    "models/ticket_tfidf_v1.pkl",
    "models/ticket_mlp_v1.pt",
    "models/ticket_mlp_v1.json",
    "data/processed/ticket_split.csv",
    "data/processed/ticket_split_metadata.json",
)


def _root(root: str | Path) -> Path:
    path = Path(root)
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def compare_ticket_classifiers(
    tickets: pd.DataFrame, root: str | Path = PROJECT_ROOT
) -> dict[str, Any]:
    """Evaluate both trusted saved models on C4's same holdout; never fit/download."""
    mlp = load_ticket_mlp(root)
    metadata = mlp["metadata"]
    data = prepare_ticket_mlp_data(
        tickets,
        root=root,
        allow_download=False,
        revision=metadata["embedding"]["resolved_revision"],
    )
    if (
        metadata["training_ticket_ids"] != data["train_tickets"]["ticket_id"].tolist()
        or metadata["test_ticket_ids"] != data["test_tickets"]["ticket_id"].tolist()
        or metadata["source_table_sha256"] != _ticket_table_hash(tickets)
    ):
        raise ValueError("Classifier training/test source contracts differ")
    return {
        "tfidf": evaluate_ticket_classifier(
            load_ticket_classifier(root), data["test_tickets"]
        ),
        "mlp": evaluate_ticket_mlp(mlp["model"], data),
    }


def classifier_comparison(results: dict[str, Any]) -> pd.DataFrame:
    """Build one paired macro/per-class F1 table in the brief's label order."""
    if set(results) != set(CLASSIFIERS):
        raise ValueError("Comparison requires tfidf and mlp results")
    rows = []
    reference = None
    for name in CLASSIFIERS:
        report = results[name]
        predictions = report["predictions"]
        require_columns(
            predictions, ("ticket_id", "ticket_text", "category", "predicted_category")
        )
        source = predictions[["ticket_id", "ticket_text", "category"]].reset_index(
            drop=True
        )
        if not predictions["ticket_id"].is_unique or source.empty:
            raise ValueError("Comparison tickets must be nonempty and unique")
        if reference is not None and not source.equals(reference):
            raise ValueError("Classifier comparisons must use the same ordered holdout")
        reference = source
        per_class = report["per_class"]
        require_columns(per_class, ("category", "f1"))
        if not per_class["category"].is_unique or set(per_class["category"]) != set(
            TICKET_CATEGORIES
        ):
            raise ValueError("Comparison requires six distinct per-class F1 values")
        values = per_class.set_index("category")["f1"]
        row = {"classifier": name, "macro_f1": float(report["macro_f1"])}
        row.update(
            {category: float(values[category]) for category in TICKET_CATEGORIES}
        )
        scores = np.array(list(row.values())[1:], dtype=float)
        if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
            raise ValueError("Comparison F1 scores must be finite and in [0, 1]")
        rows.append(row)
    return pd.DataFrame(rows)


def select_ticket_classifier(comparison: pd.DataFrame) -> str:
    """Choose highest test macro-F1; prefer the cheaper TF-IDF pipeline on exact ties.

    Test-based selection is the explicit C6 exception, not an independent estimate
    of the selected router's future performance. No model settings are changed.
    """
    require_columns(comparison, ("classifier", "macro_f1"))
    if len(comparison) != 2 or set(comparison["classifier"]) != set(CLASSIFIERS):
        raise ValueError("Selection requires exactly the two prescribed classifiers")
    scores = {
        name: float(value)
        for name, value in comparison[["classifier", "macro_f1"]].itertuples(
            index=False, name=None
        )
    }
    if not all(np.isfinite(value) and 0 <= value <= 1 for value in scores.values()):
        raise ValueError("Macro-F1 values must be finite and in [0, 1]")
    return "mlp" if scores["mlp"] > scores["tfidf"] else "tfidf"


def select_ticket_errors(results: dict[str, Any], n: int = 5) -> pd.DataFrame:
    """Select distinct actual errors: better classifier first, then the other.

    Keep saved test-row order; never fill shortages with correct predictions.
    Causes are authored separately from this deterministic error selection.
    """
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError("n must be a positive integer")
    winner = select_ticket_classifier(classifier_comparison(results))
    order = [winner, next(name for name in CLASSIFIERS if name != winner)]
    rows, seen = [], set()
    for name in order:
        for row in results[name]["predictions"].itertuples(index=False):
            if row.category == row.predicted_category or row.ticket_id in seen:
                continue
            seen.add(row.ticket_id)
            rows.append(
                {
                    "classifier": name,
                    "ticket_id": row.ticket_id,
                    "ticket_text": row.ticket_text,
                    "true_category": row.category,
                    "predicted_category": row.predicted_category,
                }
            )
            if len(rows) == n:
                return pd.DataFrame(rows)
    raise ValueError(
        f"Only {len(rows)} distinct wrong tickets are available; requested {n}. Do not invent errors."
    )


def _artifact_hashes(root: Path) -> dict[str, str]:
    result = {}
    for name in ROUTING_ARTIFACTS:
        content = (root / name).read_bytes()
        if name.endswith((".csv", ".json")):
            content = content.replace(b"\r\n", b"\n")
        result[name] = hashlib.sha256(content).hexdigest()
    return result


def save_ticket_routing(
    comparison: pd.DataFrame, root: str | Path = PROJECT_ROOT
) -> Path:
    """Persist the measured choice/class order and bound artifact hashes; refuse overwrite."""
    directory = _root(root)
    path = directory / "models/ticket_routing.json"
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}")
    choice = select_ticket_classifier(comparison)
    split = json.loads(
        (directory / "data/processed/ticket_split_metadata.json").read_text(
            encoding="utf-8"
        )
    )
    payload = {
        "schema_version": 1,
        "classifier": choice,
        "label_order": list(TICKET_CATEGORIES),
        "selection_basis": "highest held-out macro-F1; exact tie prefers tfidf",
        "test_scores": {
            row.classifier: float(row.macro_f1)
            for row in comparison.itertuples(index=False)
        },
        "source_table_sha256": split["source_table_sha256"],
        "artifact_sha256": _artifact_hashes(directory),
        "confidence": "selected class probability, not calibrated certainty",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as output:
        output.write(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    clear_ticket_routing_cache()
    return path


def load_ticket_routing(root: str | Path = PROJECT_ROOT) -> dict[str, Any]:
    """Validate saved choice and dependency fingerprints without fitting/downloads."""
    directory = _root(root)
    path = directory / "models/ticket_routing.json"
    if not path.is_file():
        raise FileNotFoundError(
            "Saved ticket routing choice is missing; run the C6 export cell"
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    split = json.loads(
        (directory / "data/processed/ticket_split_metadata.json").read_text(
            encoding="utf-8"
        )
    )
    score_table = pd.DataFrame(
        [
            {"classifier": name, "macro_f1": value}
            for name, value in payload["test_scores"].items()
        ]
    )
    if (
        payload["schema_version"] != 1
        or payload["label_order"] != list(TICKET_CATEGORIES)
        or payload["source_table_sha256"] != split["source_table_sha256"]
        or payload["classifier"] != select_ticket_classifier(score_table)
        or payload["artifact_sha256"] != _artifact_hashes(directory)
    ):
        raise ValueError("Saved ticket routing choice or artifacts disagree")
    return payload


@lru_cache(maxsize=4)
def _predictor(name: str, root: str) -> Any:
    return load_ticket_classifier(root) if name == "tfidf" else load_ticket_mlp(root)


@lru_cache(maxsize=4)
def _routing_choice(root: str) -> dict[str, Any]:
    return load_ticket_routing(root)


def clear_ticket_routing_cache() -> None:
    """Refresh loaded choices/models after intentional artifact changes; preserve files."""
    _predictor.cache_clear()
    _routing_choice.cache_clear()


def predict_ticket_with_classifier(
    text: str, classifier: str, root: str | Path = PROJECT_ROOT
) -> tuple[str, float]:
    """Preview a saved classifier using learned probabilities, without fitting.

    Production classify_ticket reads the persisted choice before calling this
    shared scoring path. The preview permits review before explicit export.
    """
    if not isinstance(text, str):
        raise TypeError("Ticket text must be a string")
    cleaned = lightly_clean_text(text)
    if not cleaned:
        raise ValueError("Ticket text must contain words after cleaning")
    if classifier not in CLASSIFIERS:
        raise ValueError("Classifier must be tfidf or mlp")
    model = _predictor(classifier, str(_root(root)))
    if classifier == "tfidf":
        probabilities = np.asarray(model.predict_proba([text]), dtype=float)
        labels = list(model.classes_)
    else:
        metadata = model["metadata"]
        values = encode_texts(
            [cleaned],
            revision=metadata["embedding"]["resolved_revision"],
            allow_download=False,
        )
        model["model"].eval()
        with torch.no_grad():
            logits = model["model"](
                torch.as_tensor(values, dtype=torch.float32, device="cpu")
            )
            probabilities = torch.softmax(logits, dim=1).cpu().numpy()
        labels = metadata["label_order"]
    if (
        probabilities.shape != (1, 6)
        or len(labels) != 6
        or set(labels) != set(TICKET_CATEGORIES)
        or not np.isfinite(probabilities).all()
        or (probabilities < 0).any()
        or (probabilities > 1).any()
        or not np.isclose(probabilities.sum(), 1, rtol=0, atol=1e-6)
    ):
        raise ValueError("Classifier returned invalid class probabilities")
    index = int(probabilities[0].argmax())
    return str(labels[index]), float(probabilities[0, index])


def route_ticket(text: str, root: str | Path = PROJECT_ROOT) -> tuple[str, float]:
    """Route using only the persisted, validated model choice and actual confidence."""
    if not isinstance(text, str):
        raise TypeError("Ticket text must be a string")
    if not lightly_clean_text(text):
        raise ValueError("Ticket text must contain words after cleaning")
    choice = _routing_choice(str(_root(root)))
    return predict_ticket_with_classifier(text, choice["classifier"], root)
