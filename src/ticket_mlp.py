"""C5 CPU neural classifier; training is explicit and separate from inference."""

import io
import json
import math
from pathlib import Path
import random
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.data import PROJECT_ROOT
from src.embeddings import (
    EMBEDDING_DIMENSION,
    EMBEDDING_MODEL,
    embedding_model_info,
    encode_texts,
)
from src.text import (
    TICKET_CATEGORIES,
    _ticket_table_hash,
    _validate_ticket_rows,
    lightly_clean_text,
    load_ticket_split,
    ticket_classification_metrics,
)


class TicketMLP(nn.Module):
    """Return raw six-class logits from 384 → 128 → 6 layers with ReLU/dropout."""

    def __init__(self, hidden_dim: int = 128, dropout: float = 0.2):
        super().__init__()
        if (
            isinstance(hidden_dim, bool)
            or not isinstance(hidden_dim, int)
            or hidden_dim < 1
        ):
            raise ValueError("hidden_dim must be a positive integer")
        if not 0 < dropout < 1:
            raise ValueError("dropout must lie in (0, 1) for regularization")
        self.network = nn.Sequential(
            nn.Linear(EMBEDDING_DIMENSION, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, len(TICKET_CATEGORIES)),
        )

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        return self.network(embeddings)


def prepare_ticket_mlp_data(
    tickets: pd.DataFrame,
    *,
    root: str | Path = PROJECT_ROOT,
    allow_download: bool = False,
    revision: str | None = None,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Encode lightly cleaned tickets once and reuse exact saved C4 row membership."""
    train, test = load_ticket_split(tickets, root)
    matrix = encode_texts(
        tickets["ticket_text"].map(lightly_clean_text).tolist(),
        revision=revision,
        allow_download=allow_download,
        batch_size=batch_size,
    )
    assert matrix.shape == (
        len(tickets),
        384,
    ), "Ticket embedding matrix must be N × 384"
    positions = {ticket_id: i for i, ticket_id in enumerate(tickets["ticket_id"])}
    label_index = {label: i for i, label in enumerate(TICKET_CATEGORIES)}
    result = {
        "embedding_shape": list(matrix.shape),
        "embedding_info": embedding_model_info(revision=revision),
        "source_table_sha256": _ticket_table_hash(tickets),
    }
    for name, frame in (("train", train), ("test", test)):
        result[f"{name}_tickets"] = frame
        result[f"{name}_embeddings"] = matrix[
            [positions[value] for value in frame["ticket_id"]]
        ]
        result[f"{name}_labels"] = np.array(
            [label_index[value] for value in frame["category"]], dtype=np.int64
        )
    return result


def _partition_arrays(
    data: dict[str, Any], partition: str
) -> tuple[np.ndarray, np.ndarray]:
    if partition not in {"train", "test"}:
        raise ValueError("partition must be train or test")
    tickets = data[f"{partition}_tickets"]
    _validate_ticket_rows(tickets)
    embeddings = np.asarray(data[f"{partition}_embeddings"], dtype=np.float32)
    labels = np.asarray(data[f"{partition}_labels"])
    if (
        embeddings.shape != (len(tickets), EMBEDDING_DIMENSION)
        or not np.isfinite(embeddings).all()
    ):
        raise ValueError("MLP inputs must be finite N × 384 embeddings")
    if labels.shape != (len(tickets),) or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("MLP labels must be a one-dimensional integer array")
    indices = {value: i for i, value in enumerate(TICKET_CATEGORIES)}
    expected = np.array(
        [indices[value] for value in tickets["category"]], dtype=np.int64
    )
    if not np.array_equal(labels, expected):
        raise ValueError("MLP integer labels disagree with ticket categories")
    return embeddings, labels.astype(np.int64, copy=False)


def _training_components(x: np.ndarray, y: np.ndarray, config: dict[str, Any]):
    model = TicketMLP(config["hidden_dim"], config["dropout"]).to("cpu")
    dataset = TensorDataset(
        torch.as_tensor(x, dtype=torch.float32, device="cpu"),
        torch.as_tensor(y, dtype=torch.long, device="cpu"),
    )
    loader = DataLoader(
        dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(config["seed"]),
    )
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    return model, loader, criterion, optimizer


def train_ticket_mlp(
    data: dict[str, Any],
    *,
    epochs: int = 100,
    batch_size: int = 32,
    learning_rate: float = 0.001,
    hidden_dim: int = 128,
    dropout: float = 0.2,
    seed: int = 42,
    verbose: bool = False,
) -> dict[str, Any]:
    """MANUAL TRAINING: run >=100 CPU epochs with the prescribed five-step loop.

    Use only training arrays. Record sample-weighted epoch mean loss every ten
    epochs, with dropout active; no holdout feedback or artifact writes occur.
    """
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 100:
        raise ValueError("C5 requires at least 100 integer epochs")
    if (
        isinstance(batch_size, bool)
        or not isinstance(batch_size, int)
        or batch_size < 1
    ):
        raise ValueError("batch_size must be a positive integer")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be positive and finite")
    if seed != 42:
        raise ValueError("C5 training requires seed 42")
    if not 0 < dropout < 1:
        raise ValueError("dropout must lie in (0, 1) for regularization")
    x, y = _partition_arrays(data, "train")
    if set(y) != set(range(len(TICKET_CATEGORIES))):
        raise ValueError("Training labels must include all six categories")
    config = {
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "hidden_dim": hidden_dim,
        "dropout": dropout,
        "seed": seed,
        "optimizer": "Adam",
        "loss": "CrossEntropyLoss",
        "cpu_threads": 1,
    }
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    history = []
    try:
        model, loader, criterion, optimizer = _training_components(x, y, config)
        for epoch in range(1, epochs + 1):
            model.train()
            total_loss = 0.0
            for batch_x, batch_y in loader:
                optimizer.zero_grad()
                logits = model(batch_x)
                loss = criterion(logits, batch_y)
                loss.backward()
                optimizer.step()
                total_loss += float(loss.detach().item()) * len(batch_x)
            if epoch % 10 == 0:
                value = total_loss / len(x)
                if not math.isfinite(value):
                    raise ValueError("Training loss became nonfinite")
                history.append({"epoch": epoch, "training_loss": value})
                if verbose:
                    print(f"Epoch {epoch}: training loss {value:.8f}")
    finally:
        torch.set_num_threads(previous_threads)
    model.training_ticket_ids_ = tuple(data["train_tickets"]["ticket_id"])
    model.training_table_sha256_ = _ticket_table_hash(data["train_tickets"])
    return {"model": model, "losses": pd.DataFrame(history), "config": config}


def evaluate_ticket_mlp(
    model: TicketMLP, data: dict[str, Any], *, partition: str = "test"
) -> dict[str, Any]:
    """Evaluate with dropout off and no gradients; never update parameters."""
    x, y = _partition_arrays(data, partition)
    if partition == "test" and set(
        getattr(model, "training_ticket_ids_", ())
    ).intersection(data["test_tickets"]["ticket_id"]):
        raise ValueError("MLP evaluation tickets overlap training IDs")
    model.eval()
    with torch.no_grad():
        logits = model(torch.as_tensor(x, dtype=torch.float32, device="cpu"))
        if (
            logits.shape != (len(x), len(TICKET_CATEGORIES))
            or not torch.isfinite(logits).all()
        ):
            raise ValueError("MLP must return finite N × 6 raw logits")
        loss = float(
            nn.CrossEntropyLoss()(logits, torch.as_tensor(y, dtype=torch.long)).item()
        )
        probabilities = torch.softmax(logits, dim=1).cpu().numpy()
    labels = np.array(TICKET_CATEGORIES)
    predicted = labels[probabilities.argmax(axis=1)]
    actual = labels[y]
    result = ticket_classification_metrics(actual, predicted)
    rows = data[f"{partition}_tickets"][["ticket_id", "ticket_text", "category"]].copy()
    rows["predicted_category"] = predicted
    return {**result, "loss": loss, "probabilities": probabilities, "predictions": rows}


def _mlp_paths(root: str | Path) -> dict[str, Path]:
    directory = Path(root)
    if not directory.is_absolute():
        directory = PROJECT_ROOT / directory
    return {
        "weights": directory / "models/ticket_mlp_v1.pt",
        "metadata": directory / "models/ticket_mlp_v1.json",
    }


def save_ticket_mlp(
    run: dict[str, Any], data: dict[str, Any], root: str | Path = PROJECT_ROOT
) -> dict[str, Path]:
    """Save state_dict weights plus reproducible metadata; refuse existing files."""
    _partition_arrays(data, "train")
    _partition_arrays(data, "test")
    model, config, history = run["model"], run["config"], run["losses"]
    if not isinstance(model, TicketMLP):
        raise ValueError("Expected a TicketMLP model")
    if (
        model.network[0].out_features != config["hidden_dim"]
        or model.network[2].p != config["dropout"]
    ):
        raise ValueError("MLP architecture differs from training configuration")
    if tuple(getattr(model, "training_ticket_ids_", ())) != tuple(
        data["train_tickets"]["ticket_id"]
    ) or getattr(model, "training_table_sha256_", None) != _ticket_table_hash(
        data["train_tickets"]
    ):
        raise ValueError("MLP training rows differ from the recorded split")
    expected_epochs = list(range(10, config["epochs"] + 1, 10))
    if (
        config["epochs"] < 100
        or history["epoch"].tolist() != expected_epochs
        or not np.isfinite(history["training_loss"]).all()
    ):
        raise ValueError(
            "C5 requires finite loss records every ten epochs for >=100 epochs"
        )
    paths = _mlp_paths(root)
    for path in paths.values():
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite {path}")
    metadata = {
        "architecture": {
            "input_dim": 384,
            "hidden_dim": config["hidden_dim"],
            "output_dim": 6,
            "dropout": config["dropout"],
        },
        "label_order": list(TICKET_CATEGORIES),
        "embedding": data["embedding_info"],
        "embedding_shape": data["embedding_shape"],
        "preprocessing": "src.text.lightly_clean_text; unstemmed; stop words retained",
        "source_table_sha256": data["source_table_sha256"],
        "training_ticket_ids": list(model.training_ticket_ids_),
        "test_ticket_ids": data["test_tickets"]["ticket_id"].tolist(),
        "training_table_sha256": model.training_table_sha256_,
        "training_config": config,
        "versions": {
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "training_losses": history.to_dict("records"),
    }
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    text = json.dumps(metadata, indent=2, allow_nan=False) + "\n"
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    with paths["weights"].open("xb") as output:
        output.write(buffer.getvalue())
    with paths["metadata"].open("x", encoding="utf-8") as output:
        output.write(text)
    return paths


def load_ticket_mlp(root: str | Path = PROJECT_ROOT) -> dict[str, Any]:
    """Load trusted state_dict weights on CPU and return an evaluation-mode model."""
    paths = _mlp_paths(root)
    metadata = json.loads(paths["metadata"].read_text(encoding="utf-8"))
    architecture = metadata["architecture"]
    if (
        architecture["input_dim"] != 384
        or architecture["output_dim"] != 6
        or metadata["label_order"] != list(TICKET_CATEGORIES)
        or metadata["embedding"]["model_name"] != EMBEDDING_MODEL
    ):
        raise ValueError("Saved MLP architecture, labels or embedding model disagree")
    model = TicketMLP(architecture["hidden_dim"], architecture["dropout"]).to("cpu")
    model.load_state_dict(
        torch.load(paths["weights"], map_location="cpu", weights_only=True), strict=True
    )
    model.training_ticket_ids_ = tuple(metadata["training_ticket_ids"])
    model.training_table_sha256_ = metadata["training_table_sha256"]
    model.eval()
    return {"model": model, "metadata": metadata}
