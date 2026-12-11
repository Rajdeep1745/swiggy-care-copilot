"""C5 architecture, inference and stand-in training checks; no training/downloads."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from src import embeddings, ticket_mlp as mlp
from src.data import read_tickets
from src.text import TICKET_CATEGORIES, _ticket_table_hash, load_ticket_split


@pytest.fixture(autouse=True)
def forbid_training_and_downloads(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError(
            "Real training and encoder downloads are reserved for manual execution"
        )

    embeddings.clear_embedding_cache()
    monkeypatch.setattr(embeddings, "_create_embedding_encoder", forbidden)
    monkeypatch.setattr(torch.Tensor, "backward", forbidden)
    monkeypatch.setattr(torch.optim.Adam, "step", forbidden)
    yield
    embeddings.clear_embedding_cache()


class EncoderStandIn:
    def get_sentence_embedding_dimension(self):
        return 384

    def _first_module(self):
        return SimpleNamespace(
            auto_model=SimpleNamespace(
                config=SimpleNamespace(_commit_hash="fixture-revision")
            )
        )

    def encode(self, texts, **kwargs):
        self.texts = texts.copy()
        self.options = kwargs
        return np.tile(np.arange(384, dtype=np.float32), (len(texts), 1)) + np.arange(
            len(texts), dtype=np.float32
        ).reshape(-1, 1)


def install_encoder(monkeypatch):
    calls = []
    encoder = EncoderStandIn()

    def create(revision, allow_download):
        calls.append((revision, allow_download))
        return encoder

    monkeypatch.setattr(embeddings, "_create_embedding_encoder", create)
    return encoder, calls


def test_loader_is_cached_offline_by_default_and_aliases_resolved_revision(monkeypatch):
    encoder, calls = install_encoder(monkeypatch)
    assert embeddings.get_embedding_model() is encoder
    assert calls == [(None, False)]
    assert embeddings.get_embedding_model(allow_download=True) is encoder
    assert embeddings.get_embedding_model(revision="fixture-revision") is encoder
    assert len(calls) == 1
    assert embeddings.embedding_model_info()["resolved_revision"] == "fixture-revision"


def test_explicit_download_flag_is_forwarded_only_on_first_load(monkeypatch):
    encoder, calls = install_encoder(monkeypatch)
    assert embeddings.get_embedding_model(allow_download=True) is encoder
    assert embeddings.get_embedding_model() is encoder
    assert calls == [(None, True)]


def test_encoding_has_exact_shape_cpu_options_and_no_implicit_cleaning(monkeypatch):
    encoder, _ = install_encoder(monkeypatch)
    values = embeddings.encode_texts(
        ["not delivered", "Policy: 30 minutes"], batch_size=2
    )
    assert values.shape == (2, 384) and values.dtype == np.float32
    assert encoder.texts == ["not delivered", "Policy: 30 minutes"]
    assert encoder.options["device"] == "cpu"
    assert not encoder.options["normalize_embeddings"]
    assert embeddings.encode_texts([]).shape == (0, 384)


@pytest.mark.parametrize("texts", ["message", None, [""], [None]])
def test_invalid_embedding_text_rejected(texts):
    with pytest.raises((TypeError, ValueError)):
        embeddings.encode_texts(texts)


@pytest.mark.parametrize("problem", ["dimension", "columns", "nonfinite"])
def test_encoder_dimension_and_output_validation(monkeypatch, problem):
    encoder, _ = install_encoder(monkeypatch)
    if problem == "dimension":
        encoder.get_sentence_embedding_dimension = lambda: 3
    elif problem == "columns":
        encoder.encode = lambda texts, **kwargs: np.zeros((len(texts), 3))
    else:
        encoder.encode = lambda texts, **kwargs: np.full((len(texts), 384), np.nan)
    with pytest.raises((ValueError, AssertionError)):
        embeddings.encode_texts(["message"])


def test_prepare_uses_light_cleaning_and_exact_saved_c4_membership(monkeypatch):
    encoder, _ = install_encoder(monkeypatch)
    tickets = read_tickets("data/raw/tickets.csv")
    data = mlp.prepare_ticket_mlp_data(tickets)
    train, test = load_ticket_split(tickets)
    assert data["embedding_shape"] == [900, 384]
    assert data["train_tickets"].ticket_id.tolist() == train.ticket_id.tolist()
    assert data["test_tickets"].ticket_id.tolist() == test.ticket_id.tolist()
    assert data["train_embeddings"].shape == (720, 384)
    assert data["test_embeddings"].shape == (180, 384)
    source_positions = tickets.reset_index().set_index("ticket_id")["index"]
    np.testing.assert_array_equal(
        data["train_embeddings"][:, 0], source_positions.loc[train.ticket_id].to_numpy()
    )
    np.testing.assert_array_equal(
        data["test_embeddings"][:, 0], source_positions.loc[test.ticket_id].to_numpy()
    )
    assert data["train_labels"].dtype == np.int64
    assert (
        encoder.texts[0]
        == "i was promised a refund but nothing has come back to my account very disappointed"
    )
    assert "promised" in encoder.texts[0] and "promis" not in encoder.texts[0].split()
    assert data["embedding_info"]["model_name"] == embeddings.EMBEDDING_MODEL


@pytest.fixture
def data():
    result = {
        "embedding_shape": [12, 384],
        "embedding_info": {
            "model_name": embeddings.EMBEDDING_MODEL,
            "requested_revision": "fixture",
            "resolved_revision": "fixture",
            "device": "cpu",
        },
    }
    frames = []
    for name in ("train", "test"):
        frame = pd.DataFrame(
            {
                "ticket_id": [f"{name}-{i}" for i in range(6)],
                "ticket_text": [f"fixture {label}" for label in TICKET_CATEGORIES],
                "category": list(TICKET_CATEGORIES),
            }
        )
        frames.append(frame)
        result[f"{name}_tickets"] = frame
        result[f"{name}_embeddings"] = np.zeros((6, 384), dtype=np.float32)
        result[f"{name}_labels"] = np.arange(6, dtype=np.int64)
    result["source_table_sha256"] = _ticket_table_hash(
        pd.concat(frames, ignore_index=True)
    )
    return result


def test_architecture_and_training_components_use_required_types(data):
    config = {
        "hidden_dim": 128,
        "dropout": 0.2,
        "batch_size": 4,
        "learning_rate": 0.001,
        "seed": 42,
    }
    model, loader, criterion, optimizer = mlp._training_components(
        data["train_embeddings"], data["train_labels"], config
    )
    assert [type(layer) for layer in model.network] == [
        nn.Linear,
        nn.ReLU,
        nn.Dropout,
        nn.Linear,
    ]
    assert model.network[0].in_features == 384 and model.network[0].out_features == 128
    assert model.network[-1].out_features == 6 and model.network[2].p == 0.2
    assert isinstance(criterion, nn.CrossEntropyLoss)
    assert (
        isinstance(optimizer, torch.optim.Adam)
        and optimizer.param_groups[0]["lr"] == 0.001
    )
    x, y = next(iter(loader))
    assert x.dtype == torch.float32 and y.dtype == torch.long
    assert x.device.type == y.device.type == "cpu"


def test_training_loop_order_and_loss_log_use_stand_ins_only(monkeypatch, data):
    events = []
    raw_logits = object()

    class ModelStandIn:
        def train(self):
            self.training = True

        def __call__(self, x):
            events.append("forward")
            return raw_logits

    class LossStandIn:
        def backward(self):
            events.append("backward")

        def detach(self):
            return self

        def item(self):
            return 2.0

    class OptimizerStandIn:
        def zero_grad(self):
            events.append("zero_grad")

        def step(self):
            events.append("step")

    def criterion(logits, labels):
        assert logits is raw_logits
        events.append("loss")
        return LossStandIn()

    model = ModelStandIn()
    loader = [(data["train_embeddings"], data["train_labels"])]
    monkeypatch.setattr(
        mlp,
        "_training_components",
        lambda x, y, config: (model, loader, criterion, OptimizerStandIn()),
    )
    previous_threads = torch.get_num_threads()
    result = mlp.train_ticket_mlp(data)
    assert events == ["zero_grad", "forward", "loss", "backward", "step"] * 100
    assert result["losses"]["epoch"].tolist() == list(range(10, 101, 10))
    assert result["losses"]["training_loss"].tolist() == [2.0] * 10
    assert torch.get_num_threads() == previous_threads
    assert model.training_ticket_ids_ == tuple(data["train_tickets"].ticket_id)


@pytest.mark.parametrize(
    "options",
    [
        {"epochs": 99},
        {"epochs": True},
        {"batch_size": 0},
        {"learning_rate": 0},
        {"learning_rate": float("nan")},
        {"seed": 7},
        {"dropout": 0},
    ],
)
def test_invalid_training_settings_rejected_without_fitting(data, options):
    with pytest.raises(ValueError):
        mlp.train_ticket_mlp(data, **options)


@pytest.mark.parametrize(
    "problem", ["shape", "nonfinite", "float_labels", "wrong_labels"]
)
def test_invalid_training_arrays_rejected(data, problem):
    if problem == "shape":
        data["train_embeddings"] = np.zeros((6, 3))
    elif problem == "nonfinite":
        data["train_embeddings"][0, 0] = np.nan
    elif problem == "float_labels":
        data["train_labels"] = data["train_labels"].astype(float)
    else:
        data["train_labels"][0] = 5
    with pytest.raises(ValueError):
        mlp.train_ticket_mlp(data)


def test_evaluation_uses_eval_no_grad_and_preserves_parameters(data):
    model = mlp.TicketMLP()
    before = {
        name: value.detach().clone() for name, value in model.state_dict().items()
    }
    observations = []
    handle = model.register_forward_pre_hook(
        lambda module, args: observations.append(
            (module.training, torch.is_grad_enabled())
        )
    )
    result = mlp.evaluate_ticket_mlp(model, data)
    handle.remove()
    assert observations == [(False, False)]
    assert result["probabilities"].shape == (6, 6)
    np.testing.assert_allclose(result["probabilities"].sum(axis=1), 1, atol=1e-6)
    assert result["confusion"].sum(axis=1).tolist() == [1] * 6
    assert (
        result["predictions"].ticket_id.tolist()
        == data["test_tickets"].ticket_id.tolist()
    )
    assert all(
        torch.equal(before[name], value) for name, value in model.state_dict().items()
    )


def test_test_evaluation_rejects_training_id_overlap(data):
    model = mlp.TicketMLP()
    model.training_ticket_ids_ = tuple(data["test_tickets"].ticket_id)
    with pytest.raises(ValueError, match="overlap"):
        mlp.evaluate_ticket_mlp(model, data)


def fixture_run(data):
    # Randomly initialized weights and synthetic logs are stand-ins, never graded evidence.
    model = mlp.TicketMLP(hidden_dim=8)
    model.training_ticket_ids_ = tuple(data["train_tickets"].ticket_id)
    model.training_table_sha256_ = _ticket_table_hash(data["train_tickets"])
    return {
        "model": model,
        "config": {
            "hidden_dim": 8,
            "dropout": 0.2,
            "epochs": 100,
            "batch_size": 32,
            "learning_rate": 0.001,
            "seed": 42,
            "optimizer": "Adam",
            "loss": "CrossEntropyLoss",
            "cpu_threads": 1,
        },
        "losses": pd.DataFrame(
            {"epoch": list(range(10, 101, 10)), "training_loss": [2.0] * 10}
        ),
    }


def test_weight_metadata_roundtrip_no_overwrites_or_training(data, tmp_path):
    run = fixture_run(data)
    expected = mlp.evaluate_ticket_mlp(run["model"], data)["probabilities"]
    paths = mlp.save_ticket_mlp(run, data, tmp_path)
    loaded = mlp.load_ticket_mlp(tmp_path)
    actual = mlp.evaluate_ticket_mlp(loaded["model"], data)["probabilities"]
    np.testing.assert_allclose(actual, expected, atol=0, rtol=0)
    assert not loaded["model"].training
    assert loaded["metadata"]["label_order"] == list(TICKET_CATEGORIES)
    assert loaded["metadata"]["training_config"]["epochs"] == 100
    original = {name: path.read_bytes() for name, path in paths.items()}
    with pytest.raises(FileExistsError):
        mlp.save_ticket_mlp(run, data, tmp_path)
    assert all(path.read_bytes() == original[name] for name, path in paths.items())


@pytest.mark.parametrize("problem", ["ids", "losses", "architecture"])
def test_invalid_training_record_cannot_be_exported(data, tmp_path, problem):
    run = fixture_run(data)
    if problem == "ids":
        run["model"].training_ticket_ids_ = ("wrong",)
    elif problem == "losses":
        run["losses"] = run["losses"].iloc[:3]
    else:
        run["config"]["hidden_dim"] = 3
    with pytest.raises(ValueError):
        mlp.save_ticket_mlp(run, data, tmp_path)
    assert not list(tmp_path.rglob("*"))


def test_loaded_weights_reject_incompatible_label_order(data, tmp_path):
    paths = mlp.save_ticket_mlp(fixture_run(data), data, tmp_path)
    metadata = json.loads(paths["metadata"].read_text(encoding="utf-8"))
    metadata["label_order"].reverse()
    paths["metadata"].write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="disagree"):
        mlp.load_ticket_mlp(tmp_path)
