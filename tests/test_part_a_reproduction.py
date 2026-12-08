"""Independent provenance and end-to-end reproduction in temporary paths."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pandas as pd

from src.data import PROJECT_ROOT, clean_orders, read_orders
from src.features import build_features

GENERATOR_SHA256 = "e1be2bfe716603ad0b0b59b1ac8f4805b1194d58b574fac132069f2d48a869db"


def test_generator_and_canonical_raw_provenance():
    generator = PROJECT_ROOT / "src/generate_data.py"
    assert hashlib.sha256(generator.read_bytes()).hexdigest() == GENERATOR_SHA256
    metadata = json.loads(
        (PROJECT_ROOT / "data/processed/cleaning_metadata.json").read_text(
            encoding="utf-8"
        )
    )
    for name, checksum in metadata["source_sha256"].items():
        assert (
            hashlib.sha256((PROJECT_ROOT / "data/raw" / name).read_bytes()).hexdigest()
            == checksum
        )


def test_generator_and_pipeline_reproduction_in_isolated_directory(tmp_path):
    subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "src/generate_data.py")],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    for name in ("orders.csv", "tickets.csv"):
        expected = PROJECT_ROOT / "data/raw" / name
        actual = tmp_path / "data/raw" / name
        pd.testing.assert_frame_equal(
            pd.read_csv(actual), pd.read_csv(expected), check_exact=True
        )
        # Windows text writers use CRLF; Linux canonical regeneration is byte-identical.
        if os.name != "nt":
            assert actual.read_bytes() == expected.read_bytes()
    assert (tmp_path / "data/raw/policies.md").read_text(encoding="utf-8") == (
        PROJECT_ROOT / "data/raw/policies.md"
    ).read_text(encoding="utf-8")

    (tmp_path / "src").mkdir()
    (tmp_path / "src/generate_data.py").write_bytes(
        (PROJECT_ROOT / "src/generate_data.py").read_bytes()
    )
    subprocess.run(
        [sys.executable, "-m", "scripts.part_a", "all", "--root", str(tmp_path)],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    for name in ("orders_clean.csv", "orders_features.csv"):
        pd.testing.assert_frame_equal(
            pd.read_csv(tmp_path / "data/processed" / name),
            pd.read_csv(PROJECT_ROOT / "data/processed" / name),
            check_exact=True,
        )
    for name in ("data_audit.md", "eda_findings.md"):
        assert (tmp_path / "docs" / name).stat().st_size > 0


def test_persisted_processed_tables_match_functions():
    clean = clean_orders(read_orders("data/raw/orders.csv"))
    saved_clean = read_orders("data/processed/orders_clean.csv")
    saved_clean["order_date"] = pd.to_datetime(
        saved_clean.order_date, format="%Y-%m-%d"
    )
    pd.testing.assert_frame_equal(clean, saved_clean)
    expected_features = build_features(clean)
    saved_features = read_orders("data/processed/orders_features.csv")
    saved_features["order_date"] = pd.to_datetime(
        saved_features.order_date, format="%Y-%m-%d"
    )
    pd.testing.assert_frame_equal(
        expected_features.astype({"distance_band": "str"}),
        saved_features,
        check_dtype=False,
    )


def test_imports_do_not_create_files(tmp_path):
    environment = {
        **os.environ,
        "PYTHONPATH": str(PROJECT_ROOT),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    subprocess.run(
        [sys.executable, "-c", "import src.data; import src.features"],
        cwd=tmp_path,
        env=environment,
        check=True,
        capture_output=True,
    )
    assert list(Path(tmp_path).iterdir()) == []
