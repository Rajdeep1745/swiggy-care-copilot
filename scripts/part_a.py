"""Reproduce Part A reports and derived files without writing to data/raw."""

import argparse
import hashlib
import json
from numbers import Integral, Real
from pathlib import Path
import platform
import re
from typing import Any

import numpy as np
import pandas as pd

from src.data import (
    PROJECT_ROOT,
    audit_orders,
    clean_orders,
    cleaning_statistics,
    read_orders,
    read_tickets,
)
from src.features import build_features

EDA_COLUMNS = (
    "order_value_inr",
    "delivery_distance_km",
    "actual_delivery_min",
    "restaurant_rating",
)
SCENARIO_ORDERS = (
    "ORD000266",
    "ORD000047",
    "ORD000009",
    "ORD000001",
    "ORD000002",
)


def _format_cell(value: Any) -> str:
    if isinstance(value, Integral):
        return str(value)
    if isinstance(value, Real):
        return f"{value:.6f}" if np.isfinite(value) else "NA"
    return str(value).replace("|", r"\|").replace("\n", " ")


def markdown_table(frame: pd.DataFrame, index_name: str | None = None) -> str:
    """Render measured tables without adding the optional tabulate dependency."""
    if index_name is not None:
        frame = frame.rename_axis(index_name).reset_index()
    header = "| " + " | ".join(map(str, frame.columns)) + " |"
    separator = "| " + " | ".join("---" for _ in frame.columns) + " |"
    rows = [
        "| " + " | ".join(_format_cell(value) for value in row) + " |"
        for row in frame.itertuples(index=False, name=None)
    ]
    return "\n".join([header, separator, *rows])


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _raw_checksums(root: Path) -> dict[str, str]:
    return {
        name: _sha256(root / "data" / "raw" / name)
        for name in ("orders.csv", "tickets.csv", "policies.md")
    }


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def write_audit(root: Path, raw: pd.DataFrame) -> None:
    """Generate actual raw statistics, provenance and cleaning explanations."""
    audit = audit_orders(raw)
    unique = raw.drop_duplicates(keep="first")
    cleaned = clean_orders(raw)
    statistics = cleaning_statistics(raw)
    medians = statistics["imputation_medians"]
    fences = statistics["order_value_iqr"]
    tickets = read_tickets(root / "data/raw/tickets.csv")
    schema = pd.DataFrame(
        {
            "dtype": audit["dtypes"],
            "missing_raw": audit["missing_counts"],
            "missing_deduplicated": unique.isna().sum().to_dict(),
        }
    ).reindex(raw.columns)
    counts = tickets["category"].value_counts().sort_index().to_frame("tickets")
    scenarios = (
        unique.set_index("order_id")
        .loc[list(SCENARIO_ORDERS), ["promised_eta_min", "actual_delivery_min"]]
        .copy()
    )
    scenarios["delay_min"] = (
        scenarios["actual_delivery_min"] - scenarios["promised_eta_min"]
    )
    checksum_table = pd.DataFrame(
        list(_raw_checksums(root).items()), columns=["raw_file", "sha256"]
    )
    flag_count = int(cleaned["is_high_value_order"].sum())
    extremes = int(unique["order_value_inr"].ge(4500).sum())
    policy_ids = re.findall(
        r"^## (P\d{2})\b",
        (root / "data/raw/policies.md").read_text(encoding="utf-8"),
        re.MULTILINE,
    )
    references = [
        ("raw shape", "(4080, 21)", str(raw.shape)),
        ("exact duplicates", 80, audit["duplicate_count"]),
        ("unique orders", 4000, len(unique)),
        ("distinct customers", 1048, unique.customer_id.nunique()),
        ("rating missing, raw", 169, raw.restaurant_rating.isna().sum()),
        ("rating missing, unique", 165, unique.restaurant_rating.isna().sum()),
        ("age missing, raw", 195, raw.customer_age.isna().sum()),
        ("age missing, unique", 189, unique.customer_age.isna().sum()),
        ("refund positives, unique", 427, unique.refund_requested.sum()),
        ("injected-range extremes", 8, extremes),
        ("ticket shape", "(900, 4)", str(tickets.shape)),
        ("ticket category counts", [150] * 6, sorted(counts.tickets.tolist())),
        ("policy IDs", [f"P{i:02d}" for i in range(1, 13)], policy_ids),
    ]
    reference_table = pd.DataFrame(
        [
            (
                name,
                str(expected),
                str(observed),
                "PASS" if expected == observed else "DIFF",
            )
            for name, expected, observed in references
        ],
        columns=["check", "reference", "observed", "status"],
    )
    document = f"""# Part A — Data audit

Generated with `python -m scripts.part_a audit`. The raw table is the basis of
the audit and EDA; cleaning statistics use exact-deduplicated rows. Continuous
report values are rounded to six decimals; calculations retain full precision.

## Provenance and versions

The supplied Appendix A generator is preserved without reformatting, with seed
2604. All data and policies are synthetic and are not actual Swiggy records.
Canonical runtime: Python {platform.python_version()}, NumPy {np.__version__},
pandas {pd.__version__}. The brief references NumPy 2.5.5; the verified Python
3.11 environment uses 2.4.6. Reference comparisons are measured below; raw files
are never altered to match them.

Generator SHA-256: `{_sha256(root / 'src/generate_data.py')}`.

{markdown_table(checksum_table)}

Raw reproduction must use a separate temporary directory. Never regenerate over
the canonical raw files. Processed CSVs and reports are reproducible outputs.

## Raw audit contract and counts

`audit_orders(df)` returns a dictionary with `shape` (rows, columns), `dtypes`
(column-to-string mapping), `missing_counts` (column-to-integer mapping),
`duplicate_count` (integer), and `numeric_describe` (pandas DataFrame). It does
not mutate the input. Relative loader paths resolve from the repository root;
loading preserves raw date strings for an honest dtype audit.

- Raw orders: **{audit['shape'][0]} rows × {audit['shape'][1]} columns**.
- Exact duplicate rows after the first occurrence: **{audit['duplicate_count']}**.
- Unique orders: **{len(unique)}**; distinct customers: **{unique['customer_id'].nunique()}**.
- Deduplicated refund positives: **{int(unique['refund_requested'].sum())}**
  ({100 * unique['refund_requested'].mean():.6f}%).
- Injected-range order values (at least INR 4500): **{extremes}**.
- Tickets: **{len(tickets)} rows × {len(tickets.columns)} columns**.
- Handbook policy headings: **{len(policy_ids)}**, {', '.join(policy_ids)}.

### Reference comparisons

{markdown_table(reference_table)}

### All column dtypes and missing counts

{markdown_table(schema, 'column')}

### Numeric describe on all raw rows

`count` excludes missing cells in that column. Other numeric summaries use those
observed values; duplicate rows remain here to match the raw audit requirement.

{markdown_table(audit['numeric_describe'], 'statistic')}

### Ticket category counts

{markdown_table(counts, 'category')}

### Named scenario orders checked before processing

These are measured lookups, not edited rows or hard-coded tool outputs.

{markdown_table(scenarios, 'order_id')}

## Cleaning decisions and actual outcome

Exact duplicate rows are removed keeping the first occurrence. Conflicting
rows sharing an order ID cause a validation error instead of silent deletion.
Dates are parsed explicitly with `%d-%m-%Y`; processed CSVs use `%Y-%m-%d`.

Missing restaurant ratings use the deduplicated median **{medians['restaurant_rating']:.6f}**;
the median is resistant to extremes and retains a typical bounded rating.
Missing customer ages use median **{medians['customer_age']:.6f}**; this avoids
inventing an extreme age and is a simple robust choice for synthetic missingness.
Imputation creates typical values and does not recover the unknown true values.

For deduplicated order values, Q1 = **{fences['q1']:.6f} INR**, Q3 =
**{fences['q3']:.6f} INR**, IQR = **{fences['iqr']:.6f} INR**, lower fence =
**{fences['lower_fence']:.6f} INR**, and upper fence = **{fences['upper_fence']:.6f} INR**.
Values strictly outside either fence get boolean `is_high_value_order`.
The actual flag count is **{flag_count} / {len(cleaned)}**
({100 * flag_count / len(cleaned):.6f}%), including all **{extremes}** injected-range
extremes. An IQR flag identifies a tail observation, not a corrupt row. Deleting
these orders would discard valid high-value synthetic cases and change the
required 4000-order population; every outlier is retained.

`clean_orders` returns **{len(cleaned)} rows**, **{int(cleaned.isna().sum().sum())} missing cells**,
and **{cleaned['order_id'].nunique()} unique order IDs**. Source frames are copied.
`cleaning_metadata.json` records fixed medians/fences, versions and source hashes;
future inference must reuse the fitted statistics rather than refit on requests.

## Feature contract and evaluation limitations

`build_features` returns a new, unscaled table, preserving IDs, original categories,
and the target when supplied. It also works without `refund_requested`. Dates
accept explicit raw DD-MM-YYYY, clean YYYY-MM-DD, or pandas datetimes. Monday is
day 0; weekends are Saturday/Sunday. Delay remains signed, so early deliveries
have a negative delay and ratio. ETA and item count must be finite and positive;
distance, order value and actual delivery duration must be finite and nonnegative.

Distance intervals in km are **[0, 2], (2, 5], (5, 8], (8, +infinity)** with labels
`0-2`, `2-5`, `5-8`, `8+`; the lower endpoint 0 is included. Every valid finite
nonnegative distance receives a band. Membership is explicitly
`Basic: 0, Silver: 1, Gold: 2`. Alphabetical encoding would put Gold before Silver,
contradicting increasing membership level. The explicit mapping preserves that
semantic order rather than treating alphabetic order as meaningful.

One-hot columns always include every declared category in `src/features.py`:
2 city tiers, 6 cuisines, 4 payment modes and 2 weather values, with no category
dropped. Unsupported or missing categories fail clearly rather than becoming an
all-zero unknown category. Raw strings remain for joins and group reporting;
Part B must select model inputs explicitly, excluding identifiers and target.

Scaling is deferred to Part B, where each scaler is fitted only to training data
inside cross-validation folds so hold-out information cannot set its parameters.
The brief intentionally computes cleaning statistics on all deduplicated rows
and later segmentation on all customers: these are known global-preprocessing
simplifications, not a fully leakage-free production evaluation. Actual delivery
duration is available only after delivery, so these features cannot justify a
pre-dispatch refund-risk claim. No model has been trained in Part A.
"""
    _write_text(root / "docs/data_audit.md", document)


def write_eda(root: Path, raw: pd.DataFrame) -> None:
    """Compute all four required raw-data exploration tables."""
    rows = []
    for column in EDA_COLUMNS:
        values = raw[column].dropna()
        q1, median, q3 = values.quantile([0.25, 0.5, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        rows.append(
            {
                "column": column,
                "observed": len(values),
                "missing": int(raw[column].isna().sum()),
                "min": values.min(),
                "Q1": q1,
                "median": median,
                "Q3": q3,
                "max": values.max(),
                "skewness": values.skew(),
                "IQR": iqr,
                "lower_fence": lower,
                "upper_fence": upper,
                "outliers": int(((values < lower) | (values > upper)).sum()),
            }
        )
    summaries = pd.DataFrame(rows).set_index("column")
    most_skewed = summaries["skewness"].abs().idxmax()
    correlations = raw.select_dtypes(include="number").corr()["refund_requested"]
    correlations = correlations.to_frame("Pearson_r")
    correlations["absolute_r"] = correlations["Pearson_r"].abs()
    correlations["paired_rows"] = [
        int(raw[[column, "refund_requested"]].notna().all(axis=1).sum())
        for column in correlations.index
    ]
    correlations = correlations.sort_values(
        "absolute_r", ascending=False, kind="stable"
    )
    groups = []
    for column in ("city_tier", "payment_mode", "weather"):
        table = raw.groupby(column, dropna=False)["refund_requested"].agg(
            orders="size", refund_positives="sum", refund_rate="mean"
        )
        table["refund_rate_percent"] = 100 * table.pop("refund_rate")
        groups.append(f"### By {column}\n\n{markdown_table(table, column)}")

    grouped_tables = "\n\n".join(groups)
    document = f"""# Part A — Exploratory data findings

Generated with `python -m scripts.part_a eda`. Basis: all **{len(raw)} raw rows**,
including the **{int(raw.duplicated().sum())} duplicate rows**, before imputation.
This differs deliberately from the 4000-row basis used for cleaning and modelling.
Numeric summaries omit missing values column by column; paired correlations omit
rows missing either value. Group counts include every raw row and the target has
no missing values. Continuous values are displayed to six decimals; calculations
are not rounded in advance. All data is synthetic; association is not causation.

## (a) Five-number summaries and skewness

{markdown_table(summaries[['observed', 'missing', 'min', 'Q1', 'median', 'Q3', 'max', 'skewness']], 'column')}

The most skewed column by absolute sample skewness is **{most_skewed}**
(skewness **{summaries.loc[most_skewed, 'skewness']:.6f}**): its long upper tail
extends far beyond the upper quartile, consistent with the injected extremes.

## (b) IQR outliers

Fences are Q1 − 1.5 × IQR and Q3 + 1.5 × IQR, using pandas' default linear
quantiles. Values exactly on a fence are not outliers. These are exploration
counts, not deletion instructions; raw and deduplicated IQR counts can differ.

{markdown_table(summaries[['observed', 'IQR', 'lower_fence', 'upper_fence', 'outliers']], 'column')}

## (c) Numeric correlations with refund_requested

All numeric columns are included, including the target's self-correlation of 1.
Rows are sorted by absolute Pearson correlation, largest first. IDs and raw date
strings are excluded because they are not numeric model measurements.

{markdown_table(correlations, 'column')}

## (d) Grouped refund rates

Each percentage is 100 × refund positives / orders within that raw-data group.

{grouped_tables}
"""
    _write_text(root / "docs/eda_findings.md", document)


def save_cleaned(root: Path, raw: pd.DataFrame) -> None:
    processed = root / "data/processed"
    processed.mkdir(parents=True, exist_ok=True)
    cleaned = clean_orders(raw)
    cleaned.to_csv(processed / "orders_clean.csv", index=False, date_format="%Y-%m-%d")
    metadata = cleaning_statistics(raw)
    metadata["versions"] = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }
    metadata["source_sha256"] = _raw_checksums(root)
    metadata["generator_sha256"] = _sha256(root / "src/generate_data.py")
    _write_text(
        processed / "cleaning_metadata.json",
        json.dumps(metadata, indent=2, allow_nan=False),
    )
    print(f"cleaned {cleaned.shape}; missing cells {int(cleaned.isna().sum().sum())}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("audit", "eda", "clean", "features", "all"))
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    arguments = parser.parse_args()
    root = arguments.root.resolve()
    before = _raw_checksums(root)
    raw = read_orders(root / "data/raw/orders.csv")
    stages = (
        ("audit", "eda", "clean", "features")
        if arguments.stage == "all"
        else (arguments.stage,)
    )
    for stage in stages:
        if stage == "audit":
            write_audit(root, raw)
        elif stage == "eda":
            write_eda(root, raw)
        elif stage == "clean":
            save_cleaned(root, raw)
        else:
            cleaned = read_orders(root / "data/processed/orders_clean.csv")
            features = build_features(cleaned)
            features.to_csv(
                root / "data/processed/orders_features.csv",
                index=False,
                date_format="%Y-%m-%d",
            )
            print(
                f"features {features.shape}; missing bands {features.distance_band.isna().sum()}"
            )
        print(f"completed Part A stage: {stage}")
    if before != _raw_checksums(root):
        raise RuntimeError("Raw data checksums changed during Part A processing")


if __name__ == "__main__":
    main()
