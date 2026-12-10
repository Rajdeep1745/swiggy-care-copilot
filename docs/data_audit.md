# Part A — Data audit

I generated this audit with `python -m scripts.part_a audit`. The raw table is
the basis of the audit and EDA; cleaning statistics use exact-deduplicated rows.
Continuous report values are rounded to six decimals; calculations retain full
precision.

## Provenance and versions

I preserved the supplied Appendix A generator without reformatting, with
seed 2604. All data and policies are synthetic and are not actual Swiggy
records. Canonical runtime: Python 3.11.18, NumPy 2.4.6, pandas 3.1.1. The brief
references NumPy 2.5.5; the verified Python 3.11 environment uses 2.4.6.
Reference comparisons are measured below; raw files are never altered to match
them.

Generator SHA-256:
`e1be2bfe716603ad0b0b59b1ac8f4805b1194d58b574fac132069f2d48a869db`.

| raw_file    | sha256                                                           |
| ----------- | ---------------------------------------------------------------- |
| orders.csv  | 12251dfcab9ceae6d3b228cfa8ee75526b05120feb2be661315f66e73cafbe3c |
| tickets.csv | b9be97f6e4daed4700c75b1770515d15058afde1ff75042b4e86f2944ee3d2fe |
| policies.md | 263ecec27cb7bd22d93c26fba737dac04c95a214fea5acc87fb9fcc54029dc5e |

Raw reproduction must use a separate temporary directory. Never regenerate over
the canonical raw files. Processed CSVs and reports are reproducible outputs.

## Raw audit contract and counts

`audit_orders(df)` returns a dictionary with `shape` (rows, columns), `dtypes`
(column-to-string mapping), `missing_counts` (column-to-integer mapping),
`duplicate_count` (integer), and `numeric_describe` (pandas DataFrame). It does
not mutate the input. Relative loader paths resolve from the repository root;
loading preserves raw date strings for an honest dtype audit.

- Raw orders: **4080 rows × 21 columns**.
- Exact duplicate rows after the first occurrence: **80**.
- Unique orders: **4000**; distinct customers: **1048**.
- Deduplicated refund positives: **427** (10.675000%).
- Injected-range order values (at least INR 4500): **8**.
- Tickets: **900 rows × 4 columns**.
- Handbook policy headings: **12**, P01, P02, P03, P04, P05, P06, P07, P08, P09,
  P10, P11, P12.

### Reference comparisons

| check                    | reference                                                                            | observed                                                                             | status |
| ------------------------ | ------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------ | ------ |
| raw shape                | (4080, 21)                                                                           | (4080, 21)                                                                           | PASS   |
| exact duplicates         | 80                                                                                   | 80                                                                                   | PASS   |
| unique orders            | 4000                                                                                 | 4000                                                                                 | PASS   |
| distinct customers       | 1048                                                                                 | 1048                                                                                 | PASS   |
| rating missing, raw      | 169                                                                                  | 169                                                                                  | PASS   |
| rating missing, unique   | 165                                                                                  | 165                                                                                  | PASS   |
| age missing, raw         | 195                                                                                  | 195                                                                                  | PASS   |
| age missing, unique      | 189                                                                                  | 189                                                                                  | PASS   |
| refund positives, unique | 427                                                                                  | 427                                                                                  | PASS   |
| injected-range extremes  | 8                                                                                    | 8                                                                                    | PASS   |
| ticket shape             | (900, 4)                                                                             | (900, 4)                                                                             | PASS   |
| ticket category counts   | [150, 150, 150, 150, 150, 150]                                                       | [150, 150, 150, 150, 150, 150]                                                       | PASS   |
| policy IDs               | ['P01', 'P02', 'P03', 'P04', 'P05', 'P06', 'P07', 'P08', 'P09', 'P10', 'P11', 'P12'] | ['P01', 'P02', 'P03', 'P04', 'P05', 'P06', 'P07', 'P08', 'P09', 'P10', 'P11', 'P12'] | PASS   |

### All column dtypes and missing counts

| column               | dtype   | missing_raw | missing_deduplicated |
| -------------------- | ------- | ----------- | -------------------- |
| order_id             | str     | 0           | 0                    |
| customer_id          | str     | 0           | 0                    |
| order_date           | str     | 0           | 0                    |
| order_hour           | int64   | 0           | 0                    |
| city                 | str     | 0           | 0                    |
| city_tier            | str     | 0           | 0                    |
| cuisine_category     | str     | 0           | 0                    |
| membership_level     | str     | 0           | 0                    |
| payment_mode         | str     | 0           | 0                    |
| weather              | str     | 0           | 0                    |
| items_count          | int64   | 0           | 0                    |
| order_value_inr      | int64   | 0           | 0                    |
| delivery_distance_km | float64 | 0           | 0                    |
| promised_eta_min     | int64   | 0           | 0                    |
| actual_delivery_min  | int64   | 0           | 0                    |
| restaurant_rating    | float64 | 169         | 165                  |
| customer_age         | float64 | 195         | 189                  |
| customer_tenure_days | int64   | 0           | 0                    |
| orders_last_90d      | int64   | 0           | 0                    |
| avg_order_value_inr  | int64   | 0           | 0                    |
| refund_requested     | int64   | 0           | 0                    |

### Numeric describe on all raw rows

`count` excludes missing cells in that column. Other numeric summaries use those
observed values; duplicate rows remain here to match the raw audit requirement.

| statistic | order_hour  | items_count | order_value_inr | delivery_distance_km | promised_eta_min | actual_delivery_min | restaurant_rating | customer_age | customer_tenure_days | orders_last_90d | avg_order_value_inr | refund_requested |
| --------- | ----------- | ----------- | --------------- | -------------------- | ---------------- | ------------------- | ----------------- | ------------ | -------------------- | --------------- | ------------------- | ---------------- |
| count     | 4080.000000 | 4080.000000 | 4080.000000     | 4080.000000          | 4080.000000      | 4080.000000         | 3911.000000       | 3885.000000  | 4080.000000          | 4080.000000     | 4080.000000         | 4080.000000      |
| mean      | 17.283333   | 3.589216    | 397.343873      | 4.132034             | 36.512255        | 50.958333           | 4.084045          | 40.797683    | 557.573529           | 10.912990       | 370.720343          | 0.106863         |
| std       | 3.780392    | 1.583620    | 370.399715      | 2.368741             | 9.917178         | 18.839660           | 0.491884          | 13.888690    | 293.421539           | 5.775062        | 184.174252          | 0.308977         |
| min       | 10.000000   | 1.000000    | 95.000000       | 0.400000             | 15.000000        | 13.000000           | 2.500000          | 18.000000    | 3.000000             | 1.000000        | 156.000000          | 0.000000         |
| 25%       | 14.000000   | 2.000000    | 244.750000      | 2.400000             | 29.000000        | 39.000000           | 3.700000          | 28.000000    | 417.750000           | 5.000000        | 262.000000          | 0.000000         |
| 50%       | 18.000000   | 3.000000    | 312.000000      | 3.700000             | 35.000000        | 49.000000           | 4.100000          | 41.000000    | 588.000000           | 13.000000       | 298.500000          | 0.000000         |
| 75%       | 20.000000   | 5.000000    | 430.000000      | 5.400000             | 42.000000        | 59.000000           | 4.400000          | 53.000000    | 755.000000           | 15.000000       | 355.000000          | 0.000000         |
| max       | 23.000000   | 9.000000    | 8874.000000     | 14.000000            | 80.000000        | 290.000000          | 5.000000          | 65.000000    | 1309.000000          | 22.000000       | 963.000000          | 1.000000         |

### Ticket category counts

| category              | tickets |
| --------------------- | ------- |
| app_or_account        | 150     |
| food_quality          | 150     |
| late_delivery         | 150     |
| payment_failure       | 150     |
| refund_status         | 150     |
| wrong_or_missing_item | 150     |

### Named scenario orders checked before processing

These are measured lookups, not edited rows or hard-coded tool outputs.

| order_id  | promised_eta_min | actual_delivery_min | delay_min |
| --------- | ---------------- | ------------------- | --------- |
| ORD000266 | 30               | 134                 | 104       |
| ORD000047 | 41               | 99                  | 58        |
| ORD000009 | 37               | 67                  | 30        |
| ORD000001 | 31               | 60                  | 29        |
| ORD000002 | 29               | 37                  | 8         |

## Cleaning decisions and actual outcome

Exact duplicate rows are removed keeping the first occurrence. Conflicting rows
sharing an order ID cause a validation error instead of silent deletion. Dates
are parsed explicitly with `%d-%m-%Y`; processed CSVs use `%Y-%m-%d`.

Missing restaurant ratings use the deduplicated median **4.100000**; the median
is resistant to extremes and retains a typical bounded rating. Missing customer
ages use median **41.000000**; this avoids inventing an extreme age and is a
simple robust choice for synthetic missingness. Imputation creates typical
values and does not recover the unknown true values.

For deduplicated order values, Q1 = **245.000000 INR**, Q3 = **429.000000 INR**,
IQR = **184.000000 INR**, lower fence = **-31.000000 INR**, and upper fence =
**705.000000 INR**. Values strictly outside either fence get boolean
`is_high_value_order`. The actual flag count is **410 / 4000** (10.250000%),
including all **8** injected-range extremes. An IQR flag identifies a tail
observation, not a corrupt row. Deleting these orders would discard valid
high-value synthetic cases and change the required 4000-order population; every
outlier is retained.

`clean_orders` returns **4000 rows**, **0 missing cells**, and **4000 unique
order IDs**. Source frames are copied. `cleaning_metadata.json` records fixed
medians/fences, versions and source hashes; future inference must reuse the
fitted statistics rather than refit on requests.

## Feature contract and evaluation limitations

`build_features` returns a new, unscaled table, preserving IDs, original
categories, and the target when supplied. It also works without
`refund_requested`. Dates accept explicit raw DD-MM-YYYY, clean YYYY-MM-DD, or
pandas datetimes. Monday is day 0; weekends are Saturday/Sunday. Delay remains
signed, so early deliveries have a negative delay and ratio. ETA and item count
must be finite and positive; distance, order value and actual delivery duration
must be finite and nonnegative.

Distance intervals in km are **[0, 2], (2, 5], (5, 8], (8, +infinity)** with
labels `0-2`, `2-5`, `5-8`, `8+`; the lower endpoint 0 is included. Every valid
finite nonnegative distance receives a band. Membership is explicitly
`Basic: 0, Silver: 1, Gold: 2`. Alphabetical encoding would put Gold before
Silver, contradicting increasing membership level. The explicit mapping
preserves that semantic order rather than treating alphabetic order as
meaningful.

One-hot columns always include every declared category in `src/features.py`: 2
city tiers, 6 cuisines, 4 payment modes and 2 weather values, with no category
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
