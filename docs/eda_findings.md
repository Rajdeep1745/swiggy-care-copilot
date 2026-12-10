# Part A — Exploratory data findings

I generated these findings with `python -m scripts.part_a eda`. I used all
**4080 raw rows**, including the **80 duplicate rows**, before imputation. This
differs deliberately from the 4000-row basis used for cleaning and modelling.
Numeric summaries omit missing values column by column; paired correlations omit
rows missing either value. Group counts include every raw row and the target has
no missing values. Continuous values are displayed to six decimals; calculations
are not rounded in advance. All data is synthetic; association is not causation.

## (a) Five-number summaries and skewness

| column               | observed | missing | min       | Q1         | median     | Q3         | max         | skewness  |
| -------------------- | -------- | ------- | --------- | ---------- | ---------- | ---------- | ----------- | --------- |
| order_value_inr      | 4080     | 0       | 95.000000 | 244.750000 | 312.000000 | 430.000000 | 8874.000000 | 12.342010 |
| delivery_distance_km | 4080     | 0       | 0.400000  | 2.400000   | 3.700000   | 5.400000   | 14.000000   | 1.059347  |
| actual_delivery_min  | 4080     | 0       | 13.000000 | 39.000000  | 49.000000  | 59.000000  | 290.000000  | 2.629385  |
| restaurant_rating    | 3911     | 169     | 2.500000  | 3.700000   | 4.100000   | 4.400000   | 5.000000    | -0.138545 |

The most skewed column by absolute sample skewness is **order_value_inr**
(skewness **12.342010**): its long upper tail extends far beyond the upper
quartile, consistent with the injected extremes.

## (b) IQR outliers

Fences are Q1 − 1.5 × IQR and Q3 + 1.5 × IQR, using pandas' default linear
quantiles. Values exactly on a fence are not outliers. These are exploration
counts, not deletion instructions; raw and deduplicated IQR counts can differ.

| column               | observed | IQR        | lower_fence | upper_fence | outliers |
| -------------------- | -------- | ---------- | ----------- | ----------- | -------- |
| order_value_inr      | 4080     | 185.250000 | -33.125000  | 707.875000  | 421      |
| delivery_distance_km | 4080     | 3.000000   | -2.100000   | 9.900000    | 106      |
| actual_delivery_min  | 4080     | 20.000000  | 9.000000    | 89.000000   | 108      |
| restaurant_rating    | 3911     | 0.700000   | 2.650000    | 5.450000    | 13       |

## (c) Numeric correlations with refund_requested

All numeric columns are included, including the target's self-correlation of 1.
Rows are sorted by absolute Pearson correlation, largest first. IDs and raw date
strings are excluded because they are not numeric model measurements.

| column               | Pearson_r | absolute_r | paired_rows |
| -------------------- | --------- | ---------- | ----------- |
| refund_requested     | 1.000000  | 1.000000   | 4080        |
| actual_delivery_min  | 0.334324  | 0.334324   | 4080        |
| restaurant_rating    | -0.120365 | 0.120365   | 3911        |
| order_hour           | 0.076916  | 0.076916   | 4080        |
| items_count          | 0.051157  | 0.051157   | 4080        |
| orders_last_90d      | -0.033670 | 0.033670   | 4080        |
| avg_order_value_inr  | 0.033371  | 0.033371   | 4080        |
| delivery_distance_km | 0.019707  | 0.019707   | 4080        |
| promised_eta_min     | 0.017014  | 0.017014   | 4080        |
| customer_tenure_days | -0.015389 | 0.015389   | 4080        |
| customer_age         | -0.006183 | 0.006183   | 3885        |
| order_value_inr      | 0.000405  | 0.000405   | 4080        |

## (d) Grouped refund rates

Each percentage is 100 × refund positives / orders within that raw-data group.

### By city_tier

| city_tier | orders | refund_positives | refund_rate_percent |
| --------- | ------ | ---------------- | ------------------- |
| Metro     | 3242   | 326              | 10.055521           |
| Tier-2    | 838    | 110              | 13.126492           |

### By payment_mode

| payment_mode     | orders | refund_positives | refund_rate_percent |
| ---------------- | ------ | ---------------- | ------------------- |
| Card             | 758    | 83               | 10.949868           |
| Cash on Delivery | 696    | 84               | 12.068966           |
| UPI              | 2208   | 221              | 10.009058           |
| Wallet           | 418    | 48               | 11.483254           |

### By weather

| weather | orders | refund_positives | refund_rate_percent |
| ------- | ------ | ---------------- | ------------------- |
| Clear   | 3299   | 323              | 9.790846            |
| Rain    | 781    | 113              | 14.468630           |
