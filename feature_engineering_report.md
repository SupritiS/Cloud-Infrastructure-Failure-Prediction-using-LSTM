# Feature Engineering Pipeline Report

## Pipeline Stage

This stage follows preprocessing:

```text
Raw Data EDA
  -> Preprocessing Pipeline
  -> Feature Engineering Pipeline
  -> Feature Store
```

Feature engineering script:

```text
src/features/build_feature_store.py
```

Input:

```text
data/processed/borg_traces_preprocessed.csv
```

Output:

```text
data/processed/feature_store/borg_feature_store.csv
```

Metadata:

```text
data/processed/feature_store/feature_store_metadata.json
```

## Purpose

The feature engineering pipeline converts the cleaned preprocessed dataset into a richer feature table for machine learning.

The generated feature store includes:

```text
- original cleaned features
- CPU and memory ratio features
- CPU distribution features
- time-derived features
- machine-level rolling statistics
- machine-level lag features
- machine failure history features
- frequency encodings for high-cardinality categorical fields
```

## Main Feature Groups

### Resource Ratio Features

These features compare requested resources with observed usage.

Examples:

```text
cpu_average_to_request_ratio
cpu_max_to_request_ratio
cpu_max_to_average_ratio
memory_average_to_request_ratio
memory_max_to_request_ratio
assigned_to_requested_memory_ratio
page_cache_to_assigned_memory_ratio
```

These help identify resource pressure, overuse, underuse, and sudden spikes.

### CPU Distribution Features

These features summarize CPU percentile behavior.

Examples:

```text
cpu_p90_to_median_ratio
cpu_max_to_p90_ratio
cpu_tail_p99_to_p90_ratio
cpu_iqr
cpu_tail_spread
cpu_full_range
```

These are useful for detecting instability and tail CPU spikes.

### Time Features

Generated time features:

```text
time_seconds
time_hours
hour_from_start
day_from_start
hour_of_day
measurement_duration_seconds
```

These help the model learn temporal patterns.

### Rolling Machine Features

Rolling features are calculated per `machine_id` using a default window of 10 previous records.

For selected metrics, the pipeline creates:

```text
lag_1
rolling_mean_10
rolling_std_10
delta_from_lag_1
```

Example:

```text
average_cpus_lag_1
average_cpus_rolling_mean_10
average_cpus_rolling_std_10
average_cpus_delta_from_lag_1
```

These features are especially useful for LSTM preparation because they capture recent behavior on the same machine.

### Machine History Features

The pipeline creates historical machine-level failure features:

```text
machine_previous_failure_count
machine_previous_record_count
machine_previous_failure_rate
```

These describe whether a machine has shown previous failure behavior.

### Frequency Encoding Features

High-cardinality categorical fields are encoded using frequency encoding.

Encoded source fields:

```text
user
collection_name
collection_logical_name
constraint
start_after_collection_ids
```

Generated examples:

```text
user_frequency
collection_name_frequency
collection_logical_name_frequency
constraint_frequency
start_after_collection_ids_frequency
```

The raw text columns are dropped after frequency features are created.

## Feature Store Summary

Current generated feature store:

```text
Rows: 405,894
Columns: 102
```

Target column:

```text
failed
```

Entity columns:

```text
machine_id
collection_id
instance_index
cluster
```

## How to Run

From the project root:

```zsh
.venv/bin/python src/features/build_feature_store.py
```

Custom rolling window:

```zsh
.venv/bin/python src/features/build_feature_store.py --rolling-window 20
```

Custom input and output:

```zsh
.venv/bin/python src/features/build_feature_store.py \
  --input data/processed/borg_traces_preprocessed.csv \
  --output data/processed/feature_store/borg_feature_store.csv
```

## Next Step

The next project stage should use the feature store to create LSTM-ready sequences:

```text
Feature Store
  -> Sequence Builder
  -> Train/Validation/Test Split
  -> LSTM Model Training
```
