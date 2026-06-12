# Preprocessing Report

## Project

Cloud Infrastructure Failure Prediction using LSTM

## Purpose

The preprocessing pipeline converts the raw Google 2019 Cluster Sample Dataset into a cleaner, model-ready dataset for failure prediction.

Raw data contains a mixture of numeric columns, anonymized identifiers, stringified dictionaries, stringified CPU percentile arrays, event labels, and missing values. The goal of preprocessing is to transform these fields into a structured tabular format that can later be used to build time-series sequences for an LSTM model.

Preprocessing script:

```text
src/preprocessing/preprocess_data.py
```

Raw input file:

```text
data/raw/borg_traces_data.csv
```

Processed output file:

```text
data/processed/borg_traces_preprocessed.csv
```

## Raw Dataset Summary

The raw dataset contains:

```text
Rows: 405,894
Columns: 34
```

The raw data represents workload events from a Google Borg cluster trace sample. Each row contains information about a task or instance event, its scheduling metadata, requested resources, observed resource usage, machine information, and failure outcome.

The main prediction target is:

```text
failed
```

Target meaning:

```text
0 = not failed
1 = failed
```

Target distribution:

```text
failed = 0: 313,216 rows
failed = 1: 92,678 rows
```

## Preprocessing Logic

### 1. Load the Raw CSV

The script first reads the raw dataset:

```python
df = pd.read_csv(input_path)
```

By default, `input_path` points to:

```text
data/raw/borg_traces_data.csv
```

### 2. Drop the Extra CSV Index Column

The raw dataset contains an unnecessary column:

```text
Unnamed: 0
```

This column is only an old CSV index and does not contain useful modeling information.

The script removes it:

```python
df = df.drop(columns=["Unnamed: 0"])
```

### 3. Parse Dictionary-Like Resource Columns

Several raw columns are stored as strings that look like Python dictionaries.

Example:

```python
{'cpus': 0.020660400390625, 'memory': 0.014434814453125}
```

The script parses these string values into separate numeric CPU and memory columns.

Parsed source columns:

```text
resource_request
average_usage
maximum_usage
random_sample_usage
```

Generated columns:

```text
requested_cpus
requested_memory
average_cpus
average_memory
maximum_cpus
maximum_memory
random_sample_cpus
random_sample_memory
```

This step is important because machine learning models cannot directly use dictionary strings. They need numeric feature columns.

### 4. Parse CPU Usage Distribution Arrays

The raw dataset contains CPU usage distribution columns stored as stringified arrays:

```text
cpu_usage_distribution
tail_cpu_usage_distribution
```

Example:

```text
[0.00314331 0.00381088 0.00401306 ... 0.01194763]
```

The script extracts each number from these arrays and creates separate percentile columns.

Generated columns from `cpu_usage_distribution`:

```text
cpu_usage_min
cpu_usage_p10
cpu_usage_p20
cpu_usage_p30
cpu_usage_p40
cpu_usage_p50
cpu_usage_p60
cpu_usage_p70
cpu_usage_p80
cpu_usage_p90
cpu_usage_max
```

Generated columns from `tail_cpu_usage_distribution`:

```text
tail_cpu_usage_p91
tail_cpu_usage_p92
tail_cpu_usage_p93
tail_cpu_usage_p94
tail_cpu_usage_p95
tail_cpu_usage_p96
tail_cpu_usage_p97
tail_cpu_usage_p98
tail_cpu_usage_p99
```

These features are useful because they capture CPU behavior across a usage window, including spikes and tail usage.

### 5. Add Measurement Duration

The script creates a new time-window feature:

```python
measurement_duration = end_time - start_time
```

Generated column:

```text
measurement_duration
```

This feature tells how long the resource usage measurement window lasted.

### 6. Drop Original Raw String Columns

After parsing the stringified dictionary and array columns, the original raw string columns are no longer needed.

Dropped columns:

```text
resource_request
average_usage
maximum_usage
random_sample_usage
cpu_usage_distribution
tail_cpu_usage_distribution
```

The parsed numeric columns are kept instead.

### 7. Remove Data Leakage Columns

The goal is to predict whether a workload fails using information available before or during its resource behavior.

The raw dataset contains columns that directly reveal the event outcome:

```text
event
instance_events_type
collections_events_type
```

These are removed by default because `failed` is derived from the event outcome. If these columns are used as input features, the model would learn the answer directly instead of learning meaningful failure patterns.

Dropped leakage columns:

```text
event
instance_events_type
collections_events_type
```

The target column is kept:

```text
failed
```

### 8. Sort Data for Sequence Modeling

LSTM models require ordered sequences. The script sorts records using:

```python
df.sort_values(["machine_id", "time", "collection_id", "instance_index"])
```

Sorting order:

```text
machine_id
time
collection_id
instance_index
```

This prepares the data for future sequence construction, especially if sequences are grouped by machine.

### 9. Handle Missing Values

The script fills missing values after feature parsing.

For numeric columns:

```text
missing value -> column median
```

If a numeric column is entirely missing:

```text
missing value -> 0.0
```

For categorical or text columns:

```text
missing value -> "unknown"
```

This ensures the final processed dataset contains no missing values.

### 10. Save the Processed Dataset

The final dataset is saved as:

```text
data/processed/borg_traces_preprocessed.csv
```

The script writes the file without a DataFrame index:

```python
df.to_csv(output_path, index=False)
```

## Processed Dataset Summary

After preprocessing, the processed dataset contains:

```text
Rows: 405,894
Columns: 53
Missing values: 0
```

The processed dataset keeps the target column:

```text
failed
```

It removes direct leakage columns by default and adds parsed numeric features for resource request, resource usage, CPU distribution, and measurement duration.

## Main Output Features

### Resource Request Features

```text
requested_cpus
requested_memory
```

These represent CPU and memory requested by the workload.

### Average Usage Features

```text
average_cpus
average_memory
```

These represent average CPU and memory usage over the measurement window.

### Maximum Usage Features

```text
maximum_cpus
maximum_memory
```

These represent peak CPU and memory usage.

### Random Sample Usage Features

```text
random_sample_cpus
random_sample_memory
```

These represent resource usage from a random sample. In the raw data, random sample memory is often missing, so missing values are filled during preprocessing.

### CPU Distribution Features

```text
cpu_usage_min
cpu_usage_p10
cpu_usage_p20
cpu_usage_p30
cpu_usage_p40
cpu_usage_p50
cpu_usage_p60
cpu_usage_p70
cpu_usage_p80
cpu_usage_p90
cpu_usage_max
```

These describe CPU usage percentiles across the measurement window.

### Tail CPU Distribution Features

```text
tail_cpu_usage_p91
tail_cpu_usage_p92
tail_cpu_usage_p93
tail_cpu_usage_p94
tail_cpu_usage_p95
tail_cpu_usage_p96
tail_cpu_usage_p97
tail_cpu_usage_p98
tail_cpu_usage_p99
```

These describe high-end CPU usage behavior and may help identify spikes before failures.

### Time Feature

```text
measurement_duration
```

This represents the length of the resource measurement interval.

## Columns Excluded from Modeling by Default

The following columns are excluded because they are raw string representations already converted into numeric features:

```text
resource_request
average_usage
maximum_usage
random_sample_usage
cpu_usage_distribution
tail_cpu_usage_distribution
```

The following columns are excluded to prevent data leakage:

```text
event
instance_events_type
collections_events_type
```

## Why Data Leakage Matters

The `failed` target is derived from the event outcome. Therefore, if the model is given `event`, `instance_events_type`, or `collections_events_type`, it can infer the target directly.

That would produce unrealistically high accuracy and would not represent a useful failure prediction system.

For a realistic LSTM model, input features should represent information available before the failure is known, such as:

```text
resource usage history
scheduling metadata
machine-level workload behavior
cluster information
time-window features
```

## How to Run the Preprocessing Script

From the project root:

```zsh
python src/preprocessing/preprocess_data.py
```

Using the virtual environment directly:

```zsh
.venv/bin/python src/preprocessing/preprocess_data.py
```

Custom input and output paths:

```zsh
.venv/bin/python src/preprocessing/preprocess_data.py \
  --input data/raw/borg_traces_data.csv \
  --output data/processed/borg_traces_preprocessed.csv
```

To keep leakage columns for inspection only:

```zsh
.venv/bin/python src/preprocessing/preprocess_data.py --keep-leakage-columns
```

The `--keep-leakage-columns` option should not be used for final model training.

## Recommended Next Steps

The processed CSV is now suitable for the next phase of the project.

Recommended next steps:

```text
1. Select numeric and categorical model features.
2. Encode categorical variables.
3. Scale numeric features.
4. Create chronological sequences for LSTM input.
5. Split data into train, validation, and test sets using time-aware splitting.
6. Train an LSTM binary classifier using failed as the target.
7. Evaluate with precision, recall, F1-score, ROC-AUC, and confusion matrix.
```

For failure prediction, recall is especially important because missing a true failure may be more costly than raising a false alert.
