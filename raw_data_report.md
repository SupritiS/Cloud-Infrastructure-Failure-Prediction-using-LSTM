# Raw Data Report

## Dataset Overview

Raw dataset file:

```text
data/raw/borg_traces_data.csv
```

Dataset source:

```text
Google 2019 Cluster Sample Dataset from Kaggle
https://www.kaggle.com/datasets/derrickmwiti/google-2019-cluster-sample
```

The downloaded CSV is a Kaggle-prepared sample of the Google Borg cluster trace. Google Borg is a cluster management system used to schedule and run workloads across large-scale compute clusters. The dataset contains task or instance events, collection/job metadata, machine identifiers, resource requests, and resource usage metrics.

The raw CSV has:

```text
Rows: 405,894
Columns: 34
Approximate size: 313 MB
```

Each row represents an instance-level workload event combined with usage information for a workload running on a machine in a Google cluster.

At a high level, each record contains:

```text
workload metadata + scheduling metadata + requested resources + observed usage + event outcome
```

For failure prediction, the most important outcome columns are:

```text
event
failed
```

The `failed` column is a binary label:

```text
0 = not failed
1 = failed
```

In this dataset:

```text
failed = 0: 313,216 rows
failed = 1: 92,678 rows
```

## Field Descriptions

### Index and Time Fields

`Unnamed: 0`

Extra CSV index column. This column does not contain meaningful modeling information and can usually be dropped during preprocessing.

`time`

Timestamp of the event. In the original Google cluster trace schema, timestamps are measured in microseconds from the start of the trace.

`start_time`

Start timestamp of the resource usage measurement window.

`end_time`

End timestamp of the resource usage measurement window.

These time fields are important for LSTM modeling because sequence models require chronological ordering. Events may be sorted by `machine_id`, `collection_id`, `instance_index`, and `time` depending on the sequence design.

### Event Fields

`instance_events_type`

Numeric code representing the instance-level event type.

`collections_events_type`

Numeric code representing the collection-level event type. In this Kaggle-prepared CSV, this column matches `instance_events_type` row-for-row.

`event`

Human-readable event label. Values found in the dataset include:

```text
ENABLE
EVICT
FAIL
FINISH
KILL
LOST
QUEUE
SCHEDULE
UPDATE_PENDING
UPDATE_RUNNING
```

Observed event counts:

```text
FINISH: 92,867
FAIL: 92,678
ENABLE: 75,907
SCHEDULE: 69,104
LOST: 59,515
EVICT: 14,756
KILL: 951
UPDATE_PENDING: 111
QUEUE: 4
UPDATE_RUNNING: 1
```

`failed`

Binary failure label derived from the event outcome.

```text
FAIL -> 1
all other events -> 0
```

This is the most direct target column for failure prediction.

Important note: the Kaggle file is already preprocessed and flattened. The numeric event mapping should be interpreted together with the `event` string column instead of assuming that the numbers directly match the original Google trace enum values.

### Collection and Job Fields

`collection_id`

Identifier for the collection/job that the instance belongs to. A collection groups related task instances.

`collection_type`

Type of collection.

```text
0 = JOB
1 = ALLOC_SET
```

A job is a workload made up of one or more task instances. An alloc set represents an allocation of resources.

`collection_name`

Obfuscated collection name. This is anonymized and should be treated as a categorical identifier.

`collection_logical_name`

Obfuscated logical collection name. This is also anonymized and should be treated as a categorical identifier.

`start_after_collection_ids`

List of collection IDs that must complete before this collection starts. Many rows contain an empty list:

```text
[]
```

`alloc_collection_id`

Identifier of the allocation collection in which the task is running. A value of `0` generally means no allocation collection is associated.

### Instance and Machine Fields

`instance_index`

Index of the instance/task inside its collection.

`machine_id`

Obfuscated machine identifier where the instance ran.

`cluster`

Cluster or cell identifier. The sample contains 8 unique cluster values.

These fields are useful for creating temporal sequences. For example, one LSTM approach could build sequences per machine, while another could build sequences per collection or task instance.

### Scheduling Fields

`scheduling_class`

Latency sensitivity class. Higher values generally indicate more latency-sensitive workloads.

```text
0 = least latency sensitive / best effort
1 = latency insensitive, often batch workloads
2 = latency sensitive
3 = most latency sensitive
```

Observed counts:

```text
2: 131,567
0: 120,414
1: 105,329
3: 48,584
```

`priority`

Scheduling priority. Higher values generally represent workloads that should receive stronger scheduling preference.

`scheduler`

Scheduler used for the workload.

```text
0 = default scheduler
1 = batch scheduler
```

Observed counts:

```text
0.0: 254,938
1.0: 149,997
missing: 959
```

`vertical_scaling`

Vertical autoscaling setting.

```text
1 = vertical scaling disabled
2 = constrained vertical scaling
3 = fully automated vertical scaling
```

Observed counts:

```text
2.0: 166,174
1.0: 147,981
3.0: 90,780
missing: 959
```

### Resource Request Fields

`resource_request`

Stringified dictionary containing requested CPU and memory resources.

Example:

```python
{'cpus': 0.020660400390625, 'memory': 0.014434814453125}
```

This should be parsed into separate numeric columns, such as:

```text
requested_cpus
requested_memory
```

`constraint`

Machine placement constraints. Most rows contain:

```text
[]
```

This column indicates requirements that may restrict which machines can run the workload.

### Resource Usage Fields

`average_usage`

Stringified dictionary containing average CPU and memory usage over the measurement window.

Example:

```python
{'cpus': 0.00466156005859375, 'memory': 0.00592041015625}
```

This should be parsed into:

```text
average_cpu_usage
average_memory_usage
```

`maximum_usage`

Stringified dictionary containing maximum observed CPU and memory usage.

Example:

```python
{'cpus': 0.01190185546875, 'memory': 0.0059356689453125}
```

This should be parsed into:

```text
maximum_cpu_usage
maximum_memory_usage
```

`random_sample_usage`

Stringified dictionary containing randomly sampled CPU usage. Memory is often `None`.

Example:

```python
{'cpus': 0.0043487548828125, 'memory': None}
```

`assigned_memory`

Memory assigned to the instance. This is already available as a numeric column.

`page_cache_memory`

Memory used by the page cache for the instance.

`cycles_per_instruction`

Average CPU cycles per instruction. This can indicate CPU efficiency or workload behavior. It has substantial missingness.

`memory_accesses_per_instruction`

Average memory accesses per instruction. This can indicate memory intensity. It has substantial missingness.

`sample_rate`

Average number of samples collected per second.

`cpu_usage_distribution`

Stringified vector representing CPU usage distribution percentiles. Based on the Google trace schema, this corresponds to CPU usage percentiles such as minimum, 10th percentile, 20th percentile, through maximum.

Example:

```text
[0.00314331 0.00381088 0.00401306 0.00415039 ... 0.01194763]
```

`tail_cpu_usage_distribution`

Stringified vector representing high-end CPU usage percentiles, usually the tail percentiles such as 91st through 99th percentile.

Example:

```text
[0.00535583 0.00541687 0.00548553 ... 0.0113678]
```

These CPU distribution fields may be useful for detecting workload instability or resource spikes.

### Anonymized Identity Fields

`user`

Obfuscated user identifier.

`collection_name`

Obfuscated collection name.

`collection_logical_name`

Obfuscated logical collection name.

Because these values are anonymized, they should not be interpreted as readable text. They can be used as categorical features if needed, but high cardinality should be handled carefully.

## Missing Values

Missing values found in the raw dataset:

```text
cycles_per_instruction: 124,688
memory_accesses_per_instruction: 124,688
scheduler: 959
vertical_scaling: 959
resource_request: 774
```

Columns with no missing values include:

```text
event
failed
time
collection_id
instance_index
machine_id
average_usage
maximum_usage
random_sample_usage
assigned_memory
page_cache_memory
sample_rate
cpu_usage_distribution
tail_cpu_usage_distribution
cluster
```

## Modeling Considerations

For LSTM-based failure prediction, the raw CSV needs preprocessing before training.

Recommended preprocessing steps:

```text
1. Drop the Unnamed: 0 index column.
2. Parse stringified dictionary columns into numeric CPU and memory columns.
3. Parse CPU distribution vectors into separate percentile columns.
4. Handle missing values in cycles_per_instruction and memory_accesses_per_instruction.
5. Encode categorical fields such as event, scheduler, collection_type, scheduling_class, and cluster.
6. Sort data chronologically by time.
7. Build time-series sequences grouped by machine_id, collection_id, or instance identity.
8. Use failed as the target label for binary classification.
```

Potential useful feature groups:

```text
Resource request features:
- requested CPU
- requested memory

Usage features:
- average CPU usage
- average memory usage
- maximum CPU usage
- maximum memory usage
- assigned memory
- page cache memory

Scheduling features:
- scheduling class
- priority
- scheduler
- vertical scaling

Temporal features:
- time
- start_time
- end_time
- measurement duration

Machine and workload context:
- machine_id
- collection_id
- instance_index
- cluster
```

The dataset is suitable for a binary failure prediction problem because the `failed` column provides a direct label. However, because rows represent events and usage windows, the modeling design should avoid data leakage. In particular, features that directly reveal the event outcome should not be used when training a model intended to predict future failures.

## Data Leakage Warning

The `event` column should not be used as an input feature if `failed` is the target, because `failed` is derived from `event`.

Similarly, `instance_events_type` and `collections_events_type` may also encode the same event outcome. These should either be excluded or used very carefully depending on the prediction objective.

For future failure prediction, the model should use information available before the failure event occurs, such as prior resource usage, scheduling metadata, and recent workload history.
