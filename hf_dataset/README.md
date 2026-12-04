---
license: mit
pretty_name: Synthetic Cloud Node Telemetry
task_categories:
- tabular-regression
tags:
- synthetic
- cloud-infrastructure
- mlops
size_categories:
- 1K<n<10K
configs:
- config_name: default
  data_files:
  - split: train
    path: compute_capacity.csv
---

# Synthetic Cloud Node Telemetry

1,500 synthetic rows of cloud compute-node telemetry with a bounded
`saturation_risk_score` target. It trains the
[cloud-node-saturation-mlops](https://huggingface.co/TechBsf/cloud-node-saturation-mlops)
model; source and generation context live in the
[GitHub repository](https://github.com/TechBsf/cloud-node-saturation-mlops).

## Columns

| Column | Type | Range | Meaning |
|---|---|---:|---|
| `cpu_utilization_pct` | float | 0–100 | CPU utilization (%) |
| `memory_utilization_pct` | float | 0–100 | Memory utilization (%) |
| `request_rate_rps` | float | 0–10,000 | Requests per second |
| `p99_latency_ms` | float | 0–5,000 | P99 latency (ms) |
| `queue_depth` | int | 0–1,000 | Pending requests in queue |
| `uptime_hours` | int | 0–200,000 | Node uptime (hours) |
| `saturation_risk_score` | float | 0–1 | Target: saturation risk |

The file is published as a single `train` split. The model pipeline splits it
deterministically (70% train, 15% validation, 15% test, seed 42).

## Usage

```python
from datasets import load_dataset

ds = load_dataset("TechBsf/cloud-node-saturation-telemetry", split="train")
```

## Limitations

The data is synthetic. It illustrates an MLOps pipeline and does not describe
any real infrastructure; models trained on it should not drive operational
decisions.
