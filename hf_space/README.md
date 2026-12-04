---
title: Cloud Node Saturation Risk Demo
emoji: 📈
colorFrom: blue
colorTo: green
sdk: static
app_file: index.html
pinned: false
license: mit
models:
- TechBsf/cloud-node-saturation-mlops
datasets:
- TechBsf/cloud-node-saturation-telemetry
tags:
- mlops
- regression
- cloud-infrastructure
---

# Cloud Node Saturation Risk Demo

Enter cloud-node telemetry to get a saturation-risk score, a risk level and
each feature's contribution. The page runs in the browser from `model.json`,
which the GitHub sync workflow exports from the published
[model](https://huggingface.co/TechBsf/cloud-node-saturation-mlops) on every
release, so the demo always matches the Hub artifact.

The score is clipped to `[0, 1]`; it is not a calibrated probability. The model
was trained on synthetic data, so this demo is for exploration, not real
operational decisions.

For REST inference, use the
[Cloud Run API docs](https://node-saturation-api-fp6clzw5ga-od.a.run.app/docs).
Source code: [GitHub](https://github.com/TechBsf/cloud-node-saturation-mlops).
