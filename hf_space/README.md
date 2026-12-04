---
title: Cloud Node Saturation Risk Demo
emoji: 📈
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 5.50.0
python_version: "3.10"
app_file: app.py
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

Enter cloud-node telemetry to get a saturation-risk score. The app downloads the
published model (`model/model.skops`) from the
[model repository](https://huggingface.co/TechBsf/cloud-node-saturation-mlops)
at start-up, so the demo always uses the same model as the Hub artifact.

The score is clipped to `[0, 1]`; it is not a calibrated probability. The model
was trained on synthetic data, so this demo is for exploration, not real
operational decisions.

For REST inference, use the
[Cloud Run API docs](https://node-saturation-api-fp6clzw5ga-od.a.run.app/docs).
Source code: [GitHub](https://github.com/TechBsf/cloud-node-saturation-mlops).
