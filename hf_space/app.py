"""Gradio demo: loads the published model from the Hugging Face Hub and scores telemetry."""

from __future__ import annotations

import os

import gradio as gr
import numpy as np
import skops.io as sio
from huggingface_hub import hf_hub_download

MODEL_REPO = os.getenv("MODEL_REPO", "TechBsf/cloud-node-saturation-mlops")
API_DOCS = "https://node-saturation-api-fp6clzw5ga-od.a.run.app/docs"

# (name, label, minimum, maximum, step, example value) — mirrors src/schema.py.
FEATURES = [
    ("cpu_utilization_pct", "CPU utilization (%)", 0, 100, 0.01, 57.48),
    ("memory_utilization_pct", "Memory utilization (%)", 0, 100, 0.01, 48.94),
    ("request_rate_rps", "Request rate (requests/s)", 0, 10_000, 0.01, 200.15),
    ("p99_latency_ms", "P99 latency (ms)", 0, 5_000, 0.01, 32.16),
    ("queue_depth", "Queue depth", 0, 1_000, 1, 4),
    ("uptime_hours", "Uptime (hours)", 0, 200_000, 1, 1602),
]

# Only these types may be loaded from the skops file; anything else is refused.
ALLOWED_TYPES = {
    "sklearn.linear_model._base.LinearRegression",
    "xgboost.sklearn.XGBRegressor",
    "builtins.bytes",
}


def load_model() -> object:
    path = hf_hub_download(MODEL_REPO, "model/model.skops")
    untrusted = sio.get_untrusted_types(file=path)
    unexpected = sorted(set(untrusted) - ALLOWED_TYPES)
    if unexpected:
        raise RuntimeError(f"Refusing to load unexpected types: {unexpected}")
    return sio.load(path, trusted=untrusted)


MODEL = load_model()


def risk_level(score: float) -> str:
    if score < 0.4:
        return "🟢 Low"
    if score < 0.7:
        return "🟠 Elevated"
    return "🔴 High"


def predict(*values: float) -> tuple[float, str, dict[str, float] | None]:
    x = np.array([values], dtype=float)
    score = float(np.clip(MODEL.predict(x)[0], 0.0, 1.0))  # type: ignore[attr-defined]

    contributions = None
    coef = getattr(MODEL, "coef_", None)
    if coef is not None:
        # Linear model: each feature's share of the raw score.
        contributions = {
            label: round(float(c * v), 4)
            for (_, label, *_), c, v in zip(FEATURES, coef, values, strict=True)
        }
    return round(score, 4), risk_level(score), contributions


with gr.Blocks(title="Cloud Node Saturation Risk") as demo:
    gr.Markdown(
        "# Cloud node saturation risk\n"
        "Scores node telemetry with the model published at "
        f"[{MODEL_REPO}](https://huggingface.co/{MODEL_REPO}) "
        f"(`{type(MODEL).__name__}`, loaded from `model.skops`). "
        f"Live REST API: [Cloud Run docs]({API_DOCS}).\n\n"
        "The score is clipped to [0, 1] and is **not a calibrated probability**; "
        "the model was trained on synthetic data."
    )
    with gr.Row():
        with gr.Column():
            inputs = [
                gr.Number(label=label, value=value, minimum=lo, maximum=hi, step=step)
                for _, label, lo, hi, step, value in FEATURES
            ]
            button = gr.Button("Predict", variant="primary")
        with gr.Column():
            score_out = gr.Number(label="Saturation risk score")
            level_out = gr.Textbox(label="Risk level")
            contrib_out = gr.JSON(label="Contribution of each feature (linear model)")

    gr.Examples(
        examples=[
            [57.48, 48.94, 200.15, 32.16, 4, 1602],
            [22.0, 35.0, 60.0, 18.0, 0, 300],
            [93.0, 88.0, 900.0, 140.0, 9, 2400],
        ],
        inputs=inputs,
    )
    button.click(predict, inputs=inputs, outputs=[score_out, level_out, contrib_out])

if __name__ == "__main__":
    demo.launch()
