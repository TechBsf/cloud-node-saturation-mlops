"""The static Space and the published artifacts must stay consistent with the model and API."""

import re
from pathlib import Path

import joblib
import numpy as np
import pytest
import skops.io as sio

from scripts.sync_to_hf import export_space_model, model_files
from src.schema import FEATURES, ComputeNodeTelemetry

ROOT = Path(__file__).resolve().parents[1]
SPACE_PAGE = (ROOT / "hf_space" / "index.html").read_text(encoding="utf-8")
MODEL_DIR = ROOT / "model"
SAMPLES = np.array([[57.48, 48.94, 200.15, 32.16, 4, 1602], [93.0, 88.0, 900.0, 140.0, 9, 2400]])


def _require_model() -> None:
    if not (MODEL_DIR / "model.joblib").exists() or not (MODEL_DIR / "model.skops").exists():
        pytest.skip("Train the model first (python scripts/train_with_mlflow.py)")


def test_space_inputs_match_api_contract():
    inputs = re.findall(r'<input name="(\w+)"[^>]*min="([\d.]+)" max="([\d.]+)"', SPACE_PAGE)
    assert [name for name, _, _ in inputs] == FEATURES
    for name, minimum, maximum in inputs:
        bounds = {type(c).__name__: c for c in ComputeNodeTelemetry.model_fields[name].metadata}
        assert float(minimum) == bounds["Ge"].ge
        assert float(maximum) == bounds["Le"].le


def test_exported_space_model_reproduces_predictions():
    _require_model()
    exported = export_space_model()
    model = joblib.load(MODEL_DIR / "model.joblib")
    assert exported["features"] == FEATURES
    if "coefficients" not in exported:
        pytest.skip("Selected model is not linear; the Space points to the API instead")
    coef = np.array(exported["coefficients"])
    browser_scores = SAMPLES @ coef + exported["intercept"]
    np.testing.assert_allclose(browser_scores, model.predict(SAMPLES), rtol=1e-9)


def test_skops_artifact_matches_joblib():
    _require_model()
    path = str(MODEL_DIR / "model.skops")
    skops_model = sio.load(path, trusted=sio.get_untrusted_types(file=path))
    joblib_model = joblib.load(MODEL_DIR / "model.joblib")
    np.testing.assert_allclose(skops_model.predict(SAMPLES), joblib_model.predict(SAMPLES))


def test_gitignore_is_not_uploaded():
    # The Hub applies an uploaded .gitignore and would silently drop the model binaries.
    assert ".gitignore" not in model_files()
