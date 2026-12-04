"""The Gradio Space and the skops artifact must stay consistent with the API contract."""

import ast
from pathlib import Path

import joblib
import numpy as np
import pytest
import skops.io as sio

from src.schema import FEATURES, ComputeNodeTelemetry

ROOT = Path(__file__).resolve().parents[1]
SPACE_APP = ROOT / "hf_space" / "app.py"
MODEL_DIR = ROOT / "model"


def _space_constant(name: str) -> object:
    """Read a literal constant from the Space app without importing it (import hits the Hub)."""
    tree = ast.parse(SPACE_APP.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise AssertionError(f"{name} not found in {SPACE_APP}")


def test_space_features_match_api_contract():
    space_features = _space_constant("FEATURES")
    assert [row[0] for row in space_features] == FEATURES
    for name, _label, minimum, maximum, _step, example in space_features:
        bounds = {
            type(c).__name__: c
            for c in ComputeNodeTelemetry.model_fields[name].metadata
        }
        assert minimum == bounds["Ge"].ge
        assert maximum == bounds["Le"].le
        assert minimum <= example <= maximum


def test_skops_artifact_matches_joblib_and_space_allowlist():
    skops_path = MODEL_DIR / "model.skops"
    joblib_path = MODEL_DIR / "model.joblib"
    if not skops_path.exists() or not joblib_path.exists():
        pytest.skip("Train the model first (python scripts/train_with_mlflow.py)")

    untrusted = sio.get_untrusted_types(file=str(skops_path))
    assert set(untrusted) <= _space_constant("ALLOWED_TYPES")

    skops_model = sio.load(str(skops_path), trusted=untrusted)
    joblib_model = joblib.load(joblib_path)
    x = np.array([[57.48, 48.94, 200.15, 32.16, 4, 1602], [93.0, 88.0, 900.0, 140.0, 9, 2400]])
    np.testing.assert_allclose(skops_model.predict(x), joblib_model.predict(x))
