"""The Hugging Face model card must stay consistent with the committed model manifest."""

import json
import re
from pathlib import Path

import pytest

from scripts.sync_to_hf import model_files, stale_model_files
from src.schema import FEATURES

ROOT = Path(__file__).resolve().parents[1]
CARD = (ROOT / "hf_model_card.md").read_text(encoding="utf-8")
METADATA = json.loads((ROOT / "model" / "model_metadata.json").read_text(encoding="utf-8"))


def _front_matter_metric(metric_type: str) -> float:
    match = re.search(rf"- type: {metric_type}\n\s+value: ([0-9.]+)", CARD)
    assert match, f"model-index metric {metric_type!r} missing from hf_model_card.md"
    return float(match.group(1))


@pytest.mark.parametrize(
    ("card_metric", "metadata_key"),
    [("rmse", "rmse"), ("mae", "mae"), ("r_squared", "r2")],
)
def test_model_index_matches_metadata(card_metric, metadata_key):
    expected = METADATA["test_metrics"][metadata_key]
    assert _front_matter_metric(card_metric) == pytest.approx(expected, abs=5e-5)


def test_card_names_selected_model_and_features():
    assert f"Selected model: `{METADATA['selected_model']}`" in CARD
    for feature in FEATURES:
        assert f"`{feature}`" in CARD


def test_sync_uploads_only_the_model_allowlist():
    files = model_files()
    assert "src/schema.py" in files
    assert all(name in {"LICENSE", "src/schema.py"} or name.startswith("model/") for name in files)
    assert not any(name.startswith((".github/", "iam/", "scripts/", "data/")) for name in files)


def test_sync_deletes_files_no_longer_published():
    existing = {"README.md", ".gitattributes", "model/model.skops", ".github/workflows/deploy.yml"}
    assert stale_model_files(existing, ["model/model.skops"]) == [".github/workflows/deploy.yml"]
