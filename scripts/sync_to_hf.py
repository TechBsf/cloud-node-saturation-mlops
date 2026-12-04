"""Publish the model repository and the static demo Space to the Hugging Face Hub.

The GitHub repository stays the source of truth:
- the model repo receives the source tree, the dataset, the trained artifact and
  ``hf_model_card.md`` as its ``README.md``;
- the dataset repo receives ``data/compute_capacity.csv`` and ``hf_dataset/README.md``;
- the Space receives ``hf_space/`` plus ``model.json``, the linear model's parameters
  exported from ``model/model.joblib`` (a static page needs no compute quota).

Usage:
    HF_TOKEN=... python scripts/sync_to_hf.py            # upload
    python scripts/sync_to_hf.py --dry-run               # list files only
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_REPO = "TechBsf/cloud-node-saturation-mlops"
DEFAULT_SPACE_REPO = "TechBsf/cloud-node-saturation-mlops-demo"
DEFAULT_DATASET_REPO = "TechBsf/cloud-node-saturation-telemetry"
SPACE_DIR = "hf_space"
DATASET_FILES = {
    "README.md": "hf_dataset/README.md",
    "compute_capacity.csv": "data/compute_capacity.csv",
}
# Paths that used to exist in the model repo and must be removed from it.
STALE_MODEL_PATHS = ["hf_space_static/", ".gitignore"]
STALE_SPACE_FILES = ["app.py", "requirements.txt"]
REQUIRED_MODEL_FILES = (
    "model/model.joblib",
    "model/model.skops",
    "model/model_metadata.json",
    "hf_model_card.md",
)

# Files that never belong on the Hub (local state, secrets, build output).
MODEL_IGNORE = [
    ".git/*",
    ".venv/*",
    "venv/*",
    "mlruns/*",
    "mlartifacts/*",
    "**/__pycache__/*",
    "*.pyc",
    ".pytest_cache/*",
    ".mypy_cache/*",
    ".ruff_cache/*",
    ".coverage",
    "coverage.xml",
    "htmlcov/*",
    "*.egg-info/*",
    "build/*",
    "dist/*",
    ".env",
    ".gitignore",  # the Hub applies it on upload and would drop model/*.joblib|skops
    "README.md",  # replaced by hf_model_card.md
    "hf_model_card.md",
]


def _is_ignored(relative: str) -> bool:
    return any(fnmatch.fnmatch(relative, pattern) for pattern in MODEL_IGNORE)


def model_files() -> list[str]:
    """Files the model repo receives, relative to the repository root."""
    files = []
    for path in ROOT.rglob("*"):
        if path.is_file():
            relative = path.relative_to(ROOT).as_posix()
            if not _is_ignored(relative):
                files.append(relative)
    return sorted(files)


def export_space_model() -> dict[str, object]:
    """Parameters the static Space needs to reproduce the published model in the browser."""
    import joblib

    metadata = json.loads((ROOT / "model/model_metadata.json").read_text(encoding="utf-8"))
    model = joblib.load(ROOT / "model/model.joblib")
    exported: dict[str, object] = {
        "model_type": type(model).__name__,
        "features": metadata["features"],
        "test_metrics": metadata["test_metrics"],
        "source": "TechBsf/cloud-node-saturation-mlops model/model.joblib",
    }
    coef = getattr(model, "coef_", None)
    if coef is not None:
        exported["coefficients"] = [float(c) for c in coef]
        exported["intercept"] = float(model.intercept_)
    return exported


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-repo", default=os.getenv("HF_MODEL_REPO", DEFAULT_MODEL_REPO))
    parser.add_argument("--space-repo", default=os.getenv("HF_SPACE_REPO", DEFAULT_SPACE_REPO))
    parser.add_argument(
        "--dataset-repo", default=os.getenv("HF_DATASET_REPO", DEFAULT_DATASET_REPO)
    )
    parser.add_argument("--message", default="Sync from GitHub")
    parser.add_argument("--skip-space", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    missing = [name for name in REQUIRED_MODEL_FILES if not (ROOT / name).exists()]
    if missing:
        print(f"Missing required files: {missing}. Train the model first.", file=sys.stderr)
        return 1

    files = model_files()
    if args.dry_run:
        for target, source in DATASET_FILES.items():
            print(f"[dry-run] {args.dataset_repo}: {target} <- {source}")
        print(f"[dry-run] {args.model_repo}: README.md <- hf_model_card.md")
        for name in files:
            print(f"[dry-run] {args.model_repo}: {name}")
        if not args.skip_space:
            for path in sorted((ROOT / SPACE_DIR).rglob("*")):
                if path.is_file():
                    print(f"[dry-run] {args.space_repo}: {path.name}")
            model_type = export_space_model()["model_type"]
            print(f"[dry-run] {args.space_repo}: model.json <- {model_type}")
        return 0

    token = os.getenv("HF_TOKEN")
    if not token:
        print("HF_TOKEN is not set.", file=sys.stderr)
        return 1

    from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi

    api = HfApi(token=token)

    # Dataset first, so the model card and the Space can link to it.
    api.create_repo(args.dataset_repo, repo_type="dataset", exist_ok=True)
    dataset_commit = api.create_commit(
        repo_id=args.dataset_repo,
        repo_type="dataset",
        operations=[
            CommitOperationAdd(path_in_repo=target, path_or_fileobj=str(ROOT / source))
            for target, source in DATASET_FILES.items()
        ],
        commit_message=args.message,
    )
    print(f"Dataset repo updated: {dataset_commit.commit_url}")

    existing = set(api.list_repo_files(args.model_repo, repo_type="model"))
    operations: list[CommitOperationAdd | CommitOperationDelete] = [
        CommitOperationDelete(path_in_repo=path)
        for path in STALE_MODEL_PATHS
        if any(name.startswith(path) for name in existing)
    ]
    operations.append(
        CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(ROOT / "hf_model_card.md"))
    )
    operations += [
        CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(ROOT / name)) for name in files
    ]
    commit = api.create_commit(
        repo_id=args.model_repo,
        repo_type="model",
        operations=operations,
        commit_message=args.message,
    )
    print(f"Model repo updated: {commit.commit_url}")

    if not args.skip_space:
        space_files = [p for p in sorted((ROOT / SPACE_DIR).rglob("*")) if p.is_file()]
        existing_space = set(api.list_repo_files(args.space_repo, repo_type="space"))
        space_ops: list[CommitOperationAdd | CommitOperationDelete] = [
            CommitOperationDelete(path_in_repo=name)
            for name in STALE_SPACE_FILES
            if name in existing_space
        ]
        space_ops += [
            CommitOperationAdd(
                path_in_repo=p.relative_to(ROOT / SPACE_DIR).as_posix(), path_or_fileobj=str(p)
            )
            for p in space_files
        ]
        space_ops.append(
            CommitOperationAdd(
                path_in_repo="model.json",
                path_or_fileobj=json.dumps(export_space_model(), indent=2).encode("utf-8"),
            )
        )
        space_commit = api.create_commit(
            repo_id=args.space_repo,
            repo_type="space",
            operations=space_ops,
            commit_message=args.message,
        )
        print(f"Space updated: {space_commit.commit_url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
