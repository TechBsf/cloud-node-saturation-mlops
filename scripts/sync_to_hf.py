"""Publish the model repository and the static demo Space to the Hugging Face Hub.

The GitHub repository stays the source of truth:
- the model repo receives the source tree, the dataset, the trained artifact and
  ``hf_model_card.md`` as its ``README.md``;
- the Space receives the content of ``hf_space_static/``.

Usage:
    HF_TOKEN=... python scripts/sync_to_hf.py            # upload
    python scripts/sync_to_hf.py --dry-run               # list files only
"""

from __future__ import annotations

import argparse
import fnmatch
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_REPO = "TechBsf/cloud-node-saturation-mlops"
DEFAULT_SPACE_REPO = "TechBsf/cloud-node-saturation-mlops-demo"
REQUIRED_MODEL_FILES = ("model/model.joblib", "model/model_metadata.json", "hf_model_card.md")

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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-repo", default=os.getenv("HF_MODEL_REPO", DEFAULT_MODEL_REPO))
    parser.add_argument("--space-repo", default=os.getenv("HF_SPACE_REPO", DEFAULT_SPACE_REPO))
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
        print(f"[dry-run] {args.model_repo}: README.md <- hf_model_card.md")
        for name in files:
            print(f"[dry-run] {args.model_repo}: {name}")
        if not args.skip_space:
            for path in sorted((ROOT / "hf_space_static").rglob("*")):
                if path.is_file():
                    print(f"[dry-run] {args.space_repo}: {path.name}")
        return 0

    token = os.getenv("HF_TOKEN")
    if not token:
        print("HF_TOKEN is not set.", file=sys.stderr)
        return 1

    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi(token=token)
    operations = [
        CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(ROOT / "hf_model_card.md"))
    ]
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
        space_commit = api.upload_folder(
            repo_id=args.space_repo,
            repo_type="space",
            folder_path=str(ROOT / "hf_space_static"),
            commit_message=args.message,
        )
        print(f"Space updated: {space_commit.commit_url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
