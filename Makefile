.PHONY: install dev-install lint typecheck test train api hf-sync-dry-run data

install:
	python -m pip install --upgrade pip
	python -m pip install .

dev-install:
	python -m pip install --upgrade pip
	python -m pip install -e ".[dev]"

lint:
	ruff check .

typecheck:
	mypy src

test:
	pytest -v

data:
	python scripts/generate_data.py

train:
	python scripts/train_with_mlflow.py

api:
	uvicorn scripts.app:app --host 0.0.0.0 --port 8000

hf-sync-dry-run:
	python scripts/sync_to_hf.py --dry-run
