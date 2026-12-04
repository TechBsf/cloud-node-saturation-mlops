# Cloud Node Saturation MLOps

[![MLOps CI](https://github.com/TechBsf/cloud-node-saturation-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/TechBsf/cloud-node-saturation-mlops/actions/workflows/ci.yml)
[![Python 3.10 | 3.11 | 3.12](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-TechBsf%2Fcloud--node--saturation--mlops-yellow)](https://huggingface.co/TechBsf/cloud-node-saturation-mlops)
[![Hugging Face Space](https://img.shields.io/badge/%F0%9F%A4%97%20Space-demo-orange)](https://huggingface.co/spaces/TechBsf/cloud-node-saturation-mlops-demo)

End-to-end MLOps pipeline for predicting cloud node saturation risk (`saturation_risk_score`) from infrastructure telemetry (CPU utilization, memory utilization, request rate, P99 latency, queue depth, uptime). The project compares a `LinearRegression` baseline against an `XGBRegressor` candidate, applies a model promotion gate (RMSE improvement ≥ 1%), and exposes a real-time inference API via FastAPI.

[Live API](https://node-saturation-api-fp6clzw5ga-od.a.run.app/docs) · [Hugging Face demo](https://huggingface.co/spaces/TechBsf/cloud-node-saturation-mlops-demo) · [Model card](https://huggingface.co/TechBsf/cloud-node-saturation-mlops) · [Dataset](https://huggingface.co/datasets/TechBsf/cloud-node-saturation-telemetry) · [CI status](https://github.com/TechBsf/cloud-node-saturation-mlops/actions)

Designed for reproducibility, train/serve anti-skew, and cloud-aware deployment (SageMaker / ECS Fargate / Cloud Run).

---

## Project Scope & Status

| Item | Detail |
|------|--------|
| **Maturity** | Functional prototype (version 0.2.0), local training validated, unit tests passing, public Cloud Run API |
| **Dataset** | Synthetic CSV with 1,500 rows, committed in `data/` and published as the [Hugging Face dataset](https://huggingface.co/datasets/TechBsf/cloud-node-saturation-telemetry) |
| **Selected model** | `LinearRegression` (XGBoost rejected by the gate: RMSE improvement < 1%) |
| **Model artifacts** | `model/model.joblib` (API) and `model/model.skops` (pickle-free) are excluded from Git, rebuilt by CI and published to the Hugging Face model repository |
| **Cloud deployment** | FastAPI is deployed publicly on Cloud Run (`europe-west9`, scales to zero, maximum one instance); the GCP deployment is manual |
| **Known constraints** | AWS ECR/ECS deployment is blocked by an organization SCP; the public GCP demo may incur usage-based charges beyond free quotas |
| **MLflow tracking** | Optional, local storage by default; no remote server configured |

---

## Architecture

### 1. Training and model selection

```mermaid
flowchart TD
    subgraph Data["Data"]
        CSV[("Synthetic CSV")] --> VALIDATE["Validate"]
        VALIDATE -->|Valid| SPLIT["Split 70/15/15\nseed 42"]
        VALIDATE -->|Invalid| STOP["Stop"]
    end

    subgraph Train["Training & gate"]
    SPLIT --> TRAIN["Train 70%"]
    SPLIT --> VAL["Validation 15%"]
    SPLIT --> TEST["Test 15%"]
    TRAIN & VAL --> MODELS["LinearRegression\nvs XGBRegressor"]
    MODELS --> CV["5-fold CV"]
    CV --> GATE{"RMSE\nimprovement ≥ 1%?"}
    GATE -->|Yes| XGB["XGBRegressor"]
    GATE -->|No| LINEAR["LinearRegression"]
    end

    XGB & LINEAR --> METRICS["Test metrics"]
    METRICS --> ARTIFACT["model.joblib\n+ metadata"]
    ARTIFACT --> MLFLOW["MLflow run"]

    classDef data fill:#DBEAFE,stroke:#2563EB,color:#1E3A5F
    classDef process fill:#DCFCE7,stroke:#16A34A,color:#14532D
    classDef decision fill:#FEF3C7,stroke:#D97706,color:#78350F
    classDef output fill:#F3E8FF,stroke:#9333EA,color:#581C87
    classDef error fill:#FEE2E2,stroke:#DC2626,color:#7F1D1D

    class CSV,SPLIT,TRAIN,VAL,TEST data
    class VALIDATE,MODELS,CV,METRICS,MLFLOW process
    class GATE decision
    class XGB,LINEAR,ARTIFACT output
    class STOP error
```

### 2. Real-time inference

```mermaid
sequenceDiagram
    autonumber
    participant Client as API Client
    participant API as FastAPI
    participant Contract as Pydantic Contract
    participant Formatter as Feature Formatter
    participant Model as Selected Model
    participant Observability as Metrics & Drift

    Client->>API: POST /predict
    API->>Contract: Validate fields & bounds
    alt Invalid request
        Contract-->>API: Validation error
        API-->>Client: HTTP 422
    else Valid request
        Contract->>Formatter: Convert telemetry
        Formatter->>Formatter: Canonical 6-feature order
        Formatter->>Model: Predict (1 row)
        Model-->>API: Raw saturation score
        API->>API: Clip score to [0, 1]
        API->>Observability: Update metrics & drift
        API-->>Client: HTTP 200 + score
    end
```

### 3. CI/CD

```mermaid
flowchart LR
    %% CI/CD Pipeline
    subgraph CI["GitHub Actions CI"]
        PR["Push / Pull Request"] --> DEPS["Install pinned\ndependencies"]
        DEPS --> QUALITY["Ruff + mypy\nquality gates"]
        QUALITY --> TRAIN["Train & evaluate\nmodel"]
        TRAIN --> TEST["Pytest suite\n38 tests"]
        TEST --> GATE{"All checks\npassed?"}
    end

    %% Gate
    GATE -->|"No"| STOP["Pipeline stopped"]
    GATE -->|"Yes"| CI_BUILD["Build Docker image"]
    CI_BUILD --> CI_SMOKE["Smoke test:\n/ready + /predict"]
    CI_SMOKE --> CI_UPLOAD["Upload model\nartifact"]

    %% CD Deployment
    subgraph CD["Cloud deployment"]
        CI_UPLOAD --> ENABLED{"DEPLOY_ENABLED\n= true?"}
        ENABLED -->|"No"| DISABLED["AWS deployment\ndisabled"]
        ENABLED -->|"Yes"| OIDC["GitHub OIDC\ncredentials"]
        OIDC --> ECR["Build & push to\nAmazon ECR"]
        ECR --> ECS["Deploy to\nECS Fargate"]
        MANUAL["Manual gcloud run deploy\n--source ."] --> CLOUD_RUN["Cloud Run\nmin 0 / max 1"]
    end

    classDef source fill:#DBEAFE,stroke:#2563EB,color:#1E3A5F
    classDef check fill:#FEF3C7,stroke:#D97706,color:#78350F
    classDef good fill:#DCFCE7,stroke:#16A34A,color:#14532D
    classDef stop fill:#FEE2E2,stroke:#DC2626,color:#7F1D1D
    classDef cloud fill:#E0F2FE,stroke:#0284C7,color:#0C4A6E

    class PR,DEPS,QUALITY,TRAIN,TEST source
    class GATE,CI_BUILD,CI_SMOKE,CI_UPLOAD,ENABLED check
    class STOP stop
    class OIDC,ECR,ECS,MANUAL,CLOUD_RUN cloud
    class DISABLED stop
```

---

### Key Components

| Component | File | Role |
|-----------|------|------|
| Feature contract | `src/schema.py` | Ordered list of 6 features + Pydantic schema with bounds (single source of truth for anti-skew) |
| Data loading & validation | `src/data/processing.py` | CSV reading (comma or semicolon separator), validation of missing values, numeric types, finite values, target in `[0, 1]` |
| Deterministic split | `src/data/splitting.py` | 70% train / 15% validation / 15% test, `random_state=42` |
| Evaluation & cross-validation | `src/models/evaluation.py` | RMSE, MAE, R²; 5-fold CV |
| Model selection | `src/models/model_selection.py` | Gate: candidate replaces baseline if RMSE improves by at least 1% |
| Drift detection | `src/models/drift.py` | Z-score vs reference statistics, threshold 3.0 |
| Inference preparation | `src/models/inference.py` | Converts Pydantic model to numpy array, feature order guaranteed |
| Serving API | `scripts/app.py` | FastAPI: `/health`, `/ready`, `/predict`, `/metrics`, `/drift` |
| Training + MLflow | `scripts/train_with_mlflow.py` | Baseline vs candidate, gate, model save, manifest, optional MLflow logging |
| Offline benchmark | `scripts/compute_baselines.py` | Comparison of DummyRegressor / LinearRegression / selected model |
| SageMaker Pipeline | `scripts/create_pipeline.py` | SageMaker pipeline (SKLearn estimator) |
| SageMaker Job | `scripts/run_training_job.py` | Standalone SageMaker training job |
| SageMaker XGBoost | `scripts/run_train_deploy.py` | Training + endpoint deployment with built-in XGBoost |

---

## What This Project Demonstrates

- **Data contracts:** one canonical feature order shared between training and inference.
- **Data validation:** missing values, non-numeric values, infinite values and
  out-of-range targets fail before training.
- **Reproducible evaluation:** deterministic `70/15/15` split, seed `42`,
  5-fold cross-validation and a held-out test set.
- **Model promotion:** cross-validation metrics decide whether XGBoost replaces
  the linear baseline.
- **Artifact traceability:** the model manifest records the dataset hash, split,
  selected model, reference statistics and test metrics.
- **Serving:** FastAPI exposes liveness, readiness, prediction, operational
  metrics and a lightweight rolling drift report.
- **Delivery:** GitHub Actions runs CI and builds Docker. The AWS ECS workflow is
  gated and disabled; the public Cloud Run service was deployed manually.
- **Cloud portability:** SageMaker training and deployment alternatives are
  included. Google Cloud deployment is not automatically triggered by GitHub.

---

## Model and Evaluation

The test set is held out from training and from the candidate-selection gate.
The final test metrics below describe the model selected by cross-validation.

| Model | Hold-out validation RMSE | Hold-out validation R² | Test RMSE | Test R² |
|---|---:|---:|---:|---:|
| LinearRegression | 0.0291 | 0.8968 | 0.0304 | 0.8737 |
| XGBRegressor | 0.0290 | 0.8976 | — | — |

The 5-fold gate uses cross-validation on train plus validation data:

| Model | Mean CV RMSE |
|---|---:|
| LinearRegression | 0.029277 |
| XGBRegressor | 0.030894 |

XGBoost does not improve cross-validation RMSE by at least `1%`, so the
promotion gate rejects it and deployable artifacts contain
`LinearRegression`.

The complete pytest suite has 38 passing tests.

The machine-readable outcome is stored in
[`model/model_metadata.json`](model/model_metadata.json).

---

## API

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Process liveness |
| `GET` | `/ready` | Model readiness |
| `GET` | `/metrics` | Prediction count, errors and latency |
| `GET` | `/drift` | Rolling Z-score report by feature |
| `POST` | `/predict` | Saturation-risk inference |

### Predict with a telemetry object

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "cpu_utilization_pct": 57.48,
    "memory_utilization_pct": 48.94,
    "request_rate_rps": 200.15,
    "p99_latency_ms": 32.16,
    "queue_depth": 4,
    "uptime_hours": 1602
  }'
```

The response is bounded to the contract range:

```json
{"saturation_risk_score": 0.35}
```

The API also accepts a `{"features": [...]}` vector when the canonical six
feature values are supplied in the order documented by
[`src/schema.py`](src/schema.py).

### Public demo

The live FastAPI service runs on [Google Cloud Run](https://node-saturation-api-fp6clzw5ga-od.a.run.app).
Try the interactive API at [`/docs`](https://node-saturation-api-fp6clzw5ga-od.a.run.app/docs)
or check readiness at [`/ready`](https://node-saturation-api-fp6clzw5ga-od.a.run.app/ready).
The service scales to zero when idle, so the first request can take longer to start.
Cloud Run deployment is manual (not part of GitHub Actions); runtime and artifact
storage can incur charges beyond the free quotas. See [Cloud Run pricing](https://cloud.google.com/run/pricing)
and [Artifact Registry pricing](https://cloud.google.com/artifact-registry/pricing).

Try the trained model in the [public Hugging Face demo](https://huggingface.co/spaces/TechBsf/cloud-node-saturation-mlops-demo).
Enter the six telemetry values to get a saturation-risk score, a risk level and
each feature's contribution. The static page computes the score in the browser
from `model.json`, which the sync workflow exports from the published
`model.joblib`, so the demo always matches the Hub artifact (and needs no Space
compute quota). The
model files and full FastAPI source remain available in the [Hugging Face model repository](https://huggingface.co/TechBsf/cloud-node-saturation-mlops).

---

## Repository Structure

```text
.github/workflows/       CI and gated AWS ECS deployment workflow
hf_space/                Static demo Space (model.json is generated at sync time)
hf_dataset/              Hugging Face dataset card
hf_model_card.md         Hugging Face model card source (README of the model repo)
.gcloudignore            Cloud Run source upload exclusions
src/
  data/                  CSV loading, validation and deterministic splits
  models/                Metrics, model gate, inference and drift monitoring
  schema.py              Canonical feature and target contract
scripts/
  app.py                 FastAPI application
  train_with_mlflow.py   Baseline/candidate training and model selection
  run_training_job.py    SageMaker SKLearn training job
  create_pipeline.py     SageMaker pipeline
  run_train_deploy.py    Built-in SageMaker XGBoost example
tests/                   Unit, contract, model and API tests
data/                    Synthetic telemetry dataset
model/                   Generated model (.joblib, .skops) and metadata; binaries are not committed
iam/                     SageMaker role and trust policy examples
docs/                    Architecture documentation
Dockerfile               API container
pyproject.toml           Package metadata and tool configuration
```

---

## Quickstart

### 1. Create an environment

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS/Linux
# source .venv/bin/activate

python -m pip install --upgrade pip
pip install -e ".[dev]"
```

### 2. Train and select the model

```bash
python scripts/train_with_mlflow.py
```

This creates `model/model.joblib`, `model/model.skops` and `model/model_metadata.json`.

Optional MLflow server/tracking URI:

```bash
# Windows PowerShell
$env:MLFLOW_TRACKING_URI="file:///C:/path/to/mlruns"

# macOS/Linux
# export MLFLOW_TRACKING_URI=file:///path/to/mlruns
```

The application does not load `.env` files automatically. Export AWS variables
for the SageMaker scripts or configure them in GitHub Actions/Secrets.

### 3. Run the API

```bash
uvicorn scripts.app:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000/docs` for the interactive OpenAPI interface.

### 4. Test and validate

```bash
pytest -v
ruff check .
mypy src
```

The Docker smoke test is equivalent to:

```bash
docker build -t cloud-node-saturation-mlops .
docker run --rm -p 8000:8000 cloud-node-saturation-mlops
curl -f http://localhost:8000/ready
```

---

## CI/CD

The CI workflow:

1. Checks out the repository.
2. Installs locked direct package versions.
3. Runs Ruff.
4. Runs mypy on application source.
5. Retrains and creates the model artifact.
6. Runs pytest.
7. Builds the Docker image.
8. Performs an API readiness and prediction smoke test.

The AWS ECS workflow is triggered after CI on `main` or manually. It is guarded
by `DEPLOY_ENABLED=true`; credentials use GitHub OIDC with an external
`DEPLOY_ROLE_ARN`. The repository variable is currently `false`, and AWS
deployment is blocked by the target account's organization SCP.

The `Sync to Hugging Face` workflow runs after CI succeeds on `main`. It
downloads the CI model artifact and publishes the dataset repository, the model
repository (with `hf_model_card.md` as its README) and the static demo Space through
`scripts/sync_to_hf.py`. It requires a `HF_TOKEN` repository secret with write
access and is skipped when the secret is missing. Preview the upload locally
with `python scripts/sync_to_hf.py --dry-run`.

The live Google Cloud Run service was deployed manually with
`gcloud run deploy --source .`; pushing to GitHub does not redeploy it.
Cloud Run infrastructure is not created by this repository.

---

## Technical Decisions

- `70/15/15` keeps a reproducible test set separate from model selection.
- Random seed `42` makes splits and estimators repeatable.
- Cross-validation prevents the selected model from depending on one validation
  split alone.
- The candidate must improve mean CV RMSE by at least `1%` to be promoted.
- Pydantic validates API inputs; the schema also prevents train/serve feature skew.
- The model binary is excluded from Git and transferred through the CI artifact
  flow.
- MLflow is optional, so training remains usable with or without an external
  tracking server.
- `/drift` is a demonstrative Z-score calculation, not a replacement for an
  external monitoring and alerting platform.

---

## Known Limitations

- The dataset is synthetic and small, so observed metrics demonstrate the
  pipeline rather than real production performance.
- Drift samples are held in memory and are limited to 1,000 observations per
  process. They are reset after a restart.
- MLflow is optional and may use local storage unless a tracking server is configured.
- Docker Desktop was unavailable during local validation.
- AWS resources and credentials were not provisioned or deployed during local development.
- The ECS workflow is disabled unless the target AWS account and SCP allow ECR/ECS.
- No external monitoring alert, DVC data registry or persistent model registry is configured.


