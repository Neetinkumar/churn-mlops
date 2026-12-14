# Customer Churn: an end-to-end MLOps project

Predict which telecom customers will churn, and run the whole model lifecycle around it:
versioned data, tracked experiments, a model registry, an API, Docker, CI, monitoring and a
retraining loop.

Dataset: [Telco Customer Churn (Kaggle)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
· 7,043 customers · ~26.5% churn.

## The lifecycle

```
raw CSV ──► preprocess ──► train ──► register ──► API (Docker) ──► predictions log
 (DVC)   validate+clean   (MLflow)   champion        FastAPI             │
                                         ▲                                ▼
                                         └──── retrain ◄── drift check ◄──┘
```

| Stage | Tool | Where |
|---|---|---|
| Code | Git | DagsHub + GitHub |
| Data and pipeline versioning | DVC | DagsHub storage |
| Experiment tracking, model registry | MLflow | DagsHub |
| Data validation | pandera | `src/validate.py` |
| Serving | FastAPI, Docker | `src/api/`, `Dockerfile` |
| CI | GitHub Actions | `.github/workflows/ci.yml` |
| Monitoring | scipy (KS and chi-square tests) | `src/monitor.py` |

## Problem framing

- **Task:** binary classification, target `Churn`.
- **Metric:** accuracy is misleading (73% of customers stay). We track recall, precision, F1,
  ROC-AUC and PR-AUC.
- **Decision threshold: 0.3**, chosen with `src.tune_threshold` from business costs (a retention
  offer is cheap, a lost customer is expensive), so recall is favoured over precision.
  The cost numbers in `params.yaml` are **assumptions**; replace them with real ones.

## Setup

```bash
python3.12 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

Create `.env` (git-ignored) with your DagsHub credentials, then load it in each terminal:

```
MLFLOW_TRACKING_URI=https://dagshub.com/neetin/machinelearning.mlflow
MLFLOW_TRACKING_USERNAME=<your DagsHub username>
MLFLOW_TRACKING_PASSWORD=<your DagsHub token>
```
```bash
set -a; source .env; set +a
```

DVC credentials go in `.dvc/config.local` (also git-ignored):

```bash
dvc remote modify origin --local auth basic
dvc remote modify origin --local user <username>
dvc remote modify origin --local password <token>
dvc pull
```

## Run the pipeline

```bash
dvc repro                        # preprocess -> train (logs a run to MLflow)
python -m src.tune_threshold     # pick the threshold from business costs
python -m src.register_model     # register + promote to 'champion' if it passes the gate
dvc metrics show                 # latest metrics
dvc params diff && dvc metrics diff   # compare with the last commit
```

Settings live in `params.yaml`: `model_type` (`logreg` or `random_forest`), the split,
the threshold, cost assumptions, the promotion gate and monitoring thresholds.

**Promotion gate:** a new model becomes `champion` only if recall >= `min_recall` and its
`pr_auc` is at least the current champion's. Worse models are registered but not promoted.

## Serve the model

```bash
uvicorn src.api.main:app --reload          # then open http://127.0.0.1:8000/docs
```

`POST /predict` takes one customer and returns the churn probability and a yes/no flag at the
threshold. The service loads `models:/churn-model@champion` at startup and appends every
prediction to `logs/predictions.jsonl`.

### Docker

```bash
docker build -t churn-api .
docker run --rm -p 8000:8000 --env-file .env churn-api
```

The image holds code only. Credentials are passed at run time and the model is downloaded from the
registry at startup, so promoting a new champion needs no rebuild (restart the container).

## Monitoring and retraining

```bash
python -m src.simulate_traffic drift 500   # fake drifted traffic (or `normal`)
python -m src.monitor                      # exit 0 = ok, 1 = drift, 2 = not enough data
python -m src.retrain --dry-run            # monitor -> would retrain -> would register
python -m src.retrain                      # retrain only if drift is detected
python -m src.retrain --force              # retrain regardless
```

`monitor` compares recent predictions with the training data: a KS test for numeric features, a
chi-square test for categorical ones, and the share of customers flagged as churn (compared with
what the same model flags on the training data).

**Important limitation:** retraining on unchanged data reproduces the same model. In a real
deployment, new labelled data (customers whose churn outcome is now known) must be added to
`data/raw/` and versioned with `dvc add` *before* `dvc repro`, otherwise the loop has nothing new
to learn from. Drift also only covers *inputs*; true model quality needs those outcome labels.

## CI

On every push and pull request, GitHub Actions runs `ruff`, `pytest`, then builds the Docker
image. The tests use a fake model and fake data, so CI needs no secrets.

## Project layout

```
src/
  validate.py          data rules (pandera)
  preprocess.py        clean raw data
  train.py             train + log to MLflow
  tune_threshold.py    choose the threshold from costs
  register_model.py    registry + promotion gate
  api/main.py          FastAPI service
  monitor.py           drift detection
  simulate_traffic.py  fake traffic for testing the monitor
  retrain.py           the retraining loop
tests/                 pytest
params.yaml            all settings
dvc.yaml               pipeline definition (preprocess, train)
Dockerfile, requirements-api.txt
```

## Not done yet

- Continuous deployment (publishing the image and rolling out a new champion).
- A scheduled job that runs the monitor and retraining automatically.
- A held-out validation split for threshold tuning (currently tuned on the test set, so the
  reported benefit is slightly optimistic).
