"""Train the churn model and log everything to MLflow.

Usage: python -m src.train
Reads  params.yaml and data/processed/telco_churn.csv
Writes models/model.joblib and metrics.json
MLflow settings come from environment variables (see .env).
"""
import json
from pathlib import Path

import joblib
import mlflow
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "Churn"


def build_pipeline(cfg: dict, X: pd.DataFrame) -> Pipeline:
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = X.select_dtypes(exclude="number").columns.tolist()
    preprocessor = ColumnTransformer(
        [
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ]
    )
    if cfg["model_type"] == "logreg":
        model = LogisticRegression(
            max_iter=1000, class_weight="balanced", **cfg["logreg"]
        )
    elif cfg["model_type"] == "random_forest":
        model = RandomForestClassifier(
            class_weight="balanced",  # handles the 73/27 class imbalance
            random_state=cfg["random_state"],
            n_jobs=-1,
            **cfg["random_forest"],
        )
    else:
        raise ValueError(f"Unknown model_type: {cfg['model_type']}")
    return Pipeline([("prep", preprocessor), ("model", model)])


def evaluate(pipe: Pipeline, X, y, threshold: float) -> dict:
    proba = pipe.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)
    return {
        "recall": recall_score(y, pred),
        "precision": precision_score(y, pred),
        "f1": f1_score(y, pred),
        "roc_auc": roc_auc_score(y, proba),
        "pr_auc": average_precision_score(y, proba),
    }


def load_split(cfg: dict):
    """Load the data and split it. Shared with tune_threshold.py so both use the SAME test set."""
    df = pd.read_csv(cfg["data"])
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    return df, *train_test_split(
        X,
        y,
        test_size=cfg["test_size"],
        random_state=cfg["random_state"],
        stratify=y,  # keep the churn ratio equal in both splits
    )


def main() -> None:
    cfg = yaml.safe_load(open("params.yaml"))["train"]
    df, X_train, X_test, y_train, y_test = load_split(cfg)
    pipe = build_pipeline(cfg, X_train)

    mlflow.set_experiment("churn")
    with mlflow.start_run():
        mlflow.log_params(
            {
                k: v
                for k, v in cfg.items()
                if k not in ("logreg", "random_forest", "data", "model_path", "metrics_path")
            }
        )
        model_params = cfg[cfg["model_type"]]
        mlflow.log_params({f"{cfg['model_type']}.{k}": v for k, v in model_params.items()})
        mlflow.log_param("data_rows", len(df))

        pipe.fit(X_train, y_train)
        metrics = evaluate(pipe, X_test, y_test, cfg["threshold"])
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(
            pipe,
            name="model",
            input_example=X_test.head(3),
            # MLflow saves models with skops, which refuses unknown types by default.
            # We trained this model ourselves, so trusting sklearn's tree type is safe.
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )

    Path(cfg["model_path"]).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, cfg["model_path"])
    rounded = {k: round(v, 4) for k, v in metrics.items()}
    with open(cfg["metrics_path"], "w") as f:
        json.dump(rounded, f, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
