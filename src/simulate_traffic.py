"""Create fake production traffic so you can test the monitor.

Usage: python -m src.simulate_traffic normal|drift [n_rows]
Writes to logs/predictions.jsonl using the real model and the API's own log format.
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

from src.api.main import log_prediction

LOG = Path("logs/predictions.jsonl")


def make_drift(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """A new marketing campaign brings in many new, month-to-month, fiber-optic customers."""
    df = df.copy()
    df["tenure"] = (df["tenure"] * 0.3).round().astype(int)
    df["MonthlyCharges"] = df["MonthlyCharges"] + 25
    df["TotalCharges"] = df["tenure"] * df["MonthlyCharges"]
    df["Contract"] = np.where(rng.random(len(df)) < 0.85, "Month-to-month", df["Contract"])
    fiber = rng.random(len(df)) < 0.7
    df["InternetService"] = np.where(fiber, "Fiber optic", df["InternetService"])
    return df


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "normal"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 500
    with open("params.yaml") as f:
        params = yaml.safe_load(f)
    rng = np.random.default_rng(0)
    rows = pd.read_csv(params["train"]["data"]).drop(columns=["Churn"]).sample(
        n, random_state=1 if mode == "normal" else 2
    )
    if mode == "drift":
        rows = make_drift(rows, rng)
    model = joblib.load(params["train"]["model_path"])
    proba = model.predict_proba(rows)[:, 1]
    LOG.unlink(missing_ok=True)
    threshold = params["train"]["threshold"]
    for (_, row), p in zip(rows.iterrows(), proba):
        log_prediction(row.to_dict(), round(float(p), 4), bool(p >= threshold), LOG)
    print(f"Wrote {n} {mode} predictions to {LOG}")


if __name__ == "__main__":
    main()
