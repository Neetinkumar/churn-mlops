"""Clean the raw Telco churn data and add.

Usage: python -m src.preprocess
Reads  data/raw/telco_churn.csv
Writes data/processed/telco_churn.csv
"""
import sys
from pathlib import Path

import pandas as pd

from src.validate import validate_processed, validate_raw

RAW_PATH = Path("data/raw/telco_churn.csv")
PROCESSED_PATH = Path("data/processed/telco_churn.csv")


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Blank TotalCharges = new customer (tenure 0), not billed yet -> 0
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    # Target to 0/1
    df["Churn"] = (df["Churn"] == "Yes").astype(int)
    # Identifier, not a feature
    return df.drop(columns=["customerID"])


def main() -> None:
    raw = pd.read_csv(RAW_PATH)
    validate_raw(raw)
    processed = clean(raw)
    validate_processed(processed)
    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    processed.to_csv(PROCESSED_PATH, index=False)
    print(f"Wrote {PROCESSED_PATH} {processed.shape}")


if __name__ == "__main__":
    sys.exit(main())
