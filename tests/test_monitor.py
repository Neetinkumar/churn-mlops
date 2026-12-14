import numpy as np
import pandas as pd

from src.monitor import check_drift

CFG = {"p_threshold": 0.001, "flag_rate_tolerance": 0.10}


def make_df(n, tenure_mean, contract_probs, seed):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "tenure": rng.normal(tenure_mean, 10, n),
            "Contract": rng.choice(["Month-to-month", "Two year"], n, p=contract_probs),
            "Churn": rng.integers(0, 2, n),
        }
    )


def with_flags(df, rate, seed=0):
    df = df.copy()
    df["will_churn"] = np.random.default_rng(seed).random(len(df)) < rate
    return df


def test_no_drift_on_same_distribution():
    ref = make_df(3000, 30, [0.5, 0.5], seed=1)
    cur = with_flags(make_df(500, 30, [0.5, 0.5], seed=2), 0.3)
    report = check_drift(ref, cur, CFG, ref_flag_rate=0.3)
    assert report["drifted_features"] == []
    assert not report["flag_rate_drift"]


def test_detects_shifted_features_and_flag_rate():
    ref = make_df(3000, 30, [0.5, 0.5], seed=1)
    cur = with_flags(make_df(500, 10, [0.95, 0.05], seed=2), 0.8)
    report = check_drift(ref, cur, CFG, ref_flag_rate=0.3)
    assert set(report["drifted_features"]) == {"tenure", "Contract"}
    assert report["flag_rate_drift"]
