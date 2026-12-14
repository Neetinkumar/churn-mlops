"""Check recent predictions for drift against the training data.

Usage: python -m src.monitor
Exit code 0 = no drift, 1 = drift detected (can trigger retraining), 2 = not enough data.

Checks:
  numeric features     -> Kolmogorov-Smirnov test (same distribution?)
  categorical features -> chi-square test on category counts
  flag rate (share predicted to churn) -> change vs. what the SAME model flags on the
      training data. (Not vs. the true churn rate: at our threshold the model flags
      more customers than actually churn, by design.)
"""
import json
import os
import sys

import joblib
import pandas as pd
import yaml
from scipy import stats

TARGET = "Churn"
META_COLUMNS = ["timestamp", "churn_probability", "will_churn"]


def numeric_drift(ref: pd.Series, cur: pd.Series) -> float:
    return stats.ks_2samp(ref, cur).pvalue


def categorical_drift(ref: pd.Series, cur: pd.Series) -> float:
    categories = sorted(set(ref) | set(cur))
    table = [
        [(ref == c).sum() for c in categories],
        [(cur == c).sum() for c in categories],
    ]
    # drop categories absent from both samples (would give zero expected counts)
    keep = [i for i in range(len(categories)) if table[0][i] + table[1][i] > 0]
    table = [[row[i] for i in keep] for row in table]
    return stats.chi2_contingency(table).pvalue


def check_drift(
    reference: pd.DataFrame, current: pd.DataFrame, cfg: dict, ref_flag_rate: float
) -> dict:
    features = [c for c in reference.columns if c != TARGET]
    results = []
    for col in features:
        if pd.api.types.is_numeric_dtype(reference[col]) and reference[col].nunique() > 2:
            p, test = numeric_drift(reference[col], current[col]), "ks"
        else:
            p, test = categorical_drift(reference[col], current[col]), "chi2"
        results.append({"feature": col, "test": test, "p_value": float(p),
                        "drift": bool(p < cfg["p_threshold"])})

    ref_rate = ref_flag_rate
    cur_rate = float(current["will_churn"].mean())
    rate_drift = abs(cur_rate - ref_rate) > cfg["flag_rate_tolerance"]
    return {
        "rows_checked": len(current),
        "features": results,
        "drifted_features": [r["feature"] for r in results if r["drift"]],
        "reference_flag_rate": round(ref_rate, 4),
        "current_flag_rate": round(cur_rate, 4),
        "flag_rate_drift": bool(rate_drift),
    }


def main() -> int:
    with open("params.yaml") as f:
        params = yaml.safe_load(f)
    cfg = params["monitor"]
    reference = pd.read_csv(cfg["reference_data"])
    try:
        current = pd.read_json(cfg["prediction_log"], lines=True)
    except (FileNotFoundError, ValueError):
        print(f"No predictions found in {cfg['prediction_log']}")
        return 2
    if len(current) < cfg["min_rows"]:
        print(f"Only {len(current)} predictions logged, need {cfg['min_rows']}. Skipping.")
        return 2

    train_cfg = params["train"]
    model = joblib.load(train_cfg["model_path"])
    ref_proba = model.predict_proba(reference.drop(columns=[TARGET]))[:, 1]
    ref_flag_rate = float((ref_proba >= train_cfg["threshold"]).mean())

    report = check_drift(reference, current.drop(columns=["timestamp"]), cfg, ref_flag_rate)

    print(f"Checked {report['rows_checked']} recent predictions against training data\n")
    print(f"{'feature':<20}{'test':<6}{'p-value':>12}  status")
    for r in sorted(report["features"], key=lambda r: r["p_value"]):
        print(f"{r['feature']:<20}{r['test']:<6}{r['p_value']:>12.4g}  "
              f"{'DRIFT' if r['drift'] else 'ok'}")
    print(f"\nShare flagged as churn: training data {report['reference_flag_rate']:.1%} -> "
          f"recent {report['current_flag_rate']:.1%}  "
          f"({'DRIFT' if report['flag_rate_drift'] else 'ok'})")

    drifted = bool(report["drifted_features"]) or report["flag_rate_drift"]
    print("\nRESULT:", "DRIFT DETECTED - investigate / consider retraining" if drifted
          else "no significant drift")
    with open("reports/drift_report.json", "w") as f:
        json.dump(report, f, indent=2)
    return 1 if drifted else 0


if __name__ == "__main__":
    os.makedirs("reports", exist_ok=True)
    sys.exit(main())
