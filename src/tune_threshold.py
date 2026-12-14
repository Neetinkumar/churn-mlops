"""Choose the decision threshold using business costs.

Usage: python -m src.tune_threshold
For every threshold we compute the expected net benefit of the retention campaign:
  each flagged customer costs `offer_cost`;
  each flagged TRUE churner is saved with probability `offer_success_rate`,
  which avoids `churn_loss`.
"""
import joblib
import numpy as np
import yaml

from src.train import load_split


def main() -> None:
    params = yaml.safe_load(open("params.yaml"))
    cfg, biz = params["train"], params["threshold_tuning"]
    _, _, X_test, _, y_test = load_split(cfg)
    proba = joblib.load(cfg["model_path"]).predict_proba(X_test)[:, 1]
    gain = biz["offer_success_rate"] * biz["churn_loss"] - biz["offer_cost"]

    print(f"{'thr':>5} {'flagged':>8} {'recall':>7} {'precision':>9} {'net benefit $':>14}")
    best = (-np.inf, None)
    for thr in np.arange(0.1, 0.91, 0.05):
        flagged = proba >= thr
        tp = int((flagged & (y_test == 1)).sum())
        fp = int((flagged & (y_test == 0)).sum())
        recall = tp / (y_test == 1).sum()
        precision = tp / max(flagged.sum(), 1)
        net = tp * gain - fp * biz["offer_cost"]
        print(f"{thr:5.2f} {flagged.sum():8d} {recall:7.2f} {precision:9.2f} {net:14,.0f}")
        best = max(best, (net, round(float(thr), 2)))
    print(f"\nBest threshold: {best[1]}  (net benefit ${best[0]:,.0f} on the test set)")
    print(f"Current threshold in params.yaml: {cfg['threshold']}")


if __name__ == "__main__":
    main()
