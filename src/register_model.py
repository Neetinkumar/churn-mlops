"""Register the latest trained model and promote it to 'champion' if it passes the gate.

Usage: python -m src.register_model
Gate: recall >= min_recall AND gate_metric >= current champion's (if one exists).
"""
import sys

import mlflow
import yaml
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException


def main() -> int:
    cfg = yaml.safe_load(open("params.yaml"))["register"]
    client = MlflowClient()

    exp = client.get_experiment_by_name("churn")
    runs = client.search_runs(
        [exp.experiment_id], order_by=["attributes.start_time DESC"], max_results=1
    )
    if not runs:
        print("No runs found in experiment 'churn'.")
        return 1
    run = runs[0]
    metrics = run.data.metrics
    print(f"Latest run {run.info.run_id}: {metrics}")

    if metrics["recall"] < cfg["min_recall"]:
        print(f"REJECTED: recall {metrics['recall']:.3f} < {cfg['min_recall']}")
        return 1

    try:
        champ = client.get_model_version_by_alias(cfg["model_name"], cfg["alias"])
        champ_score = client.get_run(champ.run_id).data.metrics[cfg["gate_metric"]]
    except MlflowException:
        champ, champ_score = None, float("-inf")

    if champ is not None and champ.run_id == run.info.run_id:
        print(f"This run is already the champion (version {champ.version}).")
        return 0

    # MLflow 3 stores models as "logged models" linked to the run (not under the run's artifacts)
    logged = [
        m
        for m in client.search_logged_models(experiment_ids=[exp.experiment_id])
        if m.source_run_id == run.info.run_id
    ]
    if not logged:
        print(f"No logged model found for run {run.info.run_id}.")
        return 1
    version = mlflow.register_model(f"models:/{logged[0].model_id}", cfg["model_name"])
    print(f"Registered {cfg['model_name']} version {version.version}")

    if metrics[cfg["gate_metric"]] >= champ_score:
        client.set_registered_model_alias(cfg["model_name"], cfg["alias"], version.version)
        print(f"PROMOTED version {version.version} to '{cfg['alias']}'")
    else:
        print(
            f"NOT promoted: {cfg['gate_metric']} {metrics[cfg['gate_metric']]:.4f} "
            f"< champion {champ_score:.4f} (version {champ.version})"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
