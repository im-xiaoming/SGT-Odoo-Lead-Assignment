"""Train, evaluate, register, and promote only if it is safe to.

Run:  dvc repro     (or: python src/train.py ../lead_mlops/data/raw models/match.joblib metrics.json)
"""
import hashlib
import json
import sys
from pathlib import Path

import joblib
import mlflow
from mlflow.exceptions import MlflowException

from matching import P, evaluate, load, train_bundle

# Local tracking + model registry. Browse: mlflow ui --backend-store-uri sqlite:///mlflow.db
mlflow.set_tracking_uri("sqlite:///mlflow.db")
MODEL_NAME = "lead_assign"


def should_promote(new, live):
    """Decide if a new version may replace the live one.

    Args:
        new: Dict with log_loss_match, log_loss_skill and data_md5 of the new version.
        live: Same for the live version, or None if there is none.

    Returns:
        False if industry fit does not predict better than one global ranking (the paper: then it only adds
        noise), or if the live version did better on the same data. Scores on different data do not compare.
    """
    if new["log_loss_match"] >= new["log_loss_skill"]:
        return False
    return live is None or live["data_md5"] != new["data_md5"] or new["log_loss_match"] <= live["log_loss_match"]


def main(csv_dir, model_path, metrics_path):
    md5 = hashlib.md5((Path(csv_dir) / "crm_lead.csv").read_bytes()).hexdigest()
    df, teams = load(csv_dir)
    mlflow.set_experiment(MODEL_NAME)
    with mlflow.start_run() as run:
        mlflow.log_params({**P, "data_md5": md5})
        metrics = evaluate(csv_dir, df, teams)
        mlflow.log_metrics(metrics)
        Path(metrics_path).write_text(json.dumps(metrics, indent=2))
        print(json.dumps(metrics, indent=2))
        Path(model_path).parent.mkdir(exist_ok=True)
        joblib.dump(train_bundle(df, teams), model_path)
        mlflow.log_artifact(model_path, "model")

    # Plain artifact (not an MLflow model flavor), so register its folder directly.
    client = mlflow.MlflowClient()
    if not client.search_registered_models(f"name='{MODEL_NAME}'"):
        client.create_registered_model(MODEL_NAME)
    version = client.create_model_version(MODEL_NAME, f"{run.info.artifact_uri}/model", run.info.run_id).version
    try:
        d = mlflow.get_run(client.get_model_version_by_alias(MODEL_NAME, "production").run_id).data
        live = {**d.metrics, "data_md5": d.params.get("data_md5")}
    except MlflowException:  # no live model yet
        live = None
    promoted = should_promote({**metrics, "data_md5": md5}, live)
    if promoted:
        client.set_registered_model_alias(MODEL_NAME, "production", version)
    print(f"registered {MODEL_NAME} v{version} ({'now production' if promoted else 'not promoted'})")


if __name__ == "__main__":
    main(*sys.argv[1:4])
