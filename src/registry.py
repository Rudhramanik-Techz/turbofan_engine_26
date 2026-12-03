"""MLflow helpers: tracking setup, end-to-end pyfunc model, registry and Production alias."""
from __future__ import annotations

from pathlib import Path

import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient

from src.config import ROOT, path

PIP_REQUIREMENTS = ["pandas", "numpy>=2", "scikit-learn", "lightgbm", "joblib"]


def setup_mlflow(cfg: dict) -> MlflowClient:
    db = (ROOT / "artifacts" / "mlflow.db").as_posix()
    mlflow.set_tracking_uri(f"sqlite:///{db}")
    name = cfg["mlflow"]["experiment"]
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=(ROOT / "mlruns").as_uri())
    mlflow.set_experiment(name)
    return MlflowClient()


class RULPyfunc(mlflow.pyfunc.PythonModel):
    """Raw sensor rows in -> RUL, interval and anomaly state out (preprocess included)."""

    def load_context(self, context):
        from src.models import RULBundle
        self.bundle = RULBundle.load(context.artifacts["bundle"])

    def predict(self, context, model_input: pd.DataFrame, params=None):
        from src.preprocess import transform
        return self.bundle.predict(transform(model_input, self.bundle.prep))


def log_bundle(bundle_path: Path, cfg: dict, register: bool = True):
    """Log the bundle as a pyfunc model in the active run; optionally register it. Returns the version."""
    info = mlflow.pyfunc.log_model(
        name="model", python_model=RULPyfunc(), artifacts={"bundle": str(bundle_path)},
        code_paths=[str(ROOT / "src")], pip_requirements=PIP_REQUIREMENTS,
        registered_model_name=cfg["mlflow"]["model_name"] if register else None)
    return info.registered_model_version


def production_version(client: MlflowClient, cfg: dict):
    try:
        return client.get_model_version_by_alias(cfg["mlflow"]["model_name"], cfg["mlflow"]["production_alias"])
    except mlflow.exceptions.MlflowException:
        return None


def promote(client: MlflowClient, cfg: dict, version) -> None:
    client.set_registered_model_alias(cfg["mlflow"]["model_name"], cfg["mlflow"]["production_alias"], str(version))


def bundle_path(cfg: dict) -> Path:
    return path(cfg, "artifacts_dir") / "model_bundle.joblib"


def load_production_bundle(cfg: dict):
    """Return (bundle, version) for the model behind the Production alias.

    Falls back to the local artifacts/model_bundle.joblib if the registry has no Production model.
    """
    from src.models import RULBundle

    client = setup_mlflow(cfg)
    mv = production_version(client, cfg)
    if mv is None:
        return RULBundle.load(bundle_path(cfg)), "local"
    local = Path(mlflow.artifacts.download_artifacts(
        artifact_uri=f"models:/{cfg['mlflow']['model_name']}/{mv.version}"))
    # train.py logs model_bundle.joblib, retrain.py logs challenger_bundle.joblib
    found = sorted(local.rglob("*bundle.joblib"))
    if not found:
        raise FileNotFoundError(f"model version {mv.version} has no *bundle.joblib artifact")
    return RULBundle.load(found[0]), str(mv.version)
