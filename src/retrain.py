"""Retrain on old + new engines, compare with Production, then promote or reject.

    python -m src.retrain                    # FD001 + FD003 run-to-failure engines (new fault mode)
    python -m src.retrain --old-only         # retrain on FD001 only (expect: not better -> rejected)

Every retrain rebuilds the preprocessor, the models AND recalibrates the conformal q on the new
calibration engines, because the interval is only valid for the data it was calibrated on.

Promotion rule (config retrain.*): the challenger must
  1. have lower RMSE than Production on all validation engines combined,
  2. not be worse than Production by more than max_regression_rmse on any single subset,
  3. reach at least min_coverage interval coverage on the validation engines.
Otherwise Production is kept and the rejection is logged in MLflow.
"""
from __future__ import annotations

import argparse

import mlflow
import pandas as pd

from src.config import ROOT, load_config, path
from src.ingest import load_dataset
from src.models import LGBM_PARAMS, phm_score, rmse
from src.monitor import drift_report, write_status
from src.registry import bundle_path, load_production_bundle, log_bundle, promote, setup_mlflow
from src.train import build_bundle, evaluate


def _offset(df: pd.DataFrame, k: int) -> pd.DataFrame:
    return df.assign(unit=df["unit"] + k) if k else df


def load_subset(cfg: dict, subset: str):
    """(train, test, rul) for a subset, with unit IDs offset so subsets never collide."""
    if subset == cfg["dataset"]["subset"]:
        tr, te, rul = load_dataset(cfg)
        k = 0
    else:
        tr, te, rul = load_dataset(cfg, subset=subset, data_dir=ROOT / cfg["retrain"]["new_data_dir"])
        k = cfg["retrain"]["unit_offset"]
    return _offset(tr, k).assign(subset=subset), _offset(te, k), _offset(rul, k)


def validate(bundle, cfg: dict, subsets) -> tuple[dict, pd.DataFrame]:
    """Score a model on the last cycle of each validation test engine, per subset and overall."""
    frames, out = [], {}
    for s in subsets:
        _, te, rul = load_subset(cfg, s)
        m, df = evaluate(bundle, te, rul)
        out[f"{s}_rmse"], out[f"{s}_phm"], out[f"{s}_coverage"] = m["test_rmse"], m["test_phm"], m["test_coverage"]
        frames.append(df.assign(subset=s))
    allv = pd.concat(frames, ignore_index=True)
    out["all_rmse"] = rmse(allv.rul_true, allv.rul_pred)
    out["all_phm"] = phm_score(allv.rul_true, allv.rul_pred)
    out["all_coverage"] = float(allv.covered.mean())
    out["all_width_p50"] = float(allv.interval_width.median())
    return out, allv


def decide(chal: dict, prod: dict, cfg: dict, subsets) -> tuple[bool, list[str]]:
    r = cfg["retrain"]
    reasons = []
    if not chal["all_rmse"] < prod["all_rmse"]:
        reasons.append(f"overall RMSE not better ({chal['all_rmse']:.2f} vs Production {prod['all_rmse']:.2f})")
    for s in subsets:
        if chal[f"{s}_rmse"] > prod[f"{s}_rmse"] + r["max_regression_rmse"]:
            reasons.append(f"{s} RMSE regressed ({chal[f'{s}_rmse']:.2f} vs {prod[f'{s}_rmse']:.2f}, "
                           f"tolerance {r['max_regression_rmse']})")
    if chal["all_coverage"] < r["min_coverage"]:
        reasons.append(f"coverage {chal['all_coverage']:.0%} below {r['min_coverage']:.0%}")
    return not reasons, reasons


def run(cfg: dict, include_new: bool = True) -> dict:
    subsets_train = [cfg["dataset"]["subset"]] + ([cfg["retrain"]["new_data_subset"]] if include_new else [])
    subsets_val = cfg["retrain"]["validation"]

    prod_bundle, prod_version = load_production_bundle(cfg)
    train = pd.concat([load_subset(cfg, s)[0] for s in subsets_train], ignore_index=True)
    print(f"training challenger on {'+'.join(subsets_train)}: {train.unit.nunique()} engines, {len(train)} rows")
    chal_bundle, extra = build_bundle(train, cfg)
    chal_bundle.meta["train_subsets"] = subsets_train

    prod_m, _ = validate(prod_bundle, cfg, subsets_val)
    chal_m, chal_val = validate(chal_bundle, cfg, subsets_val)
    promote_it, reasons = decide(chal_m, prod_m, cfg, subsets_val)

    # save the challenger bundle under its own name; it replaces model_bundle.joblib only if promoted
    art = path(cfg, "artifacts_dir")
    chal_path = art / "challenger_bundle.joblib"
    chal_bundle.save(chal_path)
    comparison = pd.DataFrame({"production": prod_m, "challenger": chal_m})
    comparison.to_csv(art / "retrain_comparison.csv")

    client = setup_mlflow(cfg)
    with mlflow.start_run(run_name="retrain_" + "+".join(subsets_train)) as run:
        mlflow.log_params({f"lgbm_{k}": v for k, v in LGBM_PARAMS.items()})
        mlflow.log_params({"train_subsets": "+".join(subsets_train), "n_train_engines": train.unit.nunique(),
                           "validation_subsets": "+".join(subsets_val), "production_version": prod_version,
                           "rul_cap": cfg["target"]["rul_cap"], "alpha": cfg["conformal"]["alpha"]})
        mlflow.log_metrics({f"challenger_{k}": v for k, v in chal_m.items()})
        mlflow.log_metrics({f"production_{k}": v for k, v in prod_m.items()})
        mlflow.log_metrics({k: v for k, v in extra["info"].items() if isinstance(v, (int, float))})
        mlflow.log_artifact(str(art / "retrain_comparison.csv"))
        version = log_bundle(chal_path, cfg, register=True)
        decision = "promoted" if promote_it else "rejected"
        mlflow.set_tags({"decision": decision, "decision_reason": "; ".join(reasons) or "all criteria met"})
        run_id = run.info.run_id

    name = cfg["mlflow"]["model_name"]
    client.set_model_version_tag(name, version, "decision", decision)
    client.set_model_version_tag(name, version, "decision_reason", "; ".join(reasons) or "all criteria met")
    if promote_it:
        promote(client, cfg, version)
        chal_bundle.save(bundle_path(cfg))
        # new Production model -> new drift reference; re-check the incoming data the monitor flagged
        try:
            from src.monitor import stored_readings
            from src.store import Store
            raw = stored_readings(Store(path(cfg, "db_path")), cfg)
            rep = drift_report(chal_bundle, raw, cfg) if len(raw) else {"status": "ok", "stale": False,
                                                                           "reason": "no stored readings"}
        except Exception as e:  # never leave the system stale because the re-check failed
            rep = {"status": "unknown", "stale": False, "reason": f"re-check failed: {e}"}
        rep["reason"] = f"retrained, version {version} promoted; " + rep.get("reason", "")
        write_status(rep, cfg, str(version))

    return {"production_version": prod_version, "challenger_version": version, "decision": decision,
            "reasons": reasons, "comparison": comparison, "run_id": run_id}


def _report(res: dict) -> None:
    c = res["comparison"].copy()
    print("\n=== validation: last cycle of each test engine ===")
    print(c.round(3).to_string())
    print(f"\nProduction v{res['production_version']} vs challenger v{res['challenger_version']}: "
          f"{res['decision'].upper()}")
    for r in res["reasons"]:
        print(f"  - {r}")
    print(f"MLflow run {res['run_id']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--old-only", action="store_true", help="retrain without the new engines")
    a = ap.parse_args()
    _report(run(load_config(), include_new=not a.old_only))
