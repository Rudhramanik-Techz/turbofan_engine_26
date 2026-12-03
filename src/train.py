"""Train, calibrate, evaluate and log to MLflow.

    python -m src.train                 # train on FD001, evaluate on test, register in MLflow
    python -m src.train --no-register   # same, but don't register a model version

Split: training engines are divided by engine ID into a fit set (~80) and a calibration
set (~20). The calibration engines are never seen by the RUL model, the sigma model,
the scaler or the anomaly covariance; they only set the conformal q and the anomaly threshold.
"""
from __future__ import annotations

import argparse
import json

import mlflow
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import load_config, path
from src.ingest import load_dataset
from src.models import (LGBM_PARAMS, AnomalyDetector, RULBundle, conformal_quantile, make_rul_model,
                        make_sigma_model, phm_score, rmse, sigma_inputs)
from src.preprocess import (add_rul_target, fit_preprocessor, latest_rows, save_preprocessor,
                            transform)
from src.registry import bundle_path, log_bundle, production_version, promote, setup_mlflow


def split_engines(units, cal_fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    units = np.sort(np.unique(units))
    n_cal = max(1, int(round(cal_fraction * len(units))))
    cal = np.sort(np.random.default_rng(seed).choice(units, size=n_cal, replace=False))
    return np.setdiff1d(units, cal), cal


def _cumcount(units: pd.Series) -> pd.Series:
    return units.groupby(units.to_numpy(), sort=False).cumcount()


# ---------------------------------------------------------------- build
def build_bundle(train: pd.DataFrame, cfg: dict) -> tuple[RULBundle, dict]:
    seed, cap, fc_cfg = cfg["seed"], cfg["target"]["rul_cap"], cfg["conformal"]
    fit_units, cal_units = split_engines(train["unit"], cfg["split"]["calibration_fraction"], seed)
    tr, cal = train[train.unit.isin(fit_units)], train[train.unit.isin(cal_units)]

    # 1. preprocessing fitted on fit engines only
    prep = fit_preprocessor(tr, cfg)
    fc = prep.feature_cols
    f_tr, f_cal = transform(tr, prep), transform(cal, prep)
    y_tr, y_cal = add_rul_target(f_tr, cap).to_numpy(), add_rul_target(f_cal, cap).to_numpy()
    # interval target: actual remaining life, clipped at interval_cap (see pipeline.yaml)
    icap = fc_cfg["interval_cap"]
    yi_tr, yi_cal = add_rul_target(f_tr, icap).to_numpy(), add_rul_target(f_cal, icap).to_numpy()

    # 2. RUL model
    rul_model = make_rul_model(seed).fit(f_tr[fc], y_tr)

    # 3. sigma model on out-of-fold residuals (grouped by engine so it sees honest errors)
    oof = np.zeros(len(f_tr))
    for k, (a, b) in enumerate(GroupKFold(n_splits=fc_cfg["sigma_folds"]).split(f_tr, groups=f_tr["unit"])):
        m = make_rul_model(seed + k).fit(f_tr.iloc[a][fc], y_tr[a])
        oof[b] = np.clip(m.predict(f_tr.iloc[b][fc]), 0, cap)
    sigma_model = make_sigma_model(seed).fit(sigma_inputs(f_tr, fc, oof), np.abs(yi_tr - oof))

    # 4. anomaly detector: covariance from fit engines, threshold from calibration engines
    a_cfg = cfg["anomaly"]
    anomaly = AnomalyDetector(prep.signal_cols, a_cfg["baseline_cycles"], a_cfg["smooth_window"],
                              a_cfg["persist_k"], a_cfg["persist_n"], a_cfg["threshold_quantile"]).fit(f_tr)
    healthy_cal = (y_cal >= cap) & (_cumcount(f_cal["unit"]).to_numpy() >= a_cfg["baseline_cycles"])
    anomaly.set_threshold(f_cal, healthy_cal)

    bundle = RULBundle(prep, rul_model, sigma_model, anomaly, q=np.nan,
                       sigma_floor=fc_cfg["sigma_floor"], rul_cap=cap, alpha=fc_cfg["alpha"],
                       meta={"fit_units": fit_units.tolist(), "cal_units": cal_units.tolist()},
                       drift_ref=anomaly.deviation_frame(f_tr))
    subset_of = (train.groupby("unit")["subset"].first() if "subset" in train.columns
                 else pd.Series(cfg["dataset"]["subset"], index=fit_units))
    bundle.drift_ref["subset"] = bundle.drift_ref["unit"].map(subset_of).to_numpy()

    # 5. conformal calibration on held-out engines
    p_cal = bundle.predict_point(f_cal)
    s_cal = bundle.predict_sigma(f_cal, p_cal)
    bundle.q = conformal_quantile(np.abs(yi_cal - p_cal) / s_cal, fc_cfg["alpha"])

    # calibration-set diagnostics
    cal_pred = bundle.predict(f_cal)
    covered = (yi_cal >= cal_pred.rul_lo) & (yi_cal <= cal_pred.rul_hi)
    first_alarm = cal_pred[cal_pred.anomaly_persistent].groupby("unit")["cycle"].min()
    lead = (f_cal.groupby("unit")["cycle"].max() - first_alarm).reindex(cal_units)
    info = {
        "n_fit_engines": len(fit_units), "n_cal_engines": len(cal_units),
        "conformal_q": bundle.q, "anomaly_threshold": anomaly.threshold_,
        "cal_rmse": rmse(y_cal, p_cal), "cal_coverage": float(covered.mean()),
        "cal_anomaly_false_alarm_rate": float(cal_pred.anomaly_persistent[healthy_cal].mean()),
        "cal_anomaly_detected_engines": int(lead.notna().sum()),
        "cal_anomaly_median_lead_cycles": float(lead.median()) if lead.notna().any() else float("nan"),
        "cal_anomaly_alarm_before_last30": float((lead > 30).mean()),
    }
    # baselines on the same features and target
    baselines = {
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(f_tr[fc], y_tr),
        "random_forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=10, max_features=0.5,
                                               n_jobs=-1, random_state=seed).fit(f_tr[fc], y_tr),
    }
    return bundle, {"info": info, "baselines": baselines}


# ---------------------------------------------------------------- evaluate
def evaluate(bundle: RULBundle, test: pd.DataFrame, rul: pd.DataFrame, baselines: dict | None = None):
    """Score the last observed cycle of each test engine against RUL_FD001.txt."""
    feats = transform(test, bundle.prep)
    pred = latest_rows(bundle.predict(feats))   # predict on full history (anomaly needs it), keep last row
    last_feats = latest_rows(feats)
    df = pred.merge(rul, on="unit")
    y, y_capped = df["rul_true"].to_numpy(), np.minimum(df["rul_true"], bundle.rul_cap).to_numpy()
    p = df["rul_pred"].to_numpy()
    inside = (y >= df.rul_lo) & (y <= df.rul_hi)
    inside_c = (y_capped >= df.rul_lo) & (y_capped <= df.rul_hi)
    rho = spearmanr(df.interval_width, np.abs(y_capped - p)).statistic
    m = {
        "test_rmse": rmse(y, p), "test_phm": phm_score(y, p),
        "test_rmse_capped": rmse(y_capped, p), "test_phm_capped": phm_score(y_capped, p),
        "test_coverage": float(inside.mean()), "test_coverage_capped": float(inside_c.mean()),
        "test_width_mean": float(df.interval_width.mean()),
        "test_width_p10": float(df.interval_width.quantile(0.1)),
        "test_width_p50": float(df.interval_width.quantile(0.5)),
        "test_width_p90": float(df.interval_width.quantile(0.9)),
        "test_width_error_spearman": float(rho),
        "test_engines_anomalous": int(df.anomaly_persistent.sum()),
    }
    for name, model in (baselines or {}).items():
        bp = np.clip(model.predict(last_feats[bundle.prep.feature_cols]), 0, bundle.rul_cap)
        m[f"{name}_test_rmse"], m[f"{name}_test_phm"] = rmse(y, bp), phm_score(y, bp)
    df["covered"] = inside
    return m, df


# ---------------------------------------------------------------- main
def run(cfg: dict, register: bool = True, run_name: str = "train_fd001") -> dict:
    train, test, rul = load_dataset(cfg)
    bundle, extra = build_bundle(train, cfg)
    metrics, test_pred = evaluate(bundle, test, rul, extra["baselines"])
    metrics.update({k: v for k, v in extra["info"].items() if isinstance(v, (int, float))})

    art = path(cfg, "artifacts_dir")
    save_preprocessor(bundle.prep, cfg)
    bundle.save(bundle_path(cfg))
    (art / "conformal.json").write_text(json.dumps(
        {"alpha": bundle.alpha, "q": bundle.q, "sigma_floor": bundle.sigma_floor,
         "method": "normalized split conformal, interval = pred +/- q * sigma(x)"}, indent=2), encoding="utf-8")
    test_pred.to_csv(art / "test_predictions.csv", index=False)

    client = setup_mlflow(cfg)
    with mlflow.start_run(run_name=run_name) as r:
        mlflow.log_params({f"lgbm_{k}": v for k, v in LGBM_PARAMS.items()})
        mlflow.log_params({"rul_cap": cfg["target"]["rul_cap"], "alpha": cfg["conformal"]["alpha"],
                           "feature_windows": cfg["preprocess"]["feature_windows"],
                           "smooth_window": cfg["preprocess"]["smooth_window"],
                           "n_features": len(bundle.prep.feature_cols),
                           "dropped_cols": ",".join(bundle.prep.dropped_cols),
                           "train_subsets": "FD001", "seed": cfg["seed"]})
        mlflow.set_tag("cal_units", ",".join(map(str, bundle.meta["cal_units"])))
        mlflow.log_metrics(metrics)
        for f in ("feature_list.json", "conformal.json", "test_predictions.csv"):
            mlflow.log_artifact(str(art / f))
        version = log_bundle(bundle_path(cfg), cfg, register=register)
        run_id = r.info.run_id

    promoted = False
    if register and production_version(client, cfg) is None:
        promote(client, cfg, version)       # first model becomes Production; retrain.py decides after that
        promoted = True
    return {"metrics": metrics, "run_id": run_id, "version": version, "promoted": promoted}


def _report(res: dict) -> None:
    m = res["metrics"]
    print("\n=== FD001 test set: last observed cycle per engine (n=100) ===")
    print(f"{'model':<15}{'RMSE':>8}{'PHM':>10}")
    print(f"{'LightGBM':<15}{m['test_rmse']:>8.2f}{m['test_phm']:>10.1f}")
    print(f"{'RandomForest':<15}{m['random_forest_test_rmse']:>8.2f}{m['random_forest_test_phm']:>10.1f}")
    print(f"{'Ridge':<15}{m['ridge_test_rmse']:>8.2f}{m['ridge_test_phm']:>10.1f}")
    print(f"LightGBM vs true RUL capped at 125: RMSE {m['test_rmse_capped']:.2f}, PHM {m['test_phm_capped']:.1f}")
    print("\n=== 90% adaptive conformal interval ===")
    print(f"q = {m['conformal_q']:.3f}   calibration coverage {m['cal_coverage']:.1%}")
    print(f"test coverage {m['test_coverage']:.1%} (vs capped truth {m['test_coverage_capped']:.1%})")
    print(f"width p10/p50/p90 = {m['test_width_p10']:.1f} / {m['test_width_p50']:.1f} / {m['test_width_p90']:.1f} cycles; "
          f"Spearman(width, |error|) = {m['test_width_error_spearman']:.2f}")
    print("\n=== anomaly detector (calibration engines) ===")
    print(f"threshold {m['anomaly_threshold']:.2f}; false-alarm rate on healthy cycles {m['cal_anomaly_false_alarm_rate']:.2%}; "
          f"detected {m['cal_anomaly_detected_engines']}/{m['n_cal_engines']} engines, median lead {m['cal_anomaly_median_lead_cycles']:.0f} cycles")
    print(f"\nMLflow run {res['run_id']}  model version {res['version']}"
          + ("  -> set as production" if res["promoted"] else ""))
    if m["test_rmse"] < 10:
        print("WARNING: RMSE below 10 on FD001 usually means leakage. Investigate before trusting.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-register", action="store_true")
    args = ap.parse_args()
    _report(run(load_config(), register=not args.no_register))
