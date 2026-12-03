"""Drift monitor: compare incoming sensor behaviour with the training engines (PSI + KS).

Compared quantity: each sensor's deviation from its engine's own healthy baseline (the anomaly
detector's view), stratified by engine age. Raw levels are not used because they shift with age:
a young fleet would always look "drifted" against run-to-failure training data.

Writes artifacts/drift_status.json; pipeline.py marks every prediction untrusted while stale=true.

    python -m src.monitor                                   # check readings stored by the pipeline
    python -m src.monitor --subset FD003 --split test       # check a dataset file directly
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.config import load_config, path
from src.preprocess import transform
from src.store import now

STATUS_FILE = "drift_status.json"


def psi(ref: np.ndarray, x: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index with quantile bins from the reference."""
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    pr = np.clip(np.histogram(ref, edges)[0] / len(ref), 1e-4, None)
    px = np.clip(np.histogram(x, edges)[0] / len(x), 1e-4, None)
    return float(np.sum((px - pr) * np.log(px / pr)))


def reference_frame(bundle, cfg: dict) -> pd.DataFrame:
    """Training reference (deviations + cycle + subset) stored in the bundle.

    Rebuilt from the FD001 fit engines for bundles saved before the reference existed. The
    `subset` column is inferred from the unit-ID offset when missing.
    """
    ref = getattr(bundle, "drift_ref", None)
    if ref is None:
        from src.ingest import load_dataset
        train, _, _ = load_dataset(cfg)
        fit = train[train.unit.isin(bundle.meta["fit_units"])]
        ref = bundle.anomaly.deviation_frame(transform(fit, bundle.prep))
    if "subset" not in ref.columns:
        r = cfg["retrain"]
        ref = ref.assign(subset=np.where(ref["unit"] >= r["unit_offset"], r["new_data_subset"],
                                         cfg["dataset"]["subset"]))
    return ref


def _compare(ref: pd.DataFrame, cur: pd.DataFrame, cols: list[str], m: dict) -> tuple[dict, set]:
    """Age-stratified PSI/KS per sensor of `cur` against `ref`."""
    bins = m["age_bins"]
    ref_age, cur_age = pd.cut(ref["cycle"], bins), pd.cut(cur["cycle"], bins)
    per_sensor, used = {}, set()
    for c in cols:
        p_vals, k_vals, weights = [], [], []
        for band, idx in cur.groupby(cur_age, observed=True).groups.items():
            r = ref.loc[ref_age == band, c].to_numpy()
            x = cur.loc[idx, c].to_numpy()
            if len(x) >= m["min_rows_per_bin"] and len(r) >= m["min_rows_per_bin"]:
                p_vals.append(psi(r, x, m["psi_bins"]))
                k_vals.append(ks_2samp(r, x).statistic)
                weights.append(len(x))
                used.add(str(band))
        if weights:
            per_sensor[c] = {"psi": float(np.average(p_vals, weights=weights)),
                             "ks": float(np.average(k_vals, weights=weights))}
    return per_sensor, used


def drift_report(bundle, raw: pd.DataFrame, cfg: dict) -> dict:
    """Raw sensor rows (full engine histories) -> per-sensor PSI/KS and a stale decision."""
    m = cfg["monitor"]
    cols = bundle.anomaly.cols
    base = {"checked_at": now(), "rows": int(len(raw)), "engines": int(raw["unit"].nunique()),
            "thresholds": {"psi_stale": m["psi_stale"], "ks_stale": m["ks_stale"]}}
    if raw["unit"].nunique() < m["min_engines"]:
        return {**base, "status": "insufficient_data", "stale": False,
                "reason": f"need at least {m['min_engines']} engines, have {raw['unit'].nunique()}"}

    ref = reference_frame(bundle, cfg)
    cur = bundle.anomaly.deviation_frame(transform(raw, bundle.prep))

    # Compare with every training population (each subset, and all of them pooled) and keep the
    # closest match: a fleet of only FD003 engines is not drift for a model trained on FD001+FD003,
    # even though it differs from the 50/50 mixture.
    populations = {"all": ref}
    if ref["subset"].nunique() > 1:
        populations.update({s: g for s, g in ref.groupby("subset")})
    results = {}
    for name, r in populations.items():
        per_sensor, used = _compare(r, cur, cols, m)
        if per_sensor:
            results[name] = (float(np.median([v["psi"] for v in per_sensor.values()])),
                             float(np.median([v["ks"] for v in per_sensor.values()])), per_sensor, used)
    if not results:
        return {**base, "status": "insufficient_data", "stale": False,
                "reason": f"no age band has {m['min_rows_per_bin']}+ rows"}

    closest = min(results, key=lambda k: results[k][0])
    psi_med, ks_med, per_sensor, used_bins = results[closest]
    stale = psi_med > m["psi_stale"] and ks_med > m["ks_stale"]
    status = "drift" if stale else ("warning" if psi_med > m["psi_warn"] else "ok")
    top = sorted(per_sensor, key=lambda c: per_sensor[c]["psi"], reverse=True)[:3]
    reason = (f"median PSI {psi_med:.2f} (limit {m['psi_stale']}), median KS {ks_med:.2f} "
              f"(limit {m['ks_stale']}) vs closest training population '{closest}'; "
              f"most shifted: {', '.join(top)}")
    return {**base, "status": status, "stale": bool(stale), "psi_median": psi_med, "ks_median": ks_med,
            "closest_population": closest, "reason": reason, "age_bands": sorted(used_bins),
            "per_population_psi": {k: v[0] for k, v in results.items()}, "per_sensor": per_sensor}


def write_status(report: dict, cfg: dict, model_version: str = "") -> None:
    f = path(cfg, "artifacts_dir") / STATUS_FILE
    f.write_text(json.dumps({**report, "model_version": model_version}, indent=2), encoding="utf-8")


def read_status(cfg: dict) -> dict | None:
    try:
        return json.loads((path(cfg, "artifacts_dir") / STATUS_FILE).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def stored_readings(store, cfg: dict) -> pd.DataFrame:
    """Full histories of the engines seen in the most recent `window_rows` readings."""
    n = cfg["monitor"]["window_rows"]
    units = [r[0] for r in store.conn.execute(
        "SELECT DISTINCT unit FROM (SELECT unit FROM sensor_readings ORDER BY rowid DESC LIMIT ?)", (n,))]
    return store.raw_history(units) if units else pd.DataFrame(columns=["unit", "cycle"])


def check(cfg: dict, raw: pd.DataFrame | None = None, write: bool = True) -> dict:
    from src.registry import load_production_bundle
    from src.store import Store

    bundle, version = load_production_bundle(cfg)
    if raw is None:
        raw = stored_readings(Store(path(cfg, "db_path")), cfg)
    report = drift_report(bundle, raw, cfg)
    if write:
        write_status(report, cfg, version)
    return report


def _print(rep: dict) -> None:
    print(f"status: {rep['status'].upper()}  stale={rep['stale']}  ({rep['engines']} engines, {rep['rows']} rows)")
    print(f"reason: {rep['reason']}")
    if "per_sensor" in rep:
        df = pd.DataFrame(rep["per_sensor"]).T.sort_values("psi", ascending=False).round(3)
        print(df.to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", help="check a dataset file instead of stored readings, e.g. FD003")
    ap.add_argument("--split", default="test", choices=["train", "test"])
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args()
    cfg = load_config()
    raw = None
    if a.subset:
        from src.ingest import read_cmapss
        d = path(cfg, "raw_dir") if a.subset == cfg["dataset"]["subset"] else path(cfg, "holdout_dir")
        raw = read_cmapss(d / f"{a.split}_{a.subset}.txt")
    _print(check(cfg, raw, write=not a.no_write))
