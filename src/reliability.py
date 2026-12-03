"""Trust check: decide whether a prediction is reliable enough for the agent to act on.

trusted = width check AND data-quality checks AND model not stale.
Every failed check adds a human-readable reason, stored with the prediction.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def allowed_width(rul_pred, cfg: dict) -> np.ndarray:
    r = cfg["reliability"]
    return np.maximum(r["width_abs_min"], r["width_rel"] * np.asarray(rul_pred, float))


def assess(pred: pd.DataFrame, feats: pd.DataFrame, signal_cols: list[str], cfg: dict,
           model_stale: bool = False) -> pd.DataFrame:
    """Add `trusted` and `reason` columns to bundle.predict() output.

    `pred` and `feats` are row-aligned (same index), covering each engine's history so the
    windowed data-quality checks can look back.
    """
    r = cfg["reliability"]
    units = feats["unit"].to_numpy()
    out = pred.copy()

    limit = allowed_width(out["rul_pred"], cfg)
    history = feats.groupby(units, sort=False).cumcount().to_numpy() + 1
    first_cycle = feats.groupby(units, sort=False)["cycle"].transform("min").to_numpy()
    miss_frac = (feats["dq_missing"] / len(signal_cols)).groupby(units, sort=False) \
        .rolling(r["nan_window"], min_periods=1).mean().droplevel(0).reindex(feats.index).to_numpy()
    z = feats[signal_cols].abs()
    max_z = z.max(axis=1).to_numpy()
    worst = z.idxmax(axis=1).to_numpy()

    checks = [
        (out["interval_width"].to_numpy() > limit,
         lambda i: f"wide interval ({out['interval_width'].iat[i]:.0f} > {limit[i]:.0f} cycles)"),
        (history < r["min_history_cycles"],
         lambda i: f"short history ({history[i]} < {r['min_history_cycles']} cycles)"),
        # anomaly baseline = the engine's first cycles; without them it is not a healthy baseline
        (first_cycle > 1,
         lambda i: f"incomplete history (first observed cycle {first_cycle[i]})"),
        (miss_frac > r["max_nan_frac"],
         lambda i: f"missing sensor data ({miss_frac[i]:.0%} of last {r['nan_window']} cycles)"),
        (max_z > r["max_abs_z"],
         lambda i: f"sensor {worst[i]} out of training range (|z|={max_z[i]:.1f})"),
    ]
    reasons = [[] for _ in range(len(out))]
    for failed, msg in checks:
        for i in np.flatnonzero(failed):
            reasons[i].append(msg(i))
    if model_stale:
        for lst in reasons:
            lst.append("model flagged stale by drift monitor")

    out["allowed_width"] = limit
    out["trusted"] = [not lst for lst in reasons]
    out["reason"] = ["; ".join(lst) if lst else "" for lst in reasons]
    return out
