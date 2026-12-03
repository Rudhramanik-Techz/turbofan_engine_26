"""Cleaning and feature engineering. ONE code path for training and live serving.

    prep = fit_preprocessor(train_df, cfg)   # learns kept columns + scaler (training engines only)
    feats = transform(df, prep)              # same call in train.py, pipeline.py and replay

Every step is causal: a row's features depend only on that engine's rows at or before it.
tests/test_preprocess.py proves this by truncating histories and comparing.

Usage:  python -m src.preprocess   # fit on FD001 train, save artifacts, print a summary
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.config import load_config, path
from src.ingest import SENSORS, SETTINGS

PREP_FILE = "preprocessor.joblib"
FEATURES_FILE = "feature_list.json"


@dataclass
class Preprocessor:
    signal_cols: list[str]          # kept settings/sensors, in order
    dropped_cols: list[str]         # removed by the near-zero-variance rule
    scaler: StandardScaler
    smooth_window: int
    feature_windows: list[int]
    feature_cols: list[str] = field(default_factory=list)


# ---------------------------------------------------------------- column selection
def select_columns(train: pd.DataFrame, max_unique: int, use_settings: bool) -> tuple[list[str], list[str]]:
    """Near-zero-variance rule: drop columns with <= max_unique distinct values in training data."""
    candidates = (SETTINGS if use_settings else []) + SENSORS
    nunique = train[SETTINGS + SENSORS].nunique()
    dropped = [c for c in SETTINGS + SENSORS if nunique[c] <= max_unique]
    kept = [c for c in candidates if c not in dropped]
    return kept, dropped


# ---------------------------------------------------------------- causal cleaning
def _sorted(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values(["unit", "cycle"], kind="mergesort").reset_index(drop=True)


def _grouped_rolling(frame: pd.DataFrame, units: pd.Series, window: int, how: str) -> pd.DataFrame:
    """Trailing rolling stat per engine (current row + past window-1 rows)."""
    r = frame.groupby(units.to_numpy(), sort=False).rolling(window, min_periods=1)
    out = getattr(r, how)()
    return out.droplevel(0).sort_index()


def clean(df: pd.DataFrame, cols: list[str], smooth_window: int) -> pd.DataFrame:
    """Forward-fill within each engine, then causal rolling median. Adds data-quality column."""
    df = _sorted(df)
    out = df[["unit", "cycle"]].copy()
    out["dq_missing"] = df[cols].isna().sum(axis=1)          # raw gaps in this row, for reliability
    filled = df.groupby("unit", sort=False)[cols].ffill()     # never fills across engines
    smoothed = _grouped_rolling(filled, df["unit"], smooth_window, "median")
    return pd.concat([out, smoothed[cols]], axis=1)


# ---------------------------------------------------------------- fit / transform
def fit_preprocessor(train: pd.DataFrame, cfg: dict) -> Preprocessor:
    p = cfg["preprocess"]
    kept, dropped = select_columns(train, p["max_unique"], p["use_settings"])
    cleaned = clean(train, kept, p["smooth_window"])
    scaler = StandardScaler().fit(cleaned[kept])
    prep = Preprocessor(kept, dropped, scaler, p["smooth_window"], list(p["feature_windows"]))
    # model inputs: cycle count + scaled levels + rolling features (unit and data-quality excluded)
    prep.feature_cols = [c for c in transform(train.head(50), prep).columns
                         if c not in ("unit", "dq_missing")]
    return prep


def transform(df: pd.DataFrame, prep: Preprocessor) -> pd.DataFrame:
    """Raw rows -> one feature row per input row. Identical for training and serving."""
    cols = prep.signal_cols
    cleaned = clean(df, cols, prep.smooth_window)
    units = cleaned["unit"]
    scaled = pd.DataFrame(prep.scaler.transform(cleaned[cols]), columns=cols, index=cleaned.index)
    scaled = scaled.fillna(0.0)   # leading gaps (nothing to forward-fill from) -> training mean

    t = cleaned["cycle"].astype(float)
    blocks = [cleaned[["unit", "cycle", "dq_missing"]], scaled]
    for w in prep.feature_windows:
        mean = _grouped_rolling(scaled, units, w, "mean")
        std = _grouped_rolling(scaled, units, w, "std").fillna(0.0)
        # least-squares slope over the trailing window, from rolling sums (handles cycle gaps)
        n = _grouped_rolling(pd.DataFrame({"n": np.ones(len(t))}, index=t.index), units, w, "sum")["n"]
        st = _grouped_rolling(t.to_frame("t"), units, w, "sum")["t"]
        stt = _grouped_rolling((t * t).to_frame("t"), units, w, "sum")["t"]
        sy = _grouped_rolling(scaled, units, w, "sum")
        sty = _grouped_rolling(scaled.mul(t, axis=0), units, w, "sum")
        denom = n * stt - st * st
        slope = (sty.mul(n, axis=0) - sy.mul(st, axis=0)).div(denom.where(denom > 1e-9), axis=0).fillna(0.0)
        blocks += [mean.add_suffix(f"_mean{w}"), std.add_suffix(f"_std{w}"), slope.add_suffix(f"_slope{w}")]
    return pd.concat(blocks, axis=1)


def latest_rows(feats: pd.DataFrame) -> pd.DataFrame:
    """Last observed cycle of each engine (used for test evaluation and live scoring)."""
    return feats.sort_values(["unit", "cycle"]).groupby("unit", sort=False).tail(1).reset_index(drop=True)


# ---------------------------------------------------------------- target
def add_rul_target(df: pd.DataFrame, cap: int) -> pd.Series:
    """Piecewise-linear RUL for run-to-failure training data: min(max_cycle - cycle, cap)."""
    max_cycle = df.groupby("unit")["cycle"].transform("max")
    return (max_cycle - df["cycle"]).clip(upper=cap).rename("rul")


# ---------------------------------------------------------------- persistence
def save_preprocessor(prep: Preprocessor, cfg: dict) -> None:
    d = path(cfg, "artifacts_dir")
    d.mkdir(parents=True, exist_ok=True)
    joblib.dump(prep, d / PREP_FILE)
    (d / FEATURES_FILE).write_text(json.dumps(
        {"signal_cols": prep.signal_cols, "dropped_cols": prep.dropped_cols,
         "feature_cols": prep.feature_cols}, indent=2), encoding="utf-8")


def load_preprocessor(cfg: dict) -> Preprocessor:
    return joblib.load(path(cfg, "artifacts_dir") / PREP_FILE)


if __name__ == "__main__":
    from src.ingest import load_dataset

    cfg = load_config()
    train, _, _ = load_dataset(cfg)
    prep = fit_preprocessor(train, cfg)
    save_preprocessor(prep, cfg)
    feats = transform(train, prep)
    print(f"dropped ({len(prep.dropped_cols)}): {prep.dropped_cols}")
    print(f"kept    ({len(prep.signal_cols)}): {prep.signal_cols}")
    print(f"features: {len(prep.feature_cols)}  rows: {len(feats)}  NaNs: {int(feats[prep.feature_cols].isna().sum().sum())}")
    print(f"saved to {path(cfg, 'artifacts_dir')}")
