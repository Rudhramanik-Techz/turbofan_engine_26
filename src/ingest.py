"""Read and validate C-MAPSS files. A file that fails validation never reaches the model.

Usage:  python -m src.ingest            # validate data/raw FD001 files and print a summary
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_config, path

SETTINGS = [f"setting_{i}" for i in range(1, 4)]
SENSORS = [f"s_{i}" for i in range(1, 22)]
COLUMNS = ["unit", "cycle"] + SETTINGS + SENSORS  # 26 columns


class DataValidationError(ValueError):
    """Raised when a file is malformed. The message says what is wrong and where."""


def _read_table(p: Path) -> pd.DataFrame:
    p = Path(p)
    if not p.exists():
        raise DataValidationError(f"{p.name}: file not found at {p}")
    try:
        df = pd.read_csv(p, sep=r"\s+", header=None)
    except pd.errors.EmptyDataError:
        raise DataValidationError(f"{p.name}: file is empty")
    return df


def validate_frame(df: pd.DataFrame, name: str, *, max_nan_frac: float = 0.0,
                   require_start_at_one: bool = True) -> pd.DataFrame:
    """Check schema, dtypes, NaNs and cycle order. Returns a clean, typed copy."""
    if list(df.columns) != COLUMNS:
        raise DataValidationError(
            f"{name}: expected {len(COLUMNS)} columns {COLUMNS[:3]}..., got {df.shape[1]}")

    df = df.copy()
    non_numeric = [c for c in COLUMNS if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        raise DataValidationError(f"{name}: non-numeric values in columns {non_numeric}")

    # unit and cycle identify a row; they may never be missing
    for key in ("unit", "cycle"):
        if df[key].isna().any():
            raise DataValidationError(f"{name}: {df[key].isna().sum()} rows with missing '{key}'")
        if not np.all(np.mod(df[key], 1) == 0) or (df[key] < 1).any():
            raise DataValidationError(f"{name}: '{key}' must be a positive integer")
        df[key] = df[key].astype(int)

    values = df[SETTINGS + SENSORS]
    if np.isinf(values.to_numpy()).any():
        raise DataValidationError(f"{name}: contains infinite values")
    nan_frac = values.isna().to_numpy().mean()
    if nan_frac > max_nan_frac:
        worst = values.isna().mean().sort_values(ascending=False).head(3)
        raise DataValidationError(
            f"{name}: {nan_frac:.1%} missing sensor values (limit {max_nan_frac:.0%}); "
            f"worst columns: {worst.round(3).to_dict()}")

    # cycles strictly increasing within each engine, in file order
    bad = df.groupby("unit")["cycle"].apply(lambda s: not s.is_monotonic_increasing or s.duplicated().any())
    if bad.any():
        raise DataValidationError(
            f"{name}: cycles not strictly increasing for units {bad[bad].index.tolist()[:10]}")
    if require_start_at_one:
        first = df.groupby("unit")["cycle"].min()
        if (first != 1).any():
            raise DataValidationError(
                f"{name}: units not starting at cycle 1: {first[first != 1].index.tolist()[:10]}")
    return df


def read_cmapss(p: Path, *, max_nan_frac: float = 0.0, require_start_at_one: bool = True,
                expected_units: int | None = None) -> pd.DataFrame:
    p = Path(p)
    df = _read_table(p)
    if df.shape[1] != len(COLUMNS):
        raise DataValidationError(f"{p.name}: expected {len(COLUMNS)} columns, found {df.shape[1]}")
    df.columns = COLUMNS
    df = validate_frame(df, p.name, max_nan_frac=max_nan_frac, require_start_at_one=require_start_at_one)
    if expected_units is not None and df["unit"].nunique() != expected_units:
        raise DataValidationError(
            f"{p.name}: expected {expected_units} engines, found {df['unit'].nunique()}")
    return df


def read_rul(p: Path, n_units: int) -> pd.DataFrame:
    """RUL_FDxxx.txt: one true RUL per test engine, in unit order."""
    p = Path(p)
    df = _read_table(p)
    if df.shape[1] != 1:
        raise DataValidationError(f"{p.name}: expected 1 column, found {df.shape[1]}")
    rul = df.iloc[:, 0]
    if len(rul) != n_units:
        raise DataValidationError(f"{p.name}: expected {n_units} RUL values, found {len(rul)}")
    if rul.isna().any() or (rul < 0).any():
        raise DataValidationError(f"{p.name}: RUL values must be non-negative and present")
    return pd.DataFrame({"unit": np.arange(1, n_units + 1), "rul_true": rul.astype(int).to_numpy()})


def load_dataset(cfg: dict | None = None, subset: str | None = None, data_dir: Path | None = None):
    """Load and validate train, test and RUL files. Returns (train, test, rul)."""
    cfg = cfg or load_config()
    subset = subset or cfg["dataset"]["subset"]
    d = Path(data_dir) if data_dir else path(cfg, "raw_dir")
    exp = cfg["dataset"]["expected_units"] if subset == cfg["dataset"]["subset"] else {}
    train = read_cmapss(d / f"train_{subset}.txt", expected_units=exp.get("train"))
    test = read_cmapss(d / f"test_{subset}.txt", expected_units=exp.get("test"))
    rul = read_rul(d / f"RUL_{subset}.txt", n_units=test["unit"].nunique())
    if set(rul["unit"]) != set(test["unit"]):
        raise DataValidationError(f"RUL_{subset}.txt: unit IDs do not match test_{subset}.txt")
    return train, test, rul


def read_incoming(p: Path, cfg: dict | None = None) -> pd.DataFrame:
    """Validate a live sensor file. It may continue an engine mid-life and contain small gaps."""
    cfg = cfg or load_config()
    return read_cmapss(p, max_nan_frac=cfg["ingest"]["max_nan_frac_incoming"],
                       require_start_at_one=False)


if __name__ == "__main__":
    train, test, rul = load_dataset()
    print(f"train: {train.shape[0]} rows, {train['unit'].nunique()} engines")
    print(f"test:  {test.shape[0]} rows, {test['unit'].nunique()} engines")
    print(f"RUL:   {len(rul)} values")
    print("All checks passed.")
