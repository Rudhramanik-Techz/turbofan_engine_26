"""One command for the whole TRUST-RUL loop.

    python run_demo.py                          # full demo (~15 min), dashboard opens in the browser
    python run_demo.py --fast                   # quick end-to-end check (~8 min, mostly training)
    python run_demo.py --data-dir ~/Downloads   # copy the C-MAPSS files in first
    python run_demo.py --no-dashboard --no-fresh

Stages
  1. ingest     validate FD001 train/test/RUL (and the FD003 files used for the drift scenario)
  2. train      fit + calibrate + evaluate, register in MLflow as version 1 -> Production
  3. dashboard  start Streamlit (http://localhost:8501) and open it
  4. replay     stream the FD001 test engines cycle by cycle through run_pipeline
  5. drift      stream FD003 engines (new fan fault) -> monitor flags the model stale
  6. retrain    train on FD001 + FD003, compare with Production, promote or reject
  7. recover    stream more FD003 engines with the new model -> predictions trusted again
"""
from __future__ import annotations

import argparse
import shutil
import socket
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

REQUIRED = {"data/raw": ["train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt"],
            "data/holdout_fd003": ["train_FD003.txt", "test_FD003.txt", "RUL_FD003.txt"]}
# generated state that --fresh removes (all reproducible by this script)
GENERATED = ["artifacts/mlflow.db", "artifacts/trust_rul.db", "artifacts/trust_rul.db-wal",
             "artifacts/trust_rul.db-shm", "artifacts/model_bundle.joblib", "artifacts/challenger_bundle.joblib",
             "artifacts/preprocessor.joblib", "artifacts/feature_list.json", "artifacts/conformal.json",
             "artifacts/drift_status.json", "artifacts/test_predictions.csv", "artifacts/retrain_comparison.csv",
             "mlruns"]


def banner(n: int, title: str) -> None:
    print(f"\n{'=' * 72}\n[{n}/7] {title}\n{'=' * 72}", flush=True)


def check_environment() -> None:
    missing = []
    for mod in ("pandas", "numpy", "sklearn", "lightgbm", "mlflow", "streamlit", "plotly", "yaml", "scipy",
                "joblib", "watchdog"):
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)
    if missing:
        sys.exit(f"Missing packages: {', '.join(missing)}\nInstall with:  pip install -r requirements.txt")


def prepare_data(data_dir: Path | None) -> None:
    for sub, files in REQUIRED.items():
        dest = ROOT / sub
        dest.mkdir(parents=True, exist_ok=True)
        for f in files:
            if (dest / f).exists():
                continue
            src = Path(data_dir).expanduser() / f if data_dir else None
            if src and src.exists():
                shutil.copy2(src, dest / f)
                print(f"copied {src} -> {dest / f}")
            else:
                hint = f" (looked in {data_dir})" if data_dir else ""
                sys.exit(f"Missing {sub}/{f}{hint}.\nPut the NASA C-MAPSS files there, or run with "
                         f"--data-dir <folder containing train_FD001.txt etc.>")
    (ROOT / "data/incoming").mkdir(parents=True, exist_ok=True)


def fresh_start() -> None:
    removed = []
    for rel in GENERATED:
        p = ROOT / rel
        try:
            if p.is_dir():
                shutil.rmtree(p)
                removed.append(rel)
            elif p.exists():
                p.unlink()
                removed.append(rel)
        except PermissionError:
            sys.exit(f"Cannot remove {rel}: it is in use. Stop any running dashboard, watcher or "
                     f"`mlflow ui`, then run again (or use --no-fresh).")
    print("fresh start: removed " + (", ".join(removed) if removed else "nothing (already clean)"))


def free_port(start: int) -> int:
    for port in range(start, start + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise RuntimeError("no free port for the dashboard")


def start_dashboard(port: int, open_browser: bool) -> subprocess.Popen:
    proc = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", str(ROOT / "app" / "dashboard.py"),
         "--server.headless", "true", "--server.port", str(port), "--browser.gatherUsageStats", "false"],
        cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = f"http://localhost:{port}"
    for _ in range(60):                         # wait until the server answers
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                break
        time.sleep(0.5)
    print(f"dashboard running at {url}")
    if open_browser:
        webbrowser.open(url)
    return proc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, help="folder with the C-MAPSS .txt files to copy in")
    ap.add_argument("--no-fresh", action="store_true", help="keep existing MLflow runs, models and store")
    ap.add_argument("--no-dashboard", action="store_true")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--fast", action="store_true", help="fewer engines and no replay delay")
    ap.add_argument("--delay", type=float, help="seconds between replayed cycles (default from config)")
    ap.add_argument("--port", type=int, default=8501)
    a = ap.parse_args()

    check_environment()
    prepare_data(a.data_dir)
    import os
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import warnings
    warnings.filterwarnings("ignore")

    from src.config import load_config, path
    from src.ingest import load_dataset
    cfg = load_config()
    delay = 0.0 if a.fast else (cfg["replay"]["delay_seconds"] if a.delay is None else a.delay)
    fd001_units = list(range(1, 31)) if a.fast else None
    fd003_drift_units = list(range(1, 41))
    fd003_after_units = list(range(41, 51)) if a.fast else list(range(41, 61))
    offset = cfg["retrain"]["unit_offset"]
    t0 = time.time()

    banner(1, "Ingest and validate")
    if not a.no_fresh:
        fresh_start()
    train, test, rul = load_dataset(cfg)
    print(f"FD001  train {train.unit.nunique()} engines / {len(train)} rows, "
          f"test {test.unit.nunique()} engines, RUL {len(rul)} values: all checks passed")
    tr3, te3, rul3 = load_dataset(cfg, subset="FD003", data_dir=path(cfg, "holdout_dir"))
    print(f"FD003  train {tr3.unit.nunique()} engines, test {te3.unit.nunique()} engines (held back for drift)")

    banner(2, "Train, calibrate, evaluate, register (MLflow)")
    from src import train as train_mod
    res = train_mod.run(cfg, register=True, run_name="train_fd001")
    train_mod._report(res)

    dash = None
    if not a.no_dashboard:
        banner(3, "Dashboard")
        dash = start_dashboard(free_port(a.port), open_browser=not a.no_browser)
    else:
        banner(3, "Dashboard (skipped: --no-dashboard)")

    try:
        from src.pipeline import Pipeline, replay
        banner(4, "Replay FD001 test engines through run_pipeline")
        pipe = replay(cfg, delay, units=fd001_units, reset=True)

        banner(5, "Drift: new engines with an unseen fault mode (FD003)")
        fd003_test = path(cfg, "holdout_dir") / "test_FD003.txt"
        pipe = replay(cfg, delay / 2, units=fd003_drift_units, reset=False, source=fd003_test,
                      unit_offset=offset, pipe=pipe)
        from src import monitor
        new_units = [u + offset for u in fd003_drift_units]
        rep = monitor.check(cfg, raw=pipe.store.raw_history(new_units))   # monitor the incoming batch
        monitor._print(rep)
        if rep["stale"]:
            print("-> model marked STALE: every new prediction is sent to human review until retrained")

        banner(6, "Retrain on FD001 + FD003, compare with Production, promote or reject")
        from src import retrain
        rres = retrain.run(cfg, include_new=True)
        retrain._report(rres)

        banner(7, "Recover: more FD003 engines, now scored by the Production model")
        pipe.refresh_model()
        replay(cfg, delay / 2, units=fd003_after_units, reset=False, source=fd003_test,
               unit_offset=offset, pipe=pipe)
        latest = pipe.store.latest_predictions()
        after = latest[latest.unit.isin([u + offset for u in fd003_after_units])]
        print(f"FD003 engines {fd003_after_units[0]}-{fd003_after_units[-1]} at their latest cycle: "
              f"{int(after.trusted.sum())}/{len(after)} trusted, served by model v{pipe.model_version}")
        st = monitor.read_status(cfg) or {}
        print(f"drift status: {st.get('status', '?')} (stale={st.get('stale')})")

        print(f"\nDemo finished in {(time.time() - t0) / 60:.1f} min.")
        print(f"Open orders: {len(pipe.store.orders(open_only=True))}.  MLflow UI:  "
              f"mlflow ui --backend-store-uri sqlite:///artifacts/mlflow.db")
        if dash:
            print("Dashboard is still running. Press Ctrl+C to stop.")
            dash.wait()
    except KeyboardInterrupt:
        print("\nstopped.")
    finally:
        if dash and dash.poll() is None:
            dash.terminate()


if __name__ == "__main__":
    main()
