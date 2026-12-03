"""run_pipeline: ingest -> preprocess -> anomaly + RUL -> reliability -> triage -> SQLite.

Replay and watch mode both call the same Pipeline.run(); the only difference is where rows come from.

    python -m src.pipeline replay [--delay 0.2] [--units 1 2 3] [--max-cycles 100] [--no-reset]
    python -m src.pipeline watch                    # process files dropped into data/incoming/
    python -m src.pipeline score new_data.txt       # score one file now, print the result per engine
    python -m src.pipeline drop --unit 5 --cycles 1 60 [--source data/raw/test_FD001.txt]
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from src.config import load_config, path
from src.ingest import COLUMNS, DataValidationError, read_cmapss, read_incoming, validate_frame
from src.preprocess import transform
from src.registry import load_production_bundle
from src.reliability import assess
from src.store import Store
from src.triage import TriageAgent


@dataclass
class RunResult:
    source: str
    rows: int = 0
    units: list[int] = field(default_factory=list)
    trusted: int = 0
    review: int = 0
    decisions: dict = field(default_factory=dict)
    rejected: str | None = None
    seconds: float = 0.0

    def line(self) -> str:
        if self.rejected:
            return f"[{self.source}] REJECTED: {self.rejected}"
        d = ", ".join(f"{k} {v}" for k, v in self.decisions.items() if k in ("created", "escalated")) or "no new orders"
        return (f"[{self.source}] {self.rows} rows, {len(self.units)} engines | trusted {self.trusted}, "
                f"review {self.review} | {d} | {self.seconds:.2f}s")


class Pipeline:
    """Loads the Production model, the store and the agent once; run() is called per batch/file."""

    def __init__(self, cfg: dict | None = None, store: Store | None = None, bundle=None, model_version: str = ""):
        self.cfg = cfg or load_config()
        self.store = store or Store(path(self.cfg, "db_path"))
        self.follow_registry = bundle is None        # an injected bundle (tests) is never swapped
        if bundle is None:
            bundle, model_version = load_production_bundle(self.cfg)
        self.bundle, self.model_version = bundle, str(model_version)
        self.agent = TriageAgent(self.store)

    def refresh_model(self) -> bool:
        """Reload if retrain.py moved the Production alias. Returns True when the model changed."""
        if not self.follow_registry:
            return False
        from src.registry import production_version, setup_mlflow
        mv = production_version(setup_mlflow(self.cfg), self.cfg)
        if mv is None or str(mv.version) == self.model_version:
            return False
        self.bundle, self.model_version = load_production_bundle(self.cfg)
        print(f"Production model changed -> now serving version {self.model_version}", flush=True)
        return True

    def model_stale(self) -> bool:
        """Drift flag written by monitor.py (step 8). Missing file = not stale."""
        f = path(self.cfg, "artifacts_dir") / "drift_status.json"
        try:
            return bool(json.loads(f.read_text(encoding="utf-8")).get("stale", False))
        except (FileNotFoundError, json.JSONDecodeError):
            return False

    # ------------------------------------------------------------------ the chain
    def run(self, source: Path | pd.DataFrame, source_name: str | None = None) -> RunResult:
        t0 = time.perf_counter()
        name = source_name or (Path(source).name if not isinstance(source, pd.DataFrame) else "batch")
        res = RunResult(name)

        # 1. ingest + validate (a bad file never reaches the model)
        try:
            if isinstance(source, pd.DataFrame):
                new = validate_frame(source[COLUMNS], name, require_start_at_one=False,
                                     max_nan_frac=self.cfg["ingest"]["max_nan_frac_incoming"])
            else:
                new = read_incoming(Path(source), self.cfg)
            self._check_continuity(new, name)
        except DataValidationError as e:
            res.rejected = str(e)
            return res
        self.store.append_readings(new, source=name)

        # 2. preprocess on each affected engine's full stored history (same transform as training)
        units = sorted(new["unit"].unique().tolist())
        feats = transform(self.store.raw_history(units), self.bundle.prep)

        # 3. anomaly + RUL with interval, 4. reliability
        assessed = assess(self.bundle.predict(feats), feats, self.bundle.prep.signal_cols, self.cfg,
                          model_stale=self.model_stale())
        keys = pd.MultiIndex.from_frame(new[["unit", "cycle"]])
        fresh = assessed[pd.MultiIndex.from_frame(assessed[["unit", "cycle"]]).isin(keys)]

        # 5. store predictions, 6. triage (only trusted rows can create/escalate orders)
        self.store.save_predictions(fresh, model_version=self.model_version, source=name)
        decisions = self.agent.process(fresh)

        res.rows, res.units = len(new), units
        res.trusted, res.review = int(fresh.trusted.sum()), int((~fresh.trusted).sum())
        res.decisions = decisions.outcome.value_counts().to_dict()
        res.seconds = time.perf_counter() - t0
        return res

    def _check_continuity(self, new: pd.DataFrame, name: str) -> None:
        last = self.store.last_cycles()
        first_new = new.groupby("unit")["cycle"].min()
        stale = [int(u) for u, c in first_new.items() if u in last and c <= last[u]]
        if stale:
            raise DataValidationError(
                f"{name}: cycles already ingested for units {stale[:10]} "
                f"(e.g. unit {stale[0]} has up to cycle {last[stale[0]]})")


def run_pipeline(source, cfg: dict | None = None, pipeline: Pipeline | None = None) -> RunResult:
    """One-call entry point: run the full chain on a file path or DataFrame of raw rows."""
    return (pipeline or Pipeline(cfg)).run(source)


# ---------------------------------------------------------------------- input modes
def replay(cfg: dict, delay: float, units=None, max_cycles=None, reset=True,
           source: Path | None = None, unit_offset: int = 0, pipe: Pipeline | None = None) -> Pipeline:
    """Feed test engines one cycle at a time, as if the fleet were flying live.

    unit_offset renumbers engines (e.g. FD003 unit 5 -> 1005) so a second dataset can join the
    same store without colliding with engines already there.
    """
    data = read_cmapss(source or path(cfg, "raw_dir") / f"test_{cfg['dataset']['subset']}.txt")
    if units:
        data = data[data.unit.isin(units)]
    data = data.assign(unit=data.unit + unit_offset)
    pipe = pipe or Pipeline(cfg)
    if reset:
        pipe.store.reset()
    last_cycle = int(data.cycle.max()) if max_cycles is None else min(max_cycles, int(data.cycle.max()))
    print(f"replaying {data.unit.nunique()} engines, cycles 1-{last_cycle}, model version {pipe.model_version}")
    for c in range(1, last_cycle + 1):
        res = pipe.run(data[data.cycle == c], source_name=f"replay c{c:03d}")
        if res.rejected or c % 10 == 0 or res.decisions.get("created") or res.decisions.get("escalated"):
            print(res.line(), flush=True)
        time.sleep(delay)
    print(f"replay finished; open orders: {len(pipe.store.orders(open_only=True))}")
    return pipe


def watch(cfg: dict, poll: float = 1.0) -> None:
    """Run the pipeline on every new file in data/incoming/; move it to processed/ or rejected/."""
    from watchdog.events import FileSystemEventHandler
    from watchdog.observers import Observer

    inbox = path(cfg, "incoming_dir")
    done, bad = inbox / "processed", inbox / "rejected"
    for d in (done, bad):
        d.mkdir(parents=True, exist_ok=True)
    pipe = Pipeline(cfg)
    queue: list[Path] = sorted(p for p in inbox.iterdir() if p.is_file() and p.suffix in (".txt", ".csv"))

    def enqueue(p: Path) -> None:
        if p.parent == inbox and p.suffix in (".txt", ".csv") and p not in queue:
            queue.append(p)

    class Handler(FileSystemEventHandler):
        def on_created(self, event):          # file copied/written straight into the inbox
            if not event.is_directory:
                enqueue(Path(event.src_path))

        def on_moved(self, event):            # atomic writers (incl. `drop`) rename .part -> .txt
            if not event.is_directory:
                enqueue(Path(event.dest_path))

    obs = Observer()
    obs.schedule(Handler(), str(inbox), recursive=False)
    obs.start()
    print(f"watching {inbox} (model version {pipe.model_version}); Ctrl+C to stop", flush=True)
    try:
        while True:
            while queue:
                p = queue.pop(0)
                if not p.exists():
                    continue
                _wait_until_stable(p)
                pipe.refresh_model()
                res = pipe.run(p)
                print(res.line(), flush=True)
                target = _unique((bad if res.rejected else done) / p.name)
                shutil.move(str(p), target)
                if res.rejected:
                    target.with_suffix(target.suffix + ".error.txt").write_text(res.rejected, encoding="utf-8")
            time.sleep(poll)
    except KeyboardInterrupt:
        pass
    finally:
        obs.stop()
        obs.join()


def _unique(target: Path) -> Path:
    """Avoid overwriting an earlier file with the same name (re-sent uploads)."""
    if not target.exists():
        return target
    stamp = time.strftime("%Y%m%d-%H%M%S")
    return target.with_name(f"{target.stem}.{stamp}{target.suffix}")


def _wait_until_stable(p: Path, checks: int = 3, interval: float = 0.2) -> None:
    """Wait until the file size stops changing (the writer has finished)."""
    size, same = -1, 0
    while same < checks:
        s = p.stat().st_size
        same = same + 1 if s == size else 0
        size = s
        time.sleep(interval)


def score(cfg: dict, file: Path) -> pd.DataFrame | None:
    """Run the full chain on one new sensor file and print the result per engine."""
    pipe = Pipeline(cfg)
    res = pipe.run(Path(file))
    if res.rejected:
        print(f"REJECTED - nothing was scored.\n{res.rejected}")
        return None
    latest = pipe.store.latest_predictions()
    latest = latest[latest.unit.isin(res.units)]
    orders = pipe.store.orders(open_only=True).set_index("unit")
    print(f"{Path(file).name}: {res.rows} rows, {len(res.units)} engines, model v{pipe.model_version}\n")
    for r in latest.itertuples():
        if r.trusted:
            line = f"RUL {r.rul_pred:.0f} cycles (range {r.rul_lo:.0f}-{r.rul_hi:.0f}), trusted"
        else:
            line = f"RUL {r.rul_pred:.0f} cycles, sent for human review: {r.reason}"
        extra = []
        if r.anomaly_persistent:
            extra.append("persistent anomaly")
        if r.unit in orders.index:
            o = orders.loc[r.unit]
            extra.append(f"{o.severity} work order #{o.id} ({o.status}): {o.action}")
        print(f"engine {r.unit:>4} @ cycle {r.cycle:>3}:  {line}" + (f"\n{'':22}{'; '.join(extra)}" if extra else ""))
    return latest


def drop(cfg: dict, unit: int, first: int, last: int, source: Path | None = None) -> Path:
    """Write cycles [first, last] of one engine into data/incoming/ (simulates a sensor upload)."""
    src = source or path(cfg, "raw_dir") / f"test_{cfg['dataset']['subset']}.txt"
    df = read_cmapss(src)
    part = df[(df.unit == unit) & df.cycle.between(first, last)]
    if part.empty:
        raise SystemExit(f"no rows for unit {unit} cycles {first}-{last} in {src.name}")
    inbox = path(cfg, "incoming_dir")
    out = inbox / f"unit{unit:03d}_c{first:03d}-{last:03d}.txt"
    tmp = out.with_suffix(".part")
    part.to_csv(tmp, sep=" ", header=False, index=False, na_rep="NaN")
    tmp.replace(out)          # atomic rename, so the watcher never sees a half-written file
    print(f"dropped {len(part)} rows -> {out}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    r = sub.add_parser("replay")
    r.add_argument("--delay", type=float)
    r.add_argument("--units", type=int, nargs="*")
    r.add_argument("--max-cycles", type=int)
    r.add_argument("--no-reset", action="store_true")
    r.add_argument("--source", type=Path)
    r.add_argument("--unit-offset", type=int, default=0)
    sub.add_parser("watch")
    sc = sub.add_parser("score", help="score one new sensor file and print the result per engine")
    sc.add_argument("file", type=Path)
    d = sub.add_parser("drop")
    d.add_argument("--unit", type=int, required=True)
    d.add_argument("--cycles", type=int, nargs=2, metavar=("FIRST", "LAST"), required=True)
    d.add_argument("--source", type=Path)
    a = ap.parse_args()
    cfg = load_config()
    if a.mode == "replay":
        replay(cfg, cfg["replay"]["delay_seconds"] if a.delay is None else a.delay, a.units, a.max_cycles,
               reset=not a.no_reset, source=a.source, unit_offset=a.unit_offset)
    elif a.mode == "watch":
        watch(cfg)
    elif a.mode == "score":
        score(cfg, a.file)
    else:
        drop(cfg, a.unit, *a.cycles, source=a.source)
