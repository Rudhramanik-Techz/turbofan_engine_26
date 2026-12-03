"""SQLite persistence: predictions, work orders and an audit trail of order events."""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.ingest import COLUMNS

OPEN_STATUSES = ("open", "escalated")

_READING_COLS = ", ".join(f"{c} REAL" for c in COLUMNS[2:])
SCHEMA = f"""
CREATE TABLE IF NOT EXISTS sensor_readings (
    unit INTEGER NOT NULL,
    cycle INTEGER NOT NULL,
    {_READING_COLS},
    source TEXT,
    ingested_at TEXT NOT NULL,
    PRIMARY KEY (unit, cycle)
);"""
SCHEMA += """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    unit INTEGER NOT NULL,
    cycle INTEGER NOT NULL,
    ts TEXT NOT NULL,
    rul_pred REAL, rul_lo REAL, rul_hi REAL, interval_width REAL, allowed_width REAL,
    anomaly_score REAL, anomaly_flag INTEGER, anomaly_persistent INTEGER,
    dq_missing INTEGER,
    trusted INTEGER NOT NULL,
    reason TEXT,
    model_version TEXT,
    source TEXT,
    UNIQUE (unit, cycle)
);
CREATE TABLE IF NOT EXISTS work_orders (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    unit INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    cycle INTEGER NOT NULL,
    severity TEXT NOT NULL,
    rul_pred REAL, rul_lo REAL, rul_hi REAL,
    action TEXT,
    status TEXT NOT NULL CHECK (status IN ('open', 'escalated', 'closed'))
);
-- enforce "one open order per engine" in the database itself
CREATE UNIQUE INDEX IF NOT EXISTS one_open_order_per_engine
    ON work_orders(unit) WHERE status IN ('open', 'escalated');
CREATE TABLE IF NOT EXISTS order_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id INTEGER NOT NULL REFERENCES work_orders(id),
    ts TEXT NOT NULL,
    event TEXT NOT NULL,
    severity TEXT, cycle INTEGER, rul_pred REAL,
    note TEXT
);
"""

PRED_COLS = ["unit", "cycle", "rul_pred", "rul_lo", "rul_hi", "interval_width", "allowed_width",
             "anomaly_score", "anomaly_flag", "anomaly_persistent", "dq_missing", "trusted", "reason"]


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Store:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False, timeout=30)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")   # dashboard can read while the pipeline writes
        self.conn.executescript(SCHEMA)

    @contextmanager
    def transaction(self):
        try:
            yield self.conn
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise

    def reset(self) -> None:
        with self.transaction() as c:
            c.executescript("DELETE FROM order_events; DELETE FROM work_orders; DELETE FROM predictions; "
                            "DELETE FROM sensor_readings; DELETE FROM sqlite_sequence;")

    # ------------------------------------------------------------ raw sensor history
    def last_cycles(self) -> dict[int, int]:
        return dict(self.conn.execute("SELECT unit, MAX(cycle) FROM sensor_readings GROUP BY unit").fetchall())

    def append_readings(self, df: pd.DataFrame, source: str = "") -> None:
        """Append validated raw rows. Fails (PRIMARY KEY) if a (unit, cycle) was already ingested."""
        cols = COLUMNS + ["source", "ingested_at"]
        ts = now()
        records = [(*r, source, ts) for r in df[COLUMNS].astype(object).itertuples(index=False, name=None)]
        with self.transaction() as c:
            c.executemany(f"INSERT INTO sensor_readings ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                          records)

    def raw_history(self, units) -> pd.DataFrame:
        units = [int(u) for u in units]
        q = (f"SELECT {', '.join(COLUMNS)} FROM sensor_readings WHERE unit IN ({', '.join('?' * len(units))}) "
             "ORDER BY unit, cycle")
        return pd.read_sql(q, self.conn, params=units)

    # ------------------------------------------------------------ predictions
    def save_predictions(self, df: pd.DataFrame, model_version: str = "", source: str = "") -> None:
        rows = df[PRED_COLS].copy()
        for c in ("anomaly_flag", "anomaly_persistent", "trusted"):
            rows[c] = rows[c].astype(int)
        ts = now()
        records = [(*r, ts, model_version, source) for r in rows.itertuples(index=False, name=None)]
        cols = PRED_COLS + ["ts", "model_version", "source"]
        sql = (f"INSERT OR REPLACE INTO predictions ({', '.join(cols)}) "
               f"VALUES ({', '.join('?' * len(cols))})")
        with self.transaction() as c:
            c.executemany(sql, records)

    def latest_predictions(self) -> pd.DataFrame:
        return pd.read_sql(
            "SELECT p.* FROM predictions p JOIN (SELECT unit, MAX(cycle) AS cycle FROM predictions GROUP BY unit) m "
            "USING (unit, cycle) ORDER BY unit", self.conn)

    def engine_history(self, unit: int) -> pd.DataFrame:
        return pd.read_sql("SELECT * FROM predictions WHERE unit = ? ORDER BY cycle", self.conn, params=(unit,))

    # ------------------------------------------------------------ work orders
    def open_order(self, unit: int) -> sqlite3.Row | None:
        return self.conn.execute(
            "SELECT * FROM work_orders WHERE unit = ? AND status IN ('open', 'escalated')", (unit,)).fetchone()

    def create_order(self, unit, cycle, severity, rul_pred, rul_lo, rul_hi, action) -> int:
        ts = now()
        with self.transaction() as c:
            cur = c.execute(
                "INSERT INTO work_orders (unit, created_at, updated_at, cycle, severity, rul_pred, rul_lo, rul_hi, action, status) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'open')",
                (unit, ts, ts, cycle, severity, rul_pred, rul_lo, rul_hi, action))
            oid = cur.lastrowid
            c.execute("INSERT INTO order_events (order_id, ts, event, severity, cycle, rul_pred, note) "
                      "VALUES (?, ?, 'created', ?, ?, ?, ?)", (oid, ts, severity, cycle, rul_pred, action))
        return oid

    def escalate_order(self, order_id, cycle, severity, rul_pred, rul_lo, rul_hi, action, previous) -> None:
        ts = now()
        with self.transaction() as c:
            c.execute("UPDATE work_orders SET updated_at=?, cycle=?, severity=?, rul_pred=?, rul_lo=?, rul_hi=?, "
                      "action=?, status='escalated' WHERE id=?",
                      (ts, cycle, severity, rul_pred, rul_lo, rul_hi, action, order_id))
            c.execute("INSERT INTO order_events (order_id, ts, event, severity, cycle, rul_pred, note) "
                      "VALUES (?, ?, 'escalated', ?, ?, ?, ?)",
                      (order_id, ts, severity, cycle, rul_pred, f"{previous} -> {severity}"))

    def close_order(self, order_id: int, note: str = "closed by technician") -> None:
        ts = now()
        with self.transaction() as c:
            c.execute("UPDATE work_orders SET status='closed', updated_at=? WHERE id=?", (ts, order_id))
            c.execute("INSERT INTO order_events (order_id, ts, event, note) VALUES (?, ?, 'closed', ?)",
                      (order_id, ts, note))

    def orders(self, open_only: bool = False) -> pd.DataFrame:
        where = "WHERE status IN ('open', 'escalated')" if open_only else ""
        return pd.read_sql(f"SELECT * FROM work_orders {where} ORDER BY severity, unit", self.conn)

    def events(self) -> pd.DataFrame:
        return pd.read_sql("SELECT * FROM order_events ORDER BY id", self.conn)
