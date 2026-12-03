"""Rule-based triage agent: trusted predictions -> work orders in SQLite.

Rules come from config/triage_rules.yaml and are checked in order (first match wins).
Policy:
  * only trusted predictions can create or escalate orders
  * at most one open order per engine (also enforced by a unique index in SQLite)
  * an open order is escalated when a higher severity is reached; it is never downgraded

Usage:  python -m src.triage   # score every test engine cycle by cycle, triage, print the orders
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.config import load_config
from src.store import Store


@dataclass
class Decision:
    unit: int
    cycle: int
    severity: str | None
    action: str | None
    outcome: str          # created | escalated | unchanged | no_action | review


class TriageAgent:
    def __init__(self, store: Store, rules_cfg: dict | None = None):
        self.store = store
        self.cfg = rules_cfg or load_config("triage_rules.yaml")
        self.rank = self.cfg["severity_rank"]

    def classify(self, rul: float, persistent_anomaly: bool) -> tuple[str | None, str | None]:
        for rule in self.cfg["rules"]:
            w = rule["when"]
            if "rul_max" in w and not rul <= w["rul_max"]:
                continue
            if w.get("persistent_anomaly") and not persistent_anomaly:
                continue
            return rule["severity"], rule["action"]
        return None, None

    def handle(self, p) -> Decision:
        """Act on one prediction row (a namedtuple / Series with the reliability columns)."""
        unit, cycle = int(p.unit), int(p.cycle)
        if not p.trusted:
            return Decision(unit, cycle, None, None, "review")
        severity, action = self.classify(float(p.rul_pred), bool(p.anomaly_persistent))
        if severity is None:
            return Decision(unit, cycle, None, None, "no_action")

        current = self.store.open_order(unit)
        args = (cycle, severity, float(p.rul_pred), float(p.rul_lo), float(p.rul_hi), action)
        if current is None:
            self.store.create_order(unit, *args)
            return Decision(unit, cycle, severity, action, "created")
        if self.rank[severity] < self.rank[current["severity"]]:      # P1 (1) is more severe than P3 (3)
            if self.cfg.get("escalate_on_higher_severity", True):
                self.store.escalate_order(current["id"], *args, previous=current["severity"])
                return Decision(unit, cycle, severity, action, "escalated")
        return Decision(unit, cycle, current["severity"], current["action"], "unchanged")

    def process(self, assessed: pd.DataFrame) -> pd.DataFrame:
        """Handle many predictions in time order (cycle, then unit). Returns one decision per row."""
        rows = assessed.sort_values(["cycle", "unit"], kind="mergesort")
        return pd.DataFrame([vars(self.handle(p)) for p in rows.itertuples(index=False)])


if __name__ == "__main__":
    from src.ingest import load_dataset
    from src.models import RULBundle
    from src.preprocess import transform
    from src.registry import bundle_path
    from src.reliability import assess
    from src.config import path

    cfg = load_config()
    _, test, rul = load_dataset(cfg)
    bundle = RULBundle.load(bundle_path(cfg))
    feats = transform(test, bundle.prep)
    assessed = assess(bundle.predict(feats), feats, bundle.prep.signal_cols, cfg)

    store = Store(path(cfg, "db_path"))
    store.reset()
    store.save_predictions(assessed, source="batch_test")
    decisions = TriageAgent(store).process(assessed)

    last = assessed.groupby("unit").tail(1)
    print(f"predictions stored: {len(assessed)} rows; trusted {assessed.trusted.mean():.0%} of all cycles, "
          f"{last.trusted.mean():.0%} of latest cycles")
    print("review reasons (latest cycle):")
    print(last.loc[~last.trusted, "reason"].str.replace(r"\(.*?\)", "", regex=True).str.strip()
          .value_counts().to_string())
    print("\ndecisions:", decisions.outcome.value_counts().to_dict())
    orders = store.orders(open_only=True)
    print(f"\nopen work orders: {len(orders)}  by severity: {orders.severity.value_counts().sort_index().to_dict()}")
    print(orders[["id", "unit", "cycle", "severity", "rul_pred", "rul_lo", "rul_hi", "status"]]
          .round(1).head(15).to_string(index=False))
    ev = store.events()
    print(f"\norder events: {ev.event.value_counts().to_dict()}")
