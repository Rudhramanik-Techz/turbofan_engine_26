"""TRUST-RUL dashboard (Streamlit). Reads the pipeline's SQLite store, MLflow and drift status.

    streamlit run app/dashboard.py

Pages refresh themselves while a replay or watcher is writing to the store.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.config import load_config, path
from src.store import Store

st.set_page_config(page_title="TRUST-RUL fleet", page_icon="🛠️", layout="wide")

CFG = load_config()
RULES = load_config("triage_rules.yaml")
RANK = RULES["severity_rank"]

# Colors: categorical slot 1 (blue) for the RUL series; reserved status colors for thresholds.
BLUE, BLUE_BAND = "#257de0", "rgba(37,125,224,0.16)"
STATUS = {"P1": "#dc3c3d", "P2": "#f18a59", "P3": "#fbb315"}
GRID = "rgba(128,128,128,0.18)"
SEV_LABEL = {"P1": "🔴 P1", "P2": "🟠 P2", "P3": "🟡 P3"}
THRESHOLDS = [("P1", 20), ("P2", 50), ("P3", 100)]   # mirrors triage_rules.yaml (rul_max per severity)


# ---------------------------------------------------------------- data access
@st.cache_resource
def get_store() -> Store:
    return Store(path(CFG, "db_path"))


def q(sql: str, params=()) -> pd.DataFrame:
    return pd.read_sql(sql, get_store().conn, params=params)


@st.cache_data
def signal_cols() -> list[str]:
    f = path(CFG, "artifacts_dir") / "feature_list.json"
    return json.loads(f.read_text(encoding="utf-8"))["signal_cols"]


def drift_status() -> dict | None:
    try:
        return json.loads((path(CFG, "artifacts_dir") / "drift_status.json").read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def short_ts(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, utc=True).dt.strftime("%b %d %H:%M:%S")


def first_reason(reason: str) -> str:
    """'wide interval (77 > 74 cycles); short history (...)' -> 'wide interval'"""
    return reason.split(";")[0].split("(")[0].strip() if reason else ""


def fleet_table() -> pd.DataFrame:
    latest = get_store().latest_predictions()
    if latest.empty:
        return latest
    orders = q("SELECT unit, severity, status, action, id AS order_id FROM work_orders "
               "WHERE status IN ('open','escalated')")
    df = latest.merge(orders, on="unit", how="left")
    df["sev_rank"] = df["severity"].map(RANK).fillna(9)
    df = df.sort_values(["sev_rank", "trusted", "rul_pred"], ascending=[True, True, True])
    out = pd.DataFrame({
        "Engine": df.unit, "Cycle": df.cycle,
        "Order": df.severity.map(SEV_LABEL).fillna("—"),
        "RUL": df.rul_pred.round(0).astype(int),
        "Range": [f"{lo:.0f}–{hi:.0f}" for lo, hi in zip(df.rul_lo, df.rul_hi)],
        "Trust": np.where(df.trusted == 1, "✅ trusted", "👁 review"),
        "Anomaly": np.where(df.anomaly_persistent == 1, "⚠ persistent", np.where(df.anomaly_flag == 1, "flag", "")),
        "Why review": df.reason.map(first_reason),
        "Status": df.status.fillna(""),
    })
    return out.reset_index(drop=True)


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("TRUST-RUL")
    st.caption("Remaining useful life with a trust check, for the turbofan fleet.")
    live = st.toggle("Live refresh", value=True, help="Re-read the store while a replay or watcher runs")
    every = st.select_slider("Refresh every", options=[1, 2, 5, 10], value=2, format_func=lambda s: f"{s}s")
    st.divider()
    ds = drift_status()
    if ds is None:
        st.info("Drift: not checked yet")
    elif ds.get("stale"):
        st.error(f"⛔ Model stale: drift detected. All predictions go to review.\n\n{ds.get('reason', '')}")
    elif ds.get("status") == "warning":
        st.warning(f"⚠ Drift warning (not stale)\n\n{ds.get('reason', '')}")
    else:
        st.success(f"✅ Drift: {ds.get('status', 'ok')}")
RUN_EVERY = f"{every}s" if live else None

st.title("Fleet health and maintenance triage")
tab_fleet, tab_engine, tab_orders, tab_model = st.tabs(
    ["Fleet overview", "Engine detail", "Work orders", "Model & monitoring"])


# ---------------------------------------------------------------- fleet overview
@st.fragment(run_every=RUN_EVERY)
def fleet_view():
    df = fleet_table()
    if df.empty:
        st.info("No predictions yet. Start a replay:  `python -m src.pipeline replay`  "
                "or drop a file into `data/incoming/` with the watcher running.")
        return
    n = len(df)
    trusted = int((df.Trust == "✅ trusted").sum())
    orders = q("SELECT severity, COUNT(*) AS n FROM work_orders WHERE status IN ('open','escalated') GROUP BY severity")
    by_sev = dict(zip(orders.severity, orders.n))
    c = st.columns(5)
    c[0].metric("Engines reporting", n, help="Latest cycle of every engine in the store")
    # shares, not changes: no delta arrows
    c[1].metric("✅ Trusted", f"{trusted}", f"{trusted / n:.0%} of fleet", delta_color="off", delta_arrow="off")
    c[2].metric("👁 Under review", f"{n - trusted}", f"{(n - trusted) / n:.0%} of fleet", delta_color="off",
                delta_arrow="off", help="Wide interval or data-quality issue; no automatic action")
    c[3].metric("Open orders", int(sum(by_sev.values())))
    c[4].metric("🔴 P1 orders", int(by_sev.get("P1", 0)),
                f"🟠 P2 {by_sev.get('P2', 0)} · 🟡 P3 {by_sev.get('P3', 0)}", delta_color="off", delta_arrow="off")

    f1, f2 = st.columns([1, 3])
    show = f1.segmented_control("Show", ["All", "With order", "Under review"], default="All", key="fleet_filter")
    if show == "With order":
        df = df[df.Order != "—"]
    elif show == "Under review":
        df = df[df.Trust == "👁 review"]
    f2.caption(f"Sorted by order severity, then trust, then RUL. Updated at cycle {int(df.Cycle.max()) if len(df) else '—'}.")
    st.dataframe(df, hide_index=True, width="stretch", height=min(38 + 35 * len(df), 560),
                 column_config={"RUL": st.column_config.NumberColumn("RUL (cycles)"),
                                "Range": st.column_config.TextColumn("90% range")})


with tab_fleet:
    fleet_view()


# ---------------------------------------------------------------- engine detail
def prediction_card(row: pd.Series, order: pd.Series | None):
    rul, lo, hi = row.rul_pred, row.rul_lo, row.rul_hi
    with st.container(border=True):
        st.caption(f"Engine {int(row.unit)} · cycle {int(row.cycle)} · model v{row.model_version}")
        if row.trusted:
            st.markdown(f"### RUL {rul:.0f} cycles (range {lo:.0f}–{hi:.0f}), ✅ trusted")
        else:
            st.markdown(f"### RUL {rul:.0f} cycles, 👁 sent for human review: {first_reason(row.reason)}")
            st.caption(f"Reason: {row.reason}")
        bits = []
        if row.anomaly_persistent:
            bits.append("⚠ persistent anomaly")
        elif row.anomaly_flag:
            bits.append("anomaly flag (not persistent)")
        if order is not None:
            bits.append(f"{SEV_LABEL[order.severity]} order #{int(order.id)} ({order.status}): {order.action}")
        if bits:
            st.markdown(" · ".join(bits))


def engine_figure(hist: pd.DataFrame, raw: pd.DataFrame, cycle: int, sensors: list[str]):
    upto = hist[hist.cycle <= cycle]
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[0.5, 0.2, 0.3],
                        subplot_titles=("Predicted RUL with 90% interval", "Anomaly score",
                                        "Sensor trends: 5-cycle median, σ from this engine's first 30 cycles"))
    # 1. RUL band + line + threshold lines
    fig.add_trace(go.Scatter(x=np.r_[upto.cycle, upto.cycle[::-1]], y=np.r_[upto.rul_hi, upto.rul_lo[::-1]],
                             fill="toself", fillcolor=BLUE_BAND, line=dict(width=0), hoverinfo="skip",
                             name="90% interval"), row=1, col=1)
    fig.add_trace(go.Scatter(x=upto.cycle, y=upto.rul_pred, mode="lines", line=dict(color=BLUE, width=2),
                             name="Predicted RUL",
                             customdata=np.c_[upto.rul_lo, upto.rul_hi, np.where(upto.trusted == 1, "trusted", "review")],
                             hovertemplate="cycle %{x}<br>RUL %{y:.0f} (%{customdata[0]:.0f}–%{customdata[1]:.0f})"
                                           "<br>%{customdata[2]}<extra></extra>"), row=1, col=1)
    review = upto[upto.trusted == 0]
    if len(review):
        fig.add_trace(go.Scatter(x=review.cycle, y=review.rul_pred, mode="markers", name="Sent to review",
                                 marker=dict(symbol="circle-open", size=8, color=BLUE, line=dict(width=1.5)),
                                 hoverinfo="skip"), row=1, col=1)
    for sev, y in THRESHOLDS:
        fig.add_hline(y=y, line=dict(color=STATUS[sev], width=1.5, dash="dash"), row=1, col=1,
                      annotation_text=f"{sev} ≤ {y}", annotation_position="top left",
                      annotation_font=dict(size=11))
    # 2. anomaly score
    fig.add_trace(go.Scatter(x=upto.cycle, y=upto.anomaly_score, mode="lines", line=dict(color=BLUE, width=2),
                             name="Anomaly score", showlegend=False,
                             hovertemplate="cycle %{x}<br>score %{y:.1f}<extra></extra>"), row=2, col=1)
    pers = upto[upto.anomaly_persistent == 1]
    if len(pers):
        fig.add_trace(go.Scatter(x=pers.cycle, y=pers.anomaly_score, mode="markers", name="Persistent anomaly",
                                 marker=dict(size=8, color=STATUS["P2"], symbol="diamond"),
                                 hovertemplate="cycle %{x}: persistent anomaly<extra></extra>"), row=2, col=1)
    # 3. sensors: z-scored against this engine's first 30 cycles so different units share one axis
    # same causal smoothing as preprocess.py, so the plot shows what the model sees
    r = raw[raw.cycle <= cycle]
    smooth = raw[sensors].ffill().rolling(CFG["preprocess"]["smooth_window"], min_periods=1).median()
    base = smooth[raw.cycle <= 30]
    z = ((smooth - base.mean()) / base.std().replace(0, 1))[raw.cycle <= cycle]
    for s in sensors:
        fig.add_trace(go.Scatter(x=r.cycle, y=z[s], mode="lines", line=dict(width=1.5), name=s, legendgroup="sensors",
                                 hovertemplate=f"{s}<br>cycle %{{x}}<br>%{{y:.1f}} σ<extra></extra>"), row=3, col=1)
    for row_i in (1, 2, 3):
        fig.add_vline(x=cycle, line=dict(color="rgba(128,128,128,0.6)", width=1), row=row_i, col=1)
    fig.update_layout(height=760, margin=dict(l=10, r=10, t=40, b=10), hovermode="x unified",
                      legend=dict(orientation="h", y=-0.06), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)",
                      colorway=["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"])
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(title_text="cycles", rangemode="tozero", row=1, col=1)
    fig.update_yaxes(title_text="σ", row=3, col=1)
    fig.update_xaxes(title_text="cycle", row=3, col=1)
    return fig


@st.fragment(run_every=RUN_EVERY)
def engine_view():
    units = q("SELECT DISTINCT unit FROM predictions ORDER BY unit").unit.tolist()
    if not units:
        st.info("No engines yet.")
        return
    top = st.columns([1, 2, 1])
    unit = top[0].selectbox("Engine", units, key="engine_unit")
    hist = get_store().engine_history(unit)
    raw = get_store().raw_history([unit])
    cmin, cmax = int(hist.cycle.min()), int(hist.cycle.max())
    follow = top[2].toggle("Follow latest cycle", value=True, key="engine_follow")
    cur = st.session_state.get("engine_cycle")
    if follow or cur is None or not cmin <= cur <= cmax:     # also resets when switching engines
        st.session_state.engine_cycle = cmax
    if cmin == cmax:
        cycle = cmax
        top[1].caption(f"Only cycle {cmax} so far")
    else:
        cycle = top[1].slider("Cycle", cmin, cmax, key="engine_cycle", disabled=follow)
    row = hist[hist.cycle <= cycle].iloc[-1]      # uploads may skip cycles: use the latest one at or before
    cycle = int(row.cycle)
    order = q("SELECT * FROM work_orders WHERE unit = ? AND status IN ('open','escalated')", (unit,))
    prediction_card(row, None if order.empty else order.iloc[0])

    default = [s for s in ["s_4", "s_7", "s_11", "s_12"] if s in signal_cols()]
    sensors = st.multiselect("Sensors", signal_cols(), default=default, max_selections=6, key="engine_sensors")
    st.plotly_chart(engine_figure(hist, raw, cycle, sensors or default), width="stretch",
                    config={"displaylogo": False})
    with st.expander("Table view"):
        cols = ["cycle", "rul_pred", "rul_lo", "rul_hi", "interval_width", "allowed_width", "anomaly_score",
                "anomaly_persistent", "trusted", "reason"]
        st.dataframe(hist[hist.cycle <= cycle][cols].round(2).iloc[::-1], hide_index=True, width="stretch")


with tab_engine:
    engine_view()


# ---------------------------------------------------------------- work orders
@st.fragment(run_every=RUN_EVERY)
def orders_view():
    orders = get_store().orders(open_only=False)
    open_ = orders[orders.status.isin(["open", "escalated"])].copy()
    st.subheader(f"Open work orders ({len(open_)})")
    if open_.empty:
        st.info("No open orders. Orders are created only from trusted predictions.")
    else:
        open_["sev_rank"] = open_.severity.map(RANK)
        open_ = open_.sort_values(["sev_rank", "rul_pred"])
        st.dataframe(pd.DataFrame({
            "ID": open_.id, "Engine": open_.unit, "Severity": open_.severity.map(SEV_LABEL),
            "Status": open_.status, "At cycle": open_.cycle, "RUL": open_.rul_pred.round(0).astype(int),
            "90% range": [f"{a:.0f}–{b:.0f}" for a, b in zip(open_.rul_lo, open_.rul_hi)],
            "Action": open_.action, "Created (UTC)": short_ts(open_.created_at),
            "Updated (UTC)": short_ts(open_.updated_at),
        }), hide_index=True, width="stretch")
    closed = orders[orders.status == "closed"]
    if len(closed):
        with st.expander(f"Closed orders ({len(closed)})"):
            st.dataframe(closed.drop(columns=["rul_lo", "rul_hi"]), hide_index=True, width="stretch")
    with st.expander("Order history (audit trail)"):
        ev = get_store().events()
        st.dataframe(ev.iloc[::-1], hide_index=True, width="stretch")


def close_order_form():
    open_ = get_store().orders(open_only=True)
    if open_.empty:
        return
    with st.form("close_order"):
        st.markdown("**Technician: close an order**")
        c = st.columns([2, 3, 1])
        oid = c[0].selectbox("Order", open_.id.tolist(),
                             format_func=lambda i: f"#{i} · engine {int(open_.set_index('id').unit[i])} · "
                                                   f"{open_.set_index('id').severity[i]}")
        note = c[1].text_input("Note", "inspection done")
        if c[2].form_submit_button("Close"):
            get_store().close_order(int(oid), note)
            st.success(f"Order #{oid} closed.")


with tab_orders:
    orders_view()
    close_order_form()


# ---------------------------------------------------------------- model & monitoring
@st.cache_data(ttl=15)
def mlflow_state():
    from src.registry import production_version, setup_mlflow
    import mlflow

    client = setup_mlflow(CFG)
    mv = production_version(client, CFG)
    runs = mlflow.search_runs(experiment_names=[CFG["mlflow"]["experiment"]], order_by=["start_time DESC"])
    versions = client.search_model_versions(f"name='{CFG['mlflow']['model_name']}'")
    vt = pd.DataFrame([{"version": int(v.version), "run_id": v.run_id,
                        "decision": v.tags.get("decision", "initial train"),
                        "reason": v.tags.get("decision_reason", "")} for v in versions])
    return (None if mv is None else int(mv.version)), runs, vt


def model_view():
    try:
        prod, runs, vt = mlflow_state()
    except Exception as e:      # dashboard must still work if MLflow is unavailable
        st.error(f"MLflow not available: {e}")
        return
    c = st.columns(3)
    c[0].metric("Production model", f"v{prod}" if prod else "none")
    if prod and not vt.empty:
        prow = vt[vt.version == prod].iloc[0]
        r = runs[runs.run_id == prow.run_id]
        subsets = r["params.train_subsets"].iloc[0] if len(r) and "params.train_subsets" in r else "?"
        c[1].metric("Trained on", subsets)
        rm = r.get("metrics.challenger_all_rmse", pd.Series([np.nan])).iloc[0] if len(r) else np.nan
        if pd.isna(rm) and len(r):
            rm = r.get("metrics.test_rmse", pd.Series([np.nan])).iloc[0]
        c[2].metric("Validation RMSE", f"{rm:.2f}" if pd.notna(rm) else "—")

    st.subheader("Drift status")
    ds = drift_status()
    if ds is None:
        st.info("Not checked yet. Run `python -m src.monitor`.")
    else:
        icon = "⛔" if ds.get("stale") else ("⚠" if ds.get("status") == "warning" else "✅")
        st.markdown(f"{icon} **{ds.get('status', '?').upper()}**, stale = {ds.get('stale')} · checked "
                    f"{ds.get('checked_at', '?')} · {ds.get('engines', '?')} engines, {ds.get('rows', '?')} rows")
        st.caption(ds.get("reason", ""))
        if ds.get("per_sensor"):
            ps = pd.DataFrame(ds["per_sensor"]).T.sort_values("psi", ascending=False).round(3)
            st.dataframe(ps.rename(columns={"psi": "PSI", "ks": "KS"}), width="content")
    if st.button("Run drift check now"):
        from src.monitor import check
        with st.spinner("Checking stored readings…"):
            rep = check(CFG)
        st.toast(f"Drift: {rep['status']}")
        st.rerun()

    st.subheader("Model versions")
    if not vt.empty:
        vt = vt.sort_values("version", ascending=False)
        vt["production"] = np.where(vt.version == prod, "★ production", "")
        st.dataframe(vt[["version", "production", "decision", "reason"]], hide_index=True, width="stretch")

    st.subheader("MLflow runs")
    if runs.empty:
        st.info("No runs yet.")
        return
    keep = {"tags.mlflow.runName": "run", "start_time": "started", "tags.decision": "decision",
            "params.train_subsets": "train data", "metrics.test_rmse": "test RMSE (FD001)",
            "metrics.test_coverage": "coverage", "metrics.challenger_all_rmse": "challenger RMSE (val)",
            "metrics.production_all_rmse": "production RMSE (val)", "metrics.challenger_all_coverage": "challenger cov."}
    view = runs[[k for k in keep if k in runs.columns]].rename(columns=keep)
    num = view.select_dtypes("number").columns
    view[num] = view[num].round(3)
    st.dataframe(view, hide_index=True, width="stretch")
    st.caption("Full details: `mlflow ui --backend-store-uri sqlite:///artifacts/mlflow.db`")


with tab_model:
    model_view()
