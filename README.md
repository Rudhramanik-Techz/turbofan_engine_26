# TRUST-RUL: remaining useful life you can act on

Predictive maintenance for turbofan engines (NASA C-MAPSS) that only acts on a prediction when it
can be trusted. Each prediction comes with a calibrated interval and data-quality checks. A
rule-based agent turns the trusted ones into work orders and sends the rest to human review with
a recorded reason. A drift monitor and a retraining loop keep the model current.

```
 sensor rows ──► ingest ──► preprocess ──► anomaly + RUL ──► reliability ──► triage ──► SQLite ──► dashboard
 (replay or     validate   causal         Mahalanobis      width + data    P1/P2/P3   predictions,
  data/incoming)           features       LightGBM +       quality +       work       orders,
                           (same code     adaptive         drift flag      orders     audit trail
                           as training)   conformal
                                                    ▲                                    │
                         monitor (PSI/KS) ──► stale ┘   retrain ──► compare ──► promote / reject (MLflow)
```

## Quick start

```powershell
cd trust_rul
python -m venv .venv
.\.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt     # runtime; add requirements-dev.txt for tests + notebook

python run_demo.py --data-dir C:\Users\<you>\Downloads   # first run: copies the C-MAPSS files in
```

`run_demo.py` runs the whole loop in one command. The full demo takes about 15 minutes; `--fast`
takes about 8:

1. **Ingest**: validate FD001 (100 train, 100 test, 100 RUL values) and the FD003 files.
2. **Train**: fit, calibrate and evaluate, then register in MLflow as version 1, set as Production.
3. **Dashboard**: start Streamlit at http://localhost:8501 and open it.
4. **Replay**: stream the FD001 test engines cycle by cycle through `run_pipeline`.
5. **Drift**: stream FD003 engines, which have a fan fault the model has never seen. The monitor flags the model as stale, and every prediction goes to review.
6. **Retrain**: train on FD001 + FD003 and compare with Production. Promote or reject, and log the decision in MLflow.
7. **Recover**: stream more FD003 engines. The new Production model scores them, and its predictions are trusted again.

Options: `--fast`, `--no-dashboard`, `--no-browser`, `--no-fresh` (keep existing runs and models), `--delay 0.5`.
By default the demo starts fresh: it deletes generated state (the MLflow store, models, SQLite store and drift
status) so that its retrain competes with its own version 1.

**Data:** download the C-MAPSS turbofan files (`train_FD00x.txt`, `test_FD00x.txt`, `RUL_FD00x.txt`).
The project uses FD001 for training and FD003 for the drift and retrain scenario. You can also copy them
in by hand: FD001 to `data/raw/`, FD003 to `data/holdout_fd003/`.

## Running the parts

| What | Command |
|---|---|
| Validate the data | `python -m src.ingest` |
| Fit the preprocessing only | `python -m src.preprocess` |
| Train, evaluate and register | `python -m src.train` |
| Batch triage over the test set | `python -m src.triage` |
| **Score a new sensor file** | `python -m src.pipeline score new_data.txt` |
| Live replay | `python -m src.pipeline replay [--delay 0.2] [--units 1 2 3]` |
| Watch `data/incoming/` | `python -m src.pipeline watch` |
| Simulate a sensor upload | `python -m src.pipeline drop --unit 7 --cycles 1 80` |
| Drift check | `python -m src.monitor` (stored readings) or `--subset FD003 --no-write` |
| Retrain | `python -m src.retrain` (FD001 + FD003) or `--old-only` |
| Dashboard | `streamlit run app/dashboard.py` |
| MLflow UI | `mlflow ui --backend-store-uri sqlite:///artifacts/mlflow.db` |
| Tests | `pip install -r requirements-dev.txt`, then `python -m pytest -q` |

Replay and watch both call the same `Pipeline.run()`. A file dropped into `data/incoming/` is
validated; a bad file goes to `rejected/` with an `.error.txt` and never reaches the model. A good
file is appended to the engine's stored history and scored, then moved to `processed/`.

## Results (FD001, last observed cycle of each of the 100 test engines)

| Model | RMSE | PHM08 score |
|---|---|---|
| **LightGBM** | **12.19** | **214.5** |
| Random Forest | 13.48 | 256.7 |
| Ridge | 16.61 | 407.1 |

- **Interval:** the 90% adaptive conformal interval covers 95% of test engines, and 90–95% across
  calibration splits. It is about 11–16 cycles wide when RUL is 50 or less, and about 75–80 cycles
  wide early in life.
- **Anomaly detector:** it flags 20 of 20 calibration engines, a median of 72 cycles before failure,
  with a false-alarm rate of 0.87% on healthy cycles.
- **Drift and retrain:** FD003 drives the FD001 model to RMSE 21.2 with 71% coverage. After
  retraining on FD001 + FD003, FD003 RMSE is 13.1 with 91% coverage, and FD001 moves from 12.2 to
  12.6, inside the 1.0 tolerance, so the model is promoted. Retraining on FD001 alone is rejected.

## Design decisions

**Leakage-free features, one code path.** `preprocess.transform()` is the only feature code. It
forward-fills within each engine, applies a causal 5-cycle rolling median, and builds rolling
mean, std and slope over 5, 10 and 30 past cycles. Tests truncate every engine at cycle *t* and
check that its features are identical to the full run. Another test streams engines one cycle
at a time through the live pipeline and checks that the predictions equal the batch predictions
to within 1e-9.

**Reproducible column drop.** A column is dropped if it has 2 or fewer distinct values in the
training engines. On FD001 that removes exactly s1, s5, s6, s10, s16, s18, s19 and setting 3.
A standard-deviation cutoff would also drop s8 and s13, which have a tiny std but a real trend.

**Engine-level split.** The 100 training engines are split 80/20 by engine ID. The 20
calibration engines are never seen by the RUL model, the scaler or the anomaly covariance.

**Adaptive conformal interval.** With a plain [pred − q, pred + q], every interval has the same
width, so a width-based trust check could never tell predictions apart. Here a second LightGBM
estimates the error size σ(x) from out-of-fold residuals. The interval is pred ± q·σ(x), with q
calibrated on the held-out engines.

The point model predicts RUL capped at 125. The interval is calibrated against the *actual*
remaining life, clipped at 150 (`conformal.interval_cap`). Without that, short-history engines got
tight intervals around 125 and test coverage was only 80%.

**Trust rule.** A prediction is trusted only if all of these hold:
- interval width ≤ max(20, 0.6 × predicted RUL);
- at least 5 cycles of history, starting from cycle 1;
- 10% or less missing sensor values over the last 10 cycles;
- no sensor beyond ±6σ of training;
- the model is not marked stale.

Otherwise the prediction goes to review, and the reason is stored with it. In practice everything
near failure is trusted, and the cases in review are almost all healthy engines with wide intervals.

**Triage agent.** Plain Python rules from `config/triage_rules.yaml`:
- P1: RUL ≤ 20.
- P2: RUL ≤ 50 and a persistent anomaly.
- P3: RUL ≤ 100, or an anomaly alone.

Only trusted predictions create or escalate orders. There is one open order per engine, enforced
by a unique index in SQLite. Orders escalate when severity rises and are never downgraded. Every
change is written to `order_events`.

**Drift that ignores normal ageing.** Raw sensor levels shift as engines age, so plain PSI flagged
FD001's *own* test set, whose engines are cut off young, as drifted. The monitor instead compares
each sensor's deviation from that engine's healthy baseline, within age bands, against every
training population. It reports stale only if median PSI > 0.25 **and** median KS > 0.15.

**Promotion rule.** The challenger must meet all three conditions; otherwise Production is kept and the rejection is logged:
- beat Production's RMSE on all validation engines combined;
- not regress by more than 1.0 RMSE on any single subset;
- keep coverage at 85% or more.

Every retrain recalibrates q, because the intervals are only valid for the data they were
calibrated on.

## Project layout

```
config/pipeline.yaml        windows, RUL cap, conformal, reliability, monitor and retrain settings
config/triage_rules.yaml    P1/P2/P3 rules and escalation policy
data/raw/                   FD001 train/test/RUL
data/holdout_fd003/         FD003, used for the drift and retrain scenario
data/incoming/              watch-mode inbox (processed/ and rejected/ are created on use)
src/ingest.py               read and validate files
src/preprocess.py           causal cleaning and features, used for training and serving
src/models.py               anomaly detector, RUL bundle, adaptive conformal interval, metrics
src/train.py                split, fit, calibrate, evaluate, log to MLflow
src/registry.py             MLflow pyfunc model, registry, Production alias
src/reliability.py          trust check
src/triage.py               rule-based agent
src/store.py                SQLite: sensor readings, predictions, work orders, events
src/pipeline.py             run_pipeline, replay, watch, drop
src/monitor.py              drift check (PSI/KS)
src/retrain.py              retrain, compare, promote or reject
app/dashboard.py            Streamlit dashboard
notebooks/01_eda.ipynb      the analysis behind the config values
tests/                      leakage, ingest, models, triage, pipeline, monitor and retrain, dashboard
run_demo.py                 the whole loop in one command
```

## Limitations

- The intervals have marginal coverage over engines like the calibration set. They are not
  guaranteed per engine, and they are only as good as the calibration engines are representative.
- P1 uses the point prediction. On FD001, 5 of the 16 engines with a true RUL of 20 or less are
  only P2: their prediction is 21–27, although the lower bound of each interval is 20 or less.
  Basing P1 on the lower bound would be the more conservative rule.
- Drift can only be detected once the new fault mode has developed. FD003 engines look normal for
  their first 50 or so cycles.
- In the replay, timestamps are wall-clock times, not flight times.
