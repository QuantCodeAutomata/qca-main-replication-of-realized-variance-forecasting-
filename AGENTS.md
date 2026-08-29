# AGENTS.md — Project Knowledge Base

This file captures key design decisions, conventions, and implementation details
for the Realized Variance Forecasting project.  Update it whenever a significant
decision is made or a new pattern is established.

---

## Project Goal

Forecast daily realised variance (RV) for DJIA constituents using intraday
decompositions (semi-variances, partial variances, time-block decompositions)
and evaluate whether forecast reconciliation improves out-of-sample accuracy.

---

## Repository Layout

```
.
├── data/
│   ├── __init__.py
│   ├── fetch_data.py          # Massive API downloader
│   └── <TICKER>_1min.parquet  # raw 1-min OHLCV (gitignored)
├── src/
│   ├── __init__.py
│   ├── utils.py               # calendar, returns, rolling windows, HAR lags
│   └── realized_measures.py   # RV, SV, PV, block measures
├── exp/                        # experiment scripts (exp_1.py, exp_2.py, …)
├── tests/                      # pytest test suite
├── results/                    # model output / forecasts (gitignored)
├── AGENTS.md                   # ← this file
└── README.md
```

---

## Universe & Tickers

| Logical name | Download ticker | Notes                                    |
|--------------|-----------------|------------------------------------------|
| DJIA         | DIA             | DIA ETF used as proxy for the DJIA index |
| AAPL … WMT   | same as logical | 26 current DJIA constituents             |

**Important**: `UNIVERSE` in `data/fetch_data.py` uses the **download** ticker
(`DIA`, not `DJIA`).  The `TICKER_MAP` dict maps logical → download names when
needed.  Experiment scripts should use `'DIA'` when loading parquet files.

---

## Data Pipeline

### 1. Download

```python
from data.fetch_data import fetch_intraday_1min, fetch_all_universe

fetch_intraday_1min('AAPL', '2018-01-01', '2023-12-31', data_dir='data/')
fetch_all_universe('2018-01-01', '2023-12-31', data_dir='data/')
```

- Uses Massive `RESTClient.list_aggs(timespan='minute', multiplier=1)`.
- Paginates in **30-calendar-day chunks** to respect API row limits.
- Up to **5 retries** per chunk with exponential back-off (base 2 s).
- Output: `data/{TICKER}_1min.parquet` (snappy-compressed, pyarrow engine).
- Index: timezone-naive `America/New_York` local timestamps.
- Columns: `ticker, open, high, low, close, volume` (all float64 except ticker).
- De-duplicates overlapping bars at chunk boundaries.

### 2. Filter complete days

```python
from src.utils import filter_complete_days
df = filter_complete_days(df_1min, n_minutes=390)
```

Keeps only dates with **exactly 390** 1-minute bars (standard NYSE session
09:30–16:00).  Drops early-close days, data gaps, extended-hours leakage.

### 3. Compute intraday returns

```python
from src.utils import compute_intraday_returns
ret_df = compute_intraday_returns(df)
```

- Log returns: `r_{i,t} = log(close_{i,t}) - log(close_{i-1,t})`.
- **Overnight return excluded**: the first bar of each day is set to NaN and
  dropped.  Each complete day contributes **389** returns (bars 2-390).
- Output columns: `['date', 'minute_idx', 'return']`.
  - `minute_idx` is 0-based within each day (0 = first **kept** return).
- Index: original DatetimeIndex.

---

## Realized Measures (`src/realized_measures.py`)

### Input contract

All functions accept `returns_df` with columns `['date', 'minute_idx', 'return']`
(or at minimum `['date', 'return']` for the non-block functions).

### Functions

| Function                    | Output columns                                  |
|-----------------------------|-------------------------------------------------|
| `compute_rv`                | `RV` (Series)                                   |
| `compute_semi_variances`    | `SV_pos`, `SV_neg`                              |
| `compute_partial_variances` | `PV1`, `PV2`, `PV3`                             |
| `build_daily_measures`      | `RV`, `SV_pos`, `SV_neg`, `PV1`, `PV2`, `PV3`  |
| `compute_time_block_measures` | MultiIndex: (T1…T5) × (w, SV_pos, SV_neg, PV1, PV2, PV3) |

### Additive identities (validated to 1e-10)

- `SV_pos + SV_neg = RV`
- `PV1 + PV2 + PV3 = RV`
- `Σ_k w_k = RV` (time-block totals sum to daily RV)

---

## Key Design Choices

### Quantile method: `method='midpoint'`

```python
np.quantile(z, alpha, method='midpoint')
```

Used consistently for within-day empirical quantiles in `compute_partial_variances`
and `compute_time_block_measures`.

**Why midpoint?**  The 'midpoint' interpolation returns the average of the two
adjacent order statistics when the theoretical quantile falls between data
points.  This gives symmetric, continuous estimates and avoids the directional
bias of 'lower'/'higher'.  It is the most common choice in financial econometrics
textbooks and is equivalent to the Type 5 quantile estimator in R.

Requires **NumPy ≥ 1.22** (when the `method` keyword was introduced).

### Partial variance quantile bins (α₁=0.10, α₂=0.75)

The thresholds deliberately deviate from the symmetric (0.10, 0.90) choice:

- α₂ = 0.75 (not 0.90): captures the upper-tail partial variance over a
  narrower range so that bins 1 and 3 together hold ≈35% of observations
  and bin 2 holds ≈65%.  This asymmetry is intentional—it separates the
  left-tail crash risk (bin 1) from the central mass (bin 2) and the upper
  tail (bin 3) in a way that gives statistically stable estimates.
- All thresholds are computed **within** each day (not globally), so they
  adapt to daily volatility regimes.

### N=390 vs N=389

- The NYSE session has 390 one-minute bars per day.
- After excluding the overnight return (first bar), each day has **389**
  intraday returns.
- The standardisation denominator `N` in `_daily_quantile_thresholds` uses
  `len(r)` (actual return count, ≈389) rather than 390.
- The spec's "N=390" is a theoretical shorthand; using the actual count is
  more correct and avoids a systematic bias in σ̂.

### Time-block assignment

```python
block_size = 390 // n_blocks  # = 78 for n_blocks=5
block_k = minute_idx // block_size  # for k = 0,1,2,3
# last block absorbs remainder: minute_idx >= 4 * 78 = 312
```

Blocks T1–T4 each have 78 returns.  Block T5 has 77 returns (remainder of
389 returns after 4 × 78).  The daily quantile thresholds are computed from
all 389 returns and then applied uniformly to block returns.

### DJIA proxy: DIA ETF

The DJIA is a price-weighted index and its futures have different tick
structures.  DIA (SPDR Dow Jones Industrial Average ETF Trust) is highly
liquid and provides a good return proxy.  All parquet files and results
referencing the index use the ticker `'DIA'`.

---

## Rolling Estimation Windows (`src/utils.py`)

```
rolling_window_dates(all_dates, window_size=1007, min_oos_size=3880, reserve_days=21)
```

- **window_size=1007** ≈ 4 years of trading days.
- **min_oos_size=3880** forecast origins generated (rolling by 1 day each).
- **reserve_days=21** dates at the tail are never forecast origins, ensuring
  that multi-step targets up to h≈21–22 are available for the last origin.
- Requires: `len(all_dates) ≥ 1007 + 3880 + 21 = 4908` trading days.
- Returns list of `(train_start, train_end, forecast_date)` tuples.

---

## HAR Model Features

```python
make_har_features(series, date)
# → {'lag1': ..., 'lag5': ..., 'lag22': ...}
```

Standard Corsi (2009) HAR-RV lags computed from history **strictly before**
the forecast date:
- `lag1`  : RV on the most recent past day
- `lag5`  : Mean RV over the 5 most recent past days  (≈ weekly)
- `lag22` : Mean RV over the 22 most recent past days (≈ monthly)

---

## Dependencies

| Package                  | Version  | Purpose                              |
|--------------------------|----------|--------------------------------------|
| `numpy`                  | ≥ 1.22   | Quantile with `method` kwarg         |
| `pandas`                 | ≥ 1.3    | DataFrames, DatetimeIndex            |
| `pandas_market_calendars`| any      | NYSE trading calendar                |
| `pyarrow`                | any      | Parquet I/O                          |
| `massive`                | any      | Massive Financial Data REST client   |

---

## Environment Variables

| Variable        | Purpose                                |
|-----------------|----------------------------------------|
| `MASSIVE_TOKEN` | API key for the Massive REST client    |

---

## Testing

Run the test suite from the project root:
```bash
pytest tests/ -v
```

Tests live in `tests/`.  Use real data objects rather than mocks wherever
possible; mock only the external Massive API calls.

---

## HAR Models (`src/har_models.py`)

### Core primitives
| Function | Purpose |
|---|---|
| `make_har_target(series, h)` | Forward h-period average: `series.rolling(h).mean().shift(-(h-1))` |
| `make_har_regressors(series, date_index)` | Build `[const, lag1, lag5, lag22]` from `series.shift(1)` |
| `fit_har_ols(X, y)` | Statsmodels OLS; returns `{coef, residuals, fitted}` |
| `forecast_har(model_params, X_forecast)` | Dot product of regressor row with coefficients |

### Rolling forecast convention
- **Direct** multi-step estimation: a **separate OLS** is fitted per horizon h.
- Training window: 1007 days; rolling forward one day at a time.
- `rolling_har_forecast` → `{'forecasts': {h: Series}, 'residuals': {h: Series}}`
- `residuals[h]` = in-sample OLS residuals from the **initial** training window; used for fixed covariance estimation in reconciliation.
- `rolling_sv_direct_forecast` / `rolling_pv3_direct_forecast` delegate to the general `rolling_direct_forecast(target_series, regressor_dict, …)`.

### Regressor conventions
- SV model: `RV_target ~ const + SV+_{t-1} + SV-_{t-1} + RV5 + RV22`
- PV3 model: `RV_target ~ const + PV1_{t-1} + PV2_{t-1} + PV3_{t-1} + RV5 + RV22`
- All lag-1 regressors are passed to `rolling_direct_forecast` **pre-shifted** (`series.shift(1)`); the function adds only a constant, no extra shift.

---

## Forecast Reconciliation (`src/reconciliation.py`)

### Hierarchy matrices

| Hierarchy | n_bottom | n_total | S shape | A shape | C shape |
|---|---|---|---|---|---|
| SV  (RV = SV+ + SV-) | 2 | 3 | (3,2) | (1,2) | (1,3) |
| PV3 (RV = PV1+PV2+PV3) | 3 | 4 | (4,3) | (1,3) | (1,4) |
| Grouped K×M | K*M | 1+K+M+K*M | (n_total, K*M) | (1+K+M, K*M) | (1+K+M, n_total) |

- `S = [A; I_b]` (summation rows on top, identity for bottom nodes).
- `C = [I_m | -A]` encodes coherency constraints.

### MinT formula (numerical implementation)
1. Cholesky-factor **W**: `cho_W = cho_factor(W)`
2. Solve `W @ V = S` → `V = cho_solve(cho_W, S)` — shape (n_total, n_bottom)
3. Form `M = S' @ V` — shape (n_bottom, n_bottom)
4. Cholesky-factor **M**: `cho_M = cho_factor(M)`
5. Solve `M @ G = V'` → `G = cho_solve(cho_M, V.T)` — shape (n_bottom, n_total)
6. `y_tilde = S @ G @ y_hat` — reconciled vector, guaranteed coherent

### Covariance estimators
- **Shrinkage**: `sklearn.covariance.LedoitWolf` (analytical λ, positive-definite).
- **HAC**: Bartlett kernel; auto bandwidth = `int(4*(T/100)^(2/9))`; symmetrised.

### Rolling reconciliation convention
- `rolling_reconciled_forecast` accepts `residuals_panel[h]` as a DataFrame (index=training dates, columns=hierarchy nodes).
- If `len(residuals) ≥ window_size`, a **rolling** window of residuals is used per forecast step; otherwise, a **fixed** W estimated from all available residuals is used.
- Coherency is enforced by the MinT formula itself; use `_verify_reconciliation` to assert this in tests.

---

## Evaluation (`src/evaluation.py`)

### Loss functions
- **MSE**: `mean((realized - forecast)^2)` — returns `float`.
- **QLIKE**: `mean(r/f - log(r/f) - 1)` — returns `{'qlike': float, 'n_floored': int}`; forecasts below `floor=1e-12` are clipped and a `RuntimeWarning` is emitted.
- `compute_losses` returns `{'mse', 'qlike', 'n_floored'}`.

### Diebold-Mariano test
- Loss differential: `d_t = L(e1_t) - L(e2_t)`.
- Variance: NW with `lags = max(h-1, 0)` (`newey_west_variance`); for `h=1` uses population variance (`ddof=0`).
- `alternative='less'` → H1: model 1 has lower loss → left-tail p-value via `scipy.stats.norm.cdf(stat)`.
- Returns `{'statistic', 'pvalue', 'reject_5pct', 'loss_diff_mean'}`.

### Model Confidence Set
- **T_max statistic**: `max_i(d_bar_i / se_i)` where `d_bar_i = mean(L_i) - mean(L_avg)`.
- Bootstrap: circular block bootstrap (`block_length=22`); H0-centring by subtracting `d_bar_i`.
- Elimination: worst model (highest t-stat) removed when p-value < alpha; p-values monotone-accumulated via `max` across steps.
- Default: `alpha=0.20` → 80% MCS.
- Returns `{'pvalues': (n_models,), 'included_80pct': bool array}`.

### Summary utilities
- `geometric_mean`: log-space arithmetic for ratio aggregation.
- `compute_relative_losses`: model_loss / benchmark_loss per metric.
- `summarize_cross_section`: MultiIndex DataFrame `(metric, horizon)` × model with geometric means across stocks.

---

## Experiment Scripts (`exp/`)

| File | Purpose |
|---|---|
| `exp1_main_replication.py` | Baseline: HAR, SV-direct, PV3-direct, BU, MinT-shrinkage |
| `exp2_grouped_decomposition.py` | Grouped time×SV and time×PV3 hierarchies (18 / 24 nodes) |
| `exp3_subsample_robustness.py` | Subsample and regime-stability robustness checks |
| `exp4_pv_star.py` | PV(3)* with periodicity filtering + BPV-standardised quantiles |
| `exp5_decomposition_optimality.py` | Grid search over (α₁,α₂) thresholds and number of components g |

### Smoke-test parameters (all experiments)
- `N_DAYS=500`, `WINDOW_SIZE=200`, `N_OOS=100`, `RESERVE=21`, `HORIZONS=[1,5,22]`
- `N_ASSETS=3` (exp2 only)

### Synthetic data generator (`generate_synthetic_intraday_returns`)
- Shared across exp2/exp4/exp5; GARCH(1,1)-like daily variance path
- U-shape periodicity profile: `1.5 - cos(2π·i/(N−1))`, normalised to mean 1
- `minute_idx` runs 0..389 (390 returns per day, no overnight excluded)

---

## Grouped Hierarchy (`build_grouped_hierarchy_matrices`)

### Node ordering (time_blocks=K, n_decomp=M)
| Slice | Content |
|---|---|
| row 0 | Top node (grand total) |
| rows 1..K | Time-block marginals T1..TK |
| rows K+1..K+M | Decomposition marginals D1..DM |
| rows K+M+1..K+M+K·M | Bottom cells (T1D1, T1D2, ..., TKDM) — decomp is *fast* index |

### Bottom series ordering for exp2
- time×SV : `T1_SV_pos, T1_SV_neg, T2_SV_pos, ..., T5_SV_neg`  (10 series)
- time×PV3: `T1_PV1, T1_PV2, T1_PV3, T2_PV1, ..., T5_PV3`       (15 series)

### `run_grouped_rolling_forecast` design
1. Derive upper-level node series by aggregating bottom via `A` matrix.
2. Fit own-series `rolling_har_forecast` for **all** n_total nodes.
3. BU top = `A[0] @ bottom_forecasts` (all-ones row).
4. Estimate fixed W from initial-window residuals (Ledoit-Wolf shrinkage).
5. Apply `reconcile_forecasts` per forecast origin.
6. `group_matrix.get('n_upper', n_total - n_bottom)` — works for both
   `build_hierarchy_matrices` and `build_grouped_hierarchy_matrices` output.

---

## PV(3)* (`exp4_pv_star.py`)

### Algorithm
1. Estimate periodicity profile from training window: `|r|.mean(axis=0)`, normalised.
2. Filter: `r_f = r / profile`.
3. BPV on filtered returns: `mu1^{-2} * Σ |r_f_i| * |r_f_{i-1}|`.
4. Scale: `σ_t = sqrt(BPV_t / N)`.
5. Standardise: `z_i = r_f_i / σ_t`.
6. Normal quantile thresholds: `q1 = norm.ppf(α₁)`, `q2 = norm.ppf(α₂)`.
7. Classify **raw** squared returns by z-bin → PV1*, PV2*, PV3*.
8. Additivity: PV1* + PV2* + PV3* = RV_t (validated to 1e-10).

### Rolling no-look-ahead construction
- Profile re-estimated for each rolling window position.
- Training data (`all_dates[:window_size]`) classified with the initial profile.
- OOS dates classified with the profile from the window ending just before them.

---

## Generalised PV-g (`exp5_decomposition_optimality.py`)

### `compute_pv_g(returns_df, cutoffs)`
- `cutoffs`: list of g-1 quantile levels (strictly increasing, in (0,1)).
- Uses `np.quantile(z, alpha, method='midpoint')` — consistent with core module.
- Returns DataFrame with columns `PV_1, ..., PV_g`; additivity validated.

### Threshold grid loop
- Skips invalid pairs where `alpha1 >= alpha2`.
- All 20 valid pairs from `ALPHA1_GRID × ALPHA2_GRID` are iterated (4×5=20).

---

## Test Suite (`tests/`)

| File | Tests | Key coverage |
|---|---|---|
| `test_realized_measures.py` | 15 | RV, SV, PV additivity; time-block measures |
| `test_har_models.py` | 10 | Target construction, regressors, OLS fit, forecast |
| `test_reconciliation.py` | 15 | Hierarchy matrices, MinT coherence, BU, shrinkage/HAC |
| `test_evaluation.py` | 20 | MSE, QLIKE, NW variance, DM test, MCS, geometric mean |

### Critical fixes from spec
1. `test_har_target_h1`: `== 100` (not 99) — `rolling(1).mean().shift(0)` = all values kept.
2. `test_compute_relative_losses`: keys are `'rmse'`/`'rqlike'` (lowercase) — matches
   `compute_relative_losses` implementation.
3. `test_newey_west_variance_iid`: `newey_west_variance` returns σ² (process variance),
   not σ²/T; compare to `np.var(x, ddof=0)`, not `np.var(x, ddof=1)/len(x)`.

---

## Common Pitfalls

1. **Don't pass `'DJIA'` as the ticker** to `fetch_intraday_1min` or
   `load_intraday_1min`—use `'DIA'`.
2. **Don't call `compute_intraday_returns` on unfiltered data**—run
   `filter_complete_days` first to ensure 390 bars/day.
3. **`returns_df` passed to realized-measure functions must be single-asset**.
   Filter to one ticker before groupby operations.
4. **`make_har_features` needs ≥ 22 historical observations**; ensure the
   training window is at least 22 days before the first forecast date.
5. **NumPy < 1.22** does not support `method='midpoint'` in `np.quantile`;
   use `interpolation='midpoint'` on older environments (deprecated in 1.22).
