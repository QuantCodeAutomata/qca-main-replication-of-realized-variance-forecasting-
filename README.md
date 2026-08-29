# Realized Variance Forecasting with Intraday Decomposition and Forecast Reconciliation

This project investigates whether decomposing realized variance (RV) into intraday
components—semi-variances and partial variances—and then forecasting each component
separately before recombining (forecast reconciliation) improves upon direct RV forecasts.

## Project Overview

Realized variance is computed from high-frequency (1-minute) intraday returns as
`RV_t = sum(r_{i,t}^2)`. The decompositions studied are:

- **Semi-variances**: split RV into positive (`SV⁺`) and negative (`SV⁻`) components
  based on the sign of each intraday return.
- **Partial variances**: split RV into three bins (`PV1`, `PV2`, `PV3`) based on
  within-day empirical quantiles of standardized returns (α₁=0.10, α₂=0.75).

The additive identities `SV⁺ + SV⁻ = RV` and `PV1 + PV2 + PV3 = RV` allow direct
coherence constraints for forecast reconciliation.

## Universe

27 assets: the DJIA index (proxied by the DIA ETF) plus 26 current DJIA constituents:
`AAPL, AMGN, AXP, BA, CAT, CSCO, CVX, DIS, GS, HD, HON, IBM, INTC, JNJ, JPM, KO,
MCD, MMM, MRK, MSFT, NKE, PG, UNH, VZ, WBA, WMT`

## Repository Structure

```
.
├── data/
│   ├── __init__.py
│   ├── fetch_data.py       # Massive API data download
│   └── <ticker>_1min.parquet   # raw 1-min OHLCV bars (gitignored)
├── src/
│   ├── __init__.py
│   ├── utils.py            # trading calendars, return computation, rolling windows
│   └── realized_measures.py  # RV, semi-variances, partial variances
├── exp/                    # experiment scripts (exp_1.py, exp_2.py, ...)
├── tests/                  # unit and integration tests
├── results/                # model outputs, forecasts (gitignored)
├── AGENTS.md               # project knowledge base for AI agents
└── README.md
```

## Setup

### 1. Install dependencies

```bash
pip install pandas numpy pandas_market_calendars pyarrow
pip install massive          # Massive Financial Data API client
```

### 2. Set API key

```bash
export MASSIVE_TOKEN="your_api_key_here"
```

### 3. Fetch data

```bash
# Smoke test: 2 months of AAPL 1-min bars
python data/fetch_data.py

# Fetch full universe (adjust dates as needed)
python - <<'EOF'
from data.fetch_data import fetch_all_universe
fetch_all_universe("2020-01-01", "2024-12-31", "data/")
EOF
```

## Experiments

### Experiment 1 — Direct vs. Reconciled Forecasts (Semi-variances)

Compare HAR forecasts of `RV` directly against reconciled forecasts built by
forecasting `SV⁺` and `SV⁻` separately then summing. Evaluate at horizons h=1, 5, 22.

### Experiment 2 — Time-block Decomposition with Partial Variances

Divide the trading day into 5 equal blocks of 78 minutes. Within each block compute
block-level partial variances using the same daily quantile thresholds. Forecast each
block component and reconcile to obtain an RV forecast.

### Experiment 3 — Cross-asset Forecast Reconciliation

Exploit the cross-sectional structure of the 26 DJIA constituents to reconcile
individual stock RV forecasts with the DJIA index (DIA) RV forecast.

## Key Design Choices

- **Quantile method**: `numpy.quantile` with `method='midpoint'` for within-day
  empirical quantiles (consistent, symmetric treatment of ties).
- **DJIA proxy**: DIA ETF used as a tradeable proxy for the DJIA index.
- **Complete-day filter**: Only calendar days with exactly 390 one-minute observations
  are retained (full NYSE session, 09:30–16:00).
- **Rolling window**: 1007 trading-day estimation window (~4 years), minimum 3880
  out-of-sample forecast origins, 21-day reserve so h=22 targets are always available.
