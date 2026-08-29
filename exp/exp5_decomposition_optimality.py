"""
exp5_decomposition_optimality.py

Decomposition optimality analysis: varying thresholds and number of components.

Design
------
Two grid searches on synthetic data (N_DAYS=500):

  1. Threshold grid for 3-component PV decomposition:
       ALPHA1_GRID = [0.05, 0.10, 0.15, 0.20]
       ALPHA2_GRID = [0.60, 0.70, 0.75, 0.80, 0.85]
     For each (alpha1, alpha2) pair, construct PV(3), run rolling forecasts
     (direct HAR + BU + MinT-reconciled) and record MSE and QLIKE at h=1.

  2. Number-of-components grid:
       N_COMPONENTS_GRID = [2, 3, 4, 5, 6, 8]
     For each g, use equally-spaced quantile cutoffs alpha_l = l/g for l=1,...,g-1,
     construct g-component PV decomposition, run rolling forecasts, record losses.

Visualisation:
  - results/exp5_threshold_heatmap.png  : QLIKE heatmap over (alpha1, alpha2)
  - results/exp5_ncomponents.png         : QLIKE vs g for direct/BU/reconciled

Results:
  - results/exp5_threshold_grid.csv
  - results/exp5_ncomponents.csv

Rolling window: window_size=200, n_oos=100, reserve=21.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.realized_measures import compute_rv
from src.har_models import (
    rolling_har_forecast, rolling_direct_forecast, make_har_target,
)
from src.reconciliation import (
    build_hierarchy_matrices, estimate_shrinkage_covariance, reconcile_forecasts,
)
from src.evaluation import compute_losses

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
N_DAYS = 500
WINDOW_SIZE = 200
N_OOS = 100
RESERVE = 21
H_EVAL = 1          # primary evaluation horizon for plots
HORIZONS = [1, 5, 22]

ALPHA1_GRID = [0.05, 0.10, 0.15, 0.20]
ALPHA2_GRID = [0.60, 0.70, 0.75, 0.80, 0.85]
N_COMPONENTS_GRID = [2, 3, 4, 5, 6, 8]

RESULTS_DIR = Path(__file__).parent.parent / 'results'


# ---------------------------------------------------------------------------
# Synthetic data generator
# ---------------------------------------------------------------------------

def generate_synthetic_intraday_returns(n_days: int, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic intraday returns with U-shaped intraday periodicity."""
    rng = np.random.default_rng(seed)
    N_MINUTES = 390
    positions = np.arange(N_MINUTES)
    u_profile = 1.5 - np.cos(2.0 * np.pi * positions / (N_MINUTES - 1))
    u_profile = u_profile / u_profile.mean()

    dates = pd.bdate_range('2015-01-01', periods=n_days).date
    records = []
    daily_var = 1e-6
    omega, alpha_g, beta_g = 5e-9, 0.08, 0.88
    for d in dates:
        daily_vol = np.sqrt(daily_var)
        day_returns = rng.normal(0.0, daily_vol * u_profile)
        for i, r in enumerate(day_returns):
            records.append({'date': d, 'minute_idx': i, 'return': r})
        rv_t = float(np.dot(day_returns, day_returns))
        daily_var = omega + alpha_g * rv_t / N_MINUTES + beta_g * daily_var
        daily_var = max(daily_var, 1e-12)
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Generalised partial variance with arbitrary thresholds
# ---------------------------------------------------------------------------

def compute_pv_g(
    returns_df: pd.DataFrame,
    cutoffs: list,
) -> pd.DataFrame:
    """Compute g-component partial variances with given quantile cutoffs.

    Parameters
    ----------
    returns_df : DataFrame with columns ['date', 'minute_idx', 'return'].
    cutoffs    : List of g-1 quantile levels (e.g. [0.33, 0.67] for g=3).
                 Must be strictly increasing and in (0, 1).

    Returns
    -------
    pd.DataFrame with columns ['PV_1', 'PV_2', ..., 'PV_g'] indexed by date.
    Additivity: sum of all columns equals RV_t.
    """
    g = len(cutoffs) + 1   # number of components

    records: dict = {}
    for date, group in returns_df.groupby('date'):
        r_arr = group['return'].values.astype(np.float64)
        rv = float(np.dot(r_arr, r_arr))

        if rv == 0.0:
            records[date] = {f'PV_{l + 1}': 0.0 for l in range(g)}
            continue

        N = len(r_arr)
        sigma = np.sqrt(rv / N)
        z = r_arr / sigma

        # Compute within-day quantile thresholds for each cutoff level
        thresholds = [
            sigma * float(np.quantile(z, alpha, method='midpoint'))
            for alpha in cutoffs
        ]

        r2 = r_arr ** 2
        row = {}
        # Bin 1: r <= threshold[0]
        row['PV_1'] = float(np.sum(r2[r_arr <= thresholds[0]]))
        # Bins 2..g-1: threshold[l-1] < r <= threshold[l]
        for l in range(1, g - 1):
            mask = (r_arr > thresholds[l - 1]) & (r_arr <= thresholds[l])
            row[f'PV_{l + 1}'] = float(np.sum(r2[mask]))
        # Bin g: r > threshold[-1]
        row[f'PV_{g}'] = float(np.sum(r2[r_arr > thresholds[-1]]))
        records[date] = row

    pv_df = pd.DataFrame.from_dict(records, orient='index').astype(np.float64)
    pv_df.index.name = 'date'

    # Validate additivity
    rv_series = compute_rv(returns_df)
    residual = (pv_df.sum(axis=1) - rv_series).abs()
    bad = residual[residual >= 1e-10]
    if len(bad):
        raise AssertionError(
            f'PV-g additivity violated on {len(bad)} date(s); '
            f'max abs error = {residual.max():.3e}.'
        )
    return pv_df


# ---------------------------------------------------------------------------
# Rolling forecast for one PV configuration
# ---------------------------------------------------------------------------

def run_pv_rolling_forecast(
    rv_series: pd.Series,
    pv_df: pd.DataFrame,
    horizons: list,
    window_size: int = 200,
    n_oos: int = 100,
) -> dict:
    """Run direct, BU, and MinT-reconciled rolling forecasts for a PV hierarchy.

    Parameters
    ----------
    rv_series  : Daily RV series.
    pv_df      : DataFrame of PV components (columns = PV_1, PV_2, ..., PV_g).
    horizons   : Forecast horizons.
    window_size, n_oos : Rolling window parameters.

    Returns
    -------
    {h: {'direct': pd.Series, 'bu': pd.Series, 'reconciled': pd.Series}}
    """
    g = pv_df.shape[1]
    pv_cols = list(pv_df.columns)    # ['PV_1', ..., 'PV_g']

    # Direct HAR on top-level RV
    direct_result = rolling_har_forecast(
        rv_series, horizons, window_size=window_size, n_oos=n_oos, reserve=RESERVE,
    )

    # Own-series HAR for each PV component (bottom nodes)
    pv_component_fcs = {}
    pv_component_res = {}
    for col in pv_cols:
        res = rolling_har_forecast(
            pv_df[col].reindex(rv_series.index), horizons,
            window_size=window_size, n_oos=n_oos, reserve=RESERVE,
        )
        pv_component_fcs[col] = res['forecasts']
        pv_component_res[col] = res['residuals']

    # Own-series HAR for top-level RV (for base forecast panel)
    top_result = rolling_har_forecast(
        rv_series, horizons, window_size=window_size, n_oos=n_oos, reserve=RESERVE,
    )

    hierarchy = build_hierarchy_matrices(n_bottom=g)
    S = hierarchy['S']

    results: dict = {}
    for h in horizons:
        fc_dates = direct_result['forecasts'][h].index

        # Build base forecast panel: top + bottom components
        base_panel = pd.DataFrame(
            {'top': top_result['forecasts'][h]}
            | {col: pv_component_fcs[col][h] for col in pv_cols},
            index=fc_dates,
        )

        # Bottom-up
        bu_top = base_panel[pv_cols].sum(axis=1)

        # Estimate W from initial residuals
        resid_frames = {'top': top_result['residuals'][h]} | {
            col: pv_component_res[col][h] for col in pv_cols
        }
        resid_df = pd.DataFrame(resid_frames).dropna()
        W = estimate_shrinkage_covariance(resid_df.values)

        # MinT reconciliation
        reconciled_top = {}
        for fc_date, base_row in base_panel.iterrows():
            y_hat = base_row.values.astype(float)
            y_tilde = reconcile_forecasts(y_hat, S, W)
            reconciled_top[fc_date] = float(y_tilde[0])

        results[h] = {
            'direct':     direct_result['forecasts'][h],
            'bu':         pd.Series(bu_top.values, index=fc_dates),
            'reconciled': pd.Series(reconciled_top),
        }

    return results


# ---------------------------------------------------------------------------
# Threshold grid experiment
# ---------------------------------------------------------------------------

def run_threshold_grid(rv_series, returns_df):
    """Grid search over (alpha1, alpha2) for PV(3) decomposition."""
    rv_targets = {h: make_har_target(rv_series, h) for h in HORIZONS}

    grid_rows = []
    total = len(ALPHA1_GRID) * len(ALPHA2_GRID)
    count = 0
    for alpha1 in ALPHA1_GRID:
        for alpha2 in ALPHA2_GRID:
            if alpha1 >= alpha2:
                # Invalid threshold pair (alpha1 must be strictly less than alpha2)
                continue
            count += 1
            print(f'  Threshold grid {count}/{total}: alpha1={alpha1}, alpha2={alpha2}')

            # Construct PV(3) with these thresholds
            pv_df = compute_pv_g(returns_df, cutoffs=[alpha1, alpha2])
            pv_df.columns = ['PV_1', 'PV_2', 'PV_3']   # rename for run_pv_rolling_forecast

            fc_result = run_pv_rolling_forecast(
                rv_series, pv_df, HORIZONS, WINDOW_SIZE, N_OOS,
            )

            for h in HORIZONS:
                actual_h = rv_targets[h]
                fc_dates = fc_result[h]['direct'].index
                realized = actual_h.loc[fc_dates].values

                for method in ('direct', 'bu', 'reconciled'):
                    fc_vals = fc_result[h][method].reindex(fc_dates).values
                    losses = compute_losses(realized, fc_vals)
                    grid_rows.append({
                        'alpha1': alpha1,
                        'alpha2': alpha2,
                        'horizon': h,
                        'method': method,
                        'mse': losses['mse'],
                        'qlike': losses['qlike'],
                    })

    return pd.DataFrame(grid_rows)


# ---------------------------------------------------------------------------
# Number-of-components grid experiment
# ---------------------------------------------------------------------------

def run_ncomponents_grid(rv_series, returns_df):
    """Grid search over number of PV components g."""
    rv_targets = {h: make_har_target(rv_series, h) for h in HORIZONS}

    ncomp_rows = []
    for g in N_COMPONENTS_GRID:
        print(f'  Component grid: g={g}')
        # Equally-spaced cutoffs: l/g for l = 1, ..., g-1
        cutoffs = [l / g for l in range(1, g)]
        pv_df = compute_pv_g(returns_df, cutoffs=cutoffs)
        pv_df.columns = [f'PV_{l + 1}' for l in range(g)]

        fc_result = run_pv_rolling_forecast(
            rv_series, pv_df, HORIZONS, WINDOW_SIZE, N_OOS,
        )

        for h in HORIZONS:
            actual_h = rv_targets[h]
            fc_dates = fc_result[h]['direct'].index
            realized = actual_h.loc[fc_dates].values

            for method in ('direct', 'bu', 'reconciled'):
                fc_vals = fc_result[h][method].reindex(fc_dates).values
                losses = compute_losses(realized, fc_vals)
                ncomp_rows.append({
                    'n_components': g,
                    'horizon': h,
                    'method': method,
                    'mse': losses['mse'],
                    'qlike': losses['qlike'],
                })

    return pd.DataFrame(ncomp_rows)


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def plot_threshold_heatmap(grid_df: pd.DataFrame):
    """Heatmap of QLIKE loss at h=1 over (alpha1, alpha2) for MinT-reconciled."""
    h1_rec = grid_df[(grid_df['horizon'] == H_EVAL) & (grid_df['method'] == 'reconciled')]

    pivot = h1_rec.pivot(index='alpha1', columns='alpha2', values='qlike')

    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(pivot.values, aspect='auto', origin='lower',
                   cmap='viridis_r',
                   extent=[
                       min(ALPHA2_GRID) - 0.025, max(ALPHA2_GRID) + 0.025,
                       min(ALPHA1_GRID) - 0.025, max(ALPHA1_GRID) + 0.025,
                   ])
    plt.colorbar(im, ax=ax, label='QLIKE (MinT-reconciled, h=1)')
    ax.set_xticks(ALPHA2_GRID)
    ax.set_yticks(ALPHA1_GRID)
    ax.set_xlabel('alpha2 (upper threshold)')
    ax.set_ylabel('alpha1 (lower threshold)')
    ax.set_title('QLIKE vs PV(3) Threshold Pair (MinT-reconciled, h=1)')
    plt.tight_layout()
    out_png = RESULTS_DIR / 'exp5_threshold_heatmap.png'
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
    print(f'Heatmap saved to {out_png}')


def plot_ncomponents(ncomp_df: pd.DataFrame):
    """Line plot of QLIKE vs g for h=1, all methods."""
    h1 = ncomp_df[ncomp_df['horizon'] == H_EVAL]

    fig, ax = plt.subplots(figsize=(8, 5))
    for method, style in [('direct', '-o'), ('bu', '-s'), ('reconciled', '-^')]:
        sub = h1[h1['method'] == method].sort_values('n_components')
        ax.plot(sub['n_components'], sub['qlike'], style,
                label=method, linewidth=1.5, markersize=6)

    ax.set_xlabel('Number of PV components (g)')
    ax.set_ylabel('QLIKE (h=1)')
    ax.set_title('QLIKE vs Number of PV Components (h=1)')
    ax.set_xticks(N_COMPONENTS_GRID)
    ax.legend()
    plt.tight_layout()
    out_png = RESULTS_DIR / 'exp5_ncomponents.png'
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
    print(f'Line plot saved to {out_png}')


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print('Generating synthetic data...')
    returns_df = generate_synthetic_intraday_returns(N_DAYS, seed=42)
    rv_series = compute_rv(returns_df)

    print('\n=== Part 1: Threshold grid (PV3 alpha1 x alpha2) ===')
    grid_df = run_threshold_grid(rv_series, returns_df)
    out_csv = RESULTS_DIR / 'exp5_threshold_grid.csv'
    grid_df.to_csv(out_csv, index=False)
    print(f'Threshold grid results saved to {out_csv}')

    print('\n=== Part 2: Number-of-components grid ===')
    ncomp_df = run_ncomponents_grid(rv_series, returns_df)
    out_csv2 = RESULTS_DIR / 'exp5_ncomponents.csv'
    ncomp_df.to_csv(out_csv2, index=False)
    print(f'N-components results saved to {out_csv2}')

    print('\n=== Generating plots ===')
    if not grid_df.empty:
        plot_threshold_heatmap(grid_df)
    plot_ncomponents(ncomp_df)

    # Summary printout
    print('\n--- Threshold grid (h=1, MinT-reconciled): best threshold pair ---')
    h1_rec = grid_df[(grid_df['horizon'] == H_EVAL) & (grid_df['method'] == 'reconciled')]
    if not h1_rec.empty:
        best = h1_rec.loc[h1_rec['qlike'].idxmin()]
        print(f'  Best pair: alpha1={best["alpha1"]}, alpha2={best["alpha2"]}, '
              f'QLIKE={best["qlike"]:.6f}')

    print('\n--- N-components (h=1): QLIKE by method ---')
    h1 = ncomp_df[ncomp_df['horizon'] == H_EVAL].sort_values(['method', 'n_components'])
    print(h1[['n_components', 'method', 'qlike']].to_string(index=False))


if __name__ == '__main__':
    main()
