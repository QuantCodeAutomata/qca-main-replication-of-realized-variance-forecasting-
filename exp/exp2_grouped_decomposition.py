"""
exp2_grouped_decomposition.py

Grouped time-of-day crossed decomposition experiment.

Design
------
For each synthetic asset (N_ASSETS=3 over N_DAYS=500) the experiment:

  1. Computes 5-block realised measures (each block ≈ 78 minutes of the NYSE session).
  2. Fits own-series HAR to every node in four hierarchies:
       - Simple SV            (3 nodes: RV, SV+, SV-)
       - Simple PV(3)         (4 nodes: RV, PV1, PV2, PV3)
       - Grouped time×SV     (18 nodes: 1 top + 5 time + 2 SV + 10 bottom)
       - Grouped time×PV(3)  (24 nodes: 1 top + 5 time + 3 PV + 15 bottom)
  3. Reports bottom-up (BU) and MinT-shrinkage reconciled top-level RV forecasts.
  4. Compares rQLIKE at h=1 relative to a plain HAR benchmark.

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

from src.realized_measures import compute_time_block_measures, build_daily_measures
from src.har_models import (
    rolling_har_forecast, make_har_target, make_har_regressors,
    fit_har_ols, forecast_har,
)
from src.reconciliation import (
    build_grouped_hierarchy_matrices, build_hierarchy_matrices,
    estimate_shrinkage_covariance, reconcile_forecasts, bottom_up_forecast,
)
from src.evaluation import compute_losses, compute_relative_losses, geometric_mean

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
N_DAYS = 500
N_ASSETS = 3
WINDOW_SIZE = 200
N_OOS = 100
RESERVE = 21
HORIZONS = [1, 5, 22]
N_BLOCKS = 5
RESULTS_DIR = Path(__file__).parent.parent / 'results'


# ---------------------------------------------------------------------------
# Synthetic data generator
# ---------------------------------------------------------------------------

def generate_synthetic_intraday_returns(n_days: int, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic intraday returns with U-shaped intraday periodicity.

    Parameters
    ----------
    n_days : Number of trading days to generate.
    seed   : Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame with columns ['date', 'minute_idx', 'return'].
    """
    rng = np.random.default_rng(seed)
    N_MINUTES = 390

    # U-shape periodicity: higher volatility at open and close
    positions = np.arange(N_MINUTES)
    u_profile = 1.5 - np.cos(2.0 * np.pi * positions / (N_MINUTES - 1))
    u_profile = u_profile / u_profile.mean()   # normalise to mean 1

    dates = pd.bdate_range('2015-01-01', periods=n_days).date

    records = []
    # GARCH(1,1)-like daily variance path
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
# Core rolling grouped forecast
# ---------------------------------------------------------------------------

def run_grouped_rolling_forecast(
    bottom_series_dict: dict,
    top_series: pd.Series,
    group_matrix: dict,
    horizons: list,
    window_size: int = 200,
    n_oos: int = 100,
) -> dict:
    """Run rolling own-series HAR forecasts for a grouped hierarchy.

    For every hierarchy node (top + upper intermediates + bottom cells):
      1. Derive the node's time series (upper nodes = aggregated sums).
      2. Fit a separate own-series rolling HAR model.
      3. Collect base forecasts for all nodes.

    Then at each forecast origin:
      - **BU**: sum bottom-level own-series HAR forecasts.
      - **Reconciled**: MinT-shrinkage applied to the full base vector.

    Parameters
    ----------
    bottom_series_dict : Ordered {name: pd.Series} of bottom-level series.
                         Order must match the column ordering implied by S.
    top_series         : Daily RV series (used to align the date index).
    group_matrix       : Output of build_grouped_hierarchy_matrices (or
                         build_hierarchy_matrices for simple hierarchies).
    horizons           : List of forecast horizons.
    window_size        : Rolling estimation window size.
    n_oos              : Number of out-of-sample forecast origins.

    Returns
    -------
    {h: {'bu': pd.Series, 'reconciled': pd.Series}}
    """
    S = group_matrix['S']
    A = group_matrix['A']
    n_bottom = group_matrix['n_bottom']
    n_total = group_matrix['n_total']
    # n_upper may not be present in simple hierarchy matrices
    n_upper = group_matrix.get('n_upper', n_total - n_bottom)

    bottom_names = list(bottom_series_dict.keys())
    if len(bottom_names) != n_bottom:
        raise ValueError(
            f"Expected {n_bottom} bottom series, got {len(bottom_names)}."
        )

    all_dates = top_series.index

    # Build bottom array for aggregation
    bottom_arr = np.column_stack(
        [bottom_series_dict[n].reindex(all_dates).values for n in bottom_names]
    )

    # Derive upper-level node series via A matrix
    upper_series_list = [
        pd.Series(bottom_arr @ A[j], index=all_dates, name=f'node_upper_{j}')
        for j in range(n_upper)
    ]

    # All node series ordered: upper_0..upper_{n_upper-1}, bottom_0..bottom_{n_bottom-1}
    all_node_series = upper_series_list + [
        bottom_series_dict[n].reindex(all_dates) for n in bottom_names
    ]

    # Rolling HAR for each node
    all_node_fc = {}    # {node_idx: {h: pd.Series}}
    all_node_res = {}   # {node_idx: {h: pd.Series}}

    for node_idx, series in enumerate(all_node_series):
        res = rolling_har_forecast(
            series, horizons,
            window_size=window_size,
            n_oos=n_oos,
            reserve=RESERVE,
        )
        all_node_fc[node_idx] = res['forecasts']
        all_node_res[node_idx] = res['residuals']

    results: dict = {}
    for h in horizons:
        fc_dates = all_node_fc[0][h].index

        # Base forecast panel: rows = forecast dates, cols = node indices
        base_panel = pd.DataFrame(
            {idx: all_node_fc[idx][h] for idx in range(n_total)},
            index=fc_dates,
        )

        # Bottom-up: sum of bottom-level own-series forecasts
        bottom_fc_matrix = base_panel.iloc[:, n_upper:].values   # (n_oos, n_bottom)
        bu_top = (bottom_fc_matrix * A[0]).sum(axis=1)            # A[0] = all-ones row
        bu_series = pd.Series(bu_top, index=fc_dates)

        # Estimate W from initial-window residuals (fixed for all forecast origins)
        resid_frames = {
            idx: all_node_res[idx][h]
            for idx in range(n_total)
        }
        resid_df = pd.DataFrame(resid_frames).dropna()
        W = estimate_shrinkage_covariance(resid_df.values)

        # MinT reconciliation at each forecast origin
        reconciled_top = {}
        for fc_date, base_row in base_panel.iterrows():
            y_hat = base_row.values.astype(float)
            y_tilde = reconcile_forecasts(y_hat, S, W)
            reconciled_top[fc_date] = float(y_tilde[0])

        results[h] = {
            'bu': bu_series,
            'reconciled': pd.Series(reconciled_top),
        }

    return results


# ---------------------------------------------------------------------------
# Simple hierarchy rolling forecast (BU + reconciled)
# ---------------------------------------------------------------------------

def run_simple_hierarchy_rolling_forecast(
    node_series_dict: dict,
    hierarchy: dict,
    horizons: list,
    window_size: int = 200,
    n_oos: int = 100,
) -> dict:
    """Rolling own-series HAR for a simple (1-level) hierarchy.

    node_series_dict must be ordered: top first, then bottom series in the
    order implied by S (i.e., {top_name: Series, bottom_1: Series, ...}).

    Returns {h: {'bu': pd.Series, 'reconciled': pd.Series}}.
    """
    S = hierarchy['S']
    n_bottom = hierarchy['n_bottom']
    n_total = hierarchy['n_total']
    names = list(node_series_dict.keys())

    all_node_fc = {}
    all_node_res = {}
    for node_idx, name in enumerate(names):
        res = rolling_har_forecast(
            node_series_dict[name], horizons,
            window_size=window_size,
            n_oos=n_oos,
            reserve=RESERVE,
        )
        all_node_fc[node_idx] = res['forecasts']
        all_node_res[node_idx] = res['residuals']

    results: dict = {}
    for h in horizons:
        fc_dates = all_node_fc[0][h].index
        base_panel = pd.DataFrame(
            {idx: all_node_fc[idx][h] for idx in range(n_total)},
            index=fc_dates,
        )
        # Bottom-up: sum of bottom node forecasts (columns 1..)
        bu_top = base_panel.iloc[:, 1:].sum(axis=1)
        bu_series = pd.Series(bu_top.values, index=fc_dates)

        resid_df = pd.DataFrame(
            {idx: all_node_res[idx][h] for idx in range(n_total)}
        ).dropna()
        W = estimate_shrinkage_covariance(resid_df.values)

        reconciled_top = {}
        for fc_date, base_row in base_panel.iterrows():
            y_hat = base_row.values.astype(float)
            y_tilde = reconcile_forecasts(y_hat, S, W)
            reconciled_top[fc_date] = float(y_tilde[0])

        results[h] = {
            'bu': bu_series,
            'reconciled': pd.Series(reconciled_top),
        }
    return results


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def run_single_asset(asset_seed: int, rv_series: pd.Series, daily_df: pd.DataFrame,
                     block_df: pd.DataFrame) -> dict:
    """Run all four hierarchies for one asset.

    Returns nested dict {model_name: {h: {'mse': float, 'qlike': float}}}.
    """
    sv_pos = daily_df['SV_pos']
    sv_neg = daily_df['SV_neg']
    pv1 = daily_df['PV1']
    pv2 = daily_df['PV2']
    pv3 = daily_df['PV3']

    all_dates = rv_series.index

    # Build realised target for each horizon
    rv_targets = {h: make_har_target(rv_series, h) for h in HORIZONS}

    # ----------------------------------------------------------------
    # 1. Benchmark: plain HAR on RV
    # ----------------------------------------------------------------
    har_result = rolling_har_forecast(
        rv_series, HORIZONS, window_size=WINDOW_SIZE, n_oos=N_OOS, reserve=RESERVE,
    )
    har_fc = har_result['forecasts']  # {h: Series}

    # ----------------------------------------------------------------
    # 2. Simple SV hierarchy (3 nodes)
    # ----------------------------------------------------------------
    sv_hier = build_hierarchy_matrices(n_bottom=2)
    sv_node_dict = {'RV': rv_series, 'SV_pos': sv_pos, 'SV_neg': sv_neg}
    sv_result = run_simple_hierarchy_rolling_forecast(
        sv_node_dict, sv_hier, HORIZONS, WINDOW_SIZE, N_OOS,
    )

    # ----------------------------------------------------------------
    # 3. Simple PV(3) hierarchy (4 nodes)
    # ----------------------------------------------------------------
    pv3_hier = build_hierarchy_matrices(n_bottom=3)
    pv3_node_dict = {'RV': rv_series, 'PV1': pv1, 'PV2': pv2, 'PV3': pv3}
    pv3_result = run_simple_hierarchy_rolling_forecast(
        pv3_node_dict, pv3_hier, HORIZONS, WINDOW_SIZE, N_OOS,
    )

    # ----------------------------------------------------------------
    # 4. Grouped time×SV (18 nodes, 10 bottom)
    # ----------------------------------------------------------------
    grp_sv_mat = build_grouped_hierarchy_matrices(time_blocks=N_BLOCKS, n_decomp=2)
    # Bottom ordering: (T1,SV+),(T1,SV-),(T2,SV+),(T2,SV-),...,(T5,SV+),(T5,SV-)
    grp_sv_bottom = {}
    for k in range(1, N_BLOCKS + 1):
        label = f'T{k}'
        grp_sv_bottom[f'{label}_SV_pos'] = block_df[(label, 'SV_pos')]
        grp_sv_bottom[f'{label}_SV_neg'] = block_df[(label, 'SV_neg')]
    grp_sv_result = run_grouped_rolling_forecast(
        grp_sv_bottom, rv_series, grp_sv_mat, HORIZONS, WINDOW_SIZE, N_OOS,
    )

    # ----------------------------------------------------------------
    # 5. Grouped time×PV(3) (24 nodes, 15 bottom)
    # ----------------------------------------------------------------
    grp_pv_mat = build_grouped_hierarchy_matrices(time_blocks=N_BLOCKS, n_decomp=3)
    # Bottom ordering: (T1,PV1),(T1,PV2),(T1,PV3),...,(T5,PV1),(T5,PV2),(T5,PV3)
    grp_pv_bottom = {}
    for k in range(1, N_BLOCKS + 1):
        label = f'T{k}'
        grp_pv_bottom[f'{label}_PV1'] = block_df[(label, 'PV1')]
        grp_pv_bottom[f'{label}_PV2'] = block_df[(label, 'PV2')]
        grp_pv_bottom[f'{label}_PV3'] = block_df[(label, 'PV3')]
    grp_pv_result = run_grouped_rolling_forecast(
        grp_pv_bottom, rv_series, grp_pv_mat, HORIZONS, WINDOW_SIZE, N_OOS,
    )

    # ----------------------------------------------------------------
    # Compute losses
    # ----------------------------------------------------------------
    asset_results: dict = {}
    fc_start = har_fc[1].index[0]

    # Align realized values to forecast origin dates
    realized_rv = rv_series.shift(-1)   # realized RV = next day's RV (h=1 target)

    for h in HORIZONS:
        actual_h = rv_targets[h]
        fc_dates = har_fc[h].index

        # Align realized and forecasts
        realized_aligned = actual_h.loc[fc_dates].values

        def _losses(fc_series: pd.Series) -> dict:
            fc_vals = fc_series.reindex(fc_dates).values
            return compute_losses(realized_aligned, fc_vals)

        asset_results[h] = {
            'HAR':           _losses(har_fc[h]),
            'SV_BU':         _losses(sv_result[h]['bu']),
            'SV_Rec':        _losses(sv_result[h]['reconciled']),
            'PV3_BU':        _losses(pv3_result[h]['bu']),
            'PV3_Rec':       _losses(pv3_result[h]['reconciled']),
            'GrpSV_BU':      _losses(grp_sv_result[h]['bu']),
            'GrpSV_Rec':     _losses(grp_sv_result[h]['reconciled']),
            'GrpPV3_BU':     _losses(grp_pv_result[h]['bu']),
            'GrpPV3_Rec':    _losses(grp_pv_result[h]['reconciled']),
        }

    return asset_results


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    model_names = [
        'HAR', 'SV_BU', 'SV_Rec', 'PV3_BU', 'PV3_Rec',
        'GrpSV_BU', 'GrpSV_Rec', 'GrpPV3_BU', 'GrpPV3_Rec',
    ]

    # Collect per-asset loss dicts: list of {model: {h: {'mse', 'qlike'}}}
    all_asset_results = []

    for asset_idx in range(N_ASSETS):
        print(f'  Asset {asset_idx + 1}/{N_ASSETS}...')
        returns_df = generate_synthetic_intraday_returns(
            N_DAYS, seed=100 * (asset_idx + 1)
        )

        daily_df = build_daily_measures(returns_df)
        block_df = compute_time_block_measures(returns_df, n_blocks=N_BLOCKS)
        rv_series = daily_df['RV']

        asset_res = run_single_asset(asset_idx, rv_series, daily_df, block_df)
        all_asset_results.append(asset_res)

    # ----------------------------------------------------------------
    # Aggregate: geometric mean of rQLIKE across assets for h=1
    # ----------------------------------------------------------------
    h1_results = {}
    for model in model_names:
        mse_vals, qlike_vals = [], []
        for asset_res in all_asset_results:
            mse_vals.append(asset_res[1][model]['mse'])
            qlike_vals.append(asset_res[1][model]['qlike'])
        h1_results[model] = {
            'mse': float(np.mean(mse_vals)),
            'qlike': float(np.mean(qlike_vals)),
        }

    rel = compute_relative_losses(h1_results, benchmark_key='HAR')

    # Build summary DataFrame
    rows = []
    for h in HORIZONS:
        for model in model_names:
            mse_list, qlike_list = [], []
            for asset_res in all_asset_results:
                mse_list.append(asset_res[h][model]['mse'])
                qlike_list.append(asset_res[h][model]['qlike'])
            rows.append({
                'horizon': h,
                'model': model,
                'mse': float(np.mean(mse_list)),
                'qlike': float(np.mean(qlike_list)),
            })
    results_df = pd.DataFrame(rows)

    # Compute rQLIKE vs HAR for each horizon
    for h in HORIZONS:
        har_qlike = results_df.loc[
            (results_df['horizon'] == h) & (results_df['model'] == 'HAR'), 'qlike'
        ].values[0]
        results_df.loc[results_df['horizon'] == h, 'rQLIKE'] = (
            results_df.loc[results_df['horizon'] == h, 'qlike'] / har_qlike
        )

    # Save
    out_csv = RESULTS_DIR / 'exp2_grouped_results.csv'
    results_df.to_csv(out_csv, index=False)
    print(f'  Results saved to {out_csv}')

    # ----------------------------------------------------------------
    # Bar chart: rQLIKE at h=1 for grouped vs simple hierarchies
    # ----------------------------------------------------------------
    plot_models = model_names
    rqlike_vals = [rel[m]['rqlike'] for m in plot_models]

    fig, ax = plt.subplots(figsize=(10, 5))
    bar_colors = [
        '#4c72b0', '#55a868', '#55a868', '#c44e52', '#c44e52',
        '#8172b2', '#8172b2', '#ccb974', '#ccb974',
    ]
    bars = ax.bar(plot_models, rqlike_vals, color=bar_colors, alpha=0.8, edgecolor='black')
    ax.axhline(1.0, color='red', linestyle='--', linewidth=1, label='HAR benchmark')
    ax.set_ylabel('rQLIKE (h=1, relative to HAR)')
    ax.set_title('Grouped vs Simple Hierarchy: rQLIKE at h=1')
    ax.set_xticks(range(len(plot_models)))
    ax.set_xticklabels(plot_models, rotation=45, ha='right')
    ax.legend()
    plt.tight_layout()
    out_png = RESULTS_DIR / 'exp2_grouped_comparison.png'
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
    print(f'  Plot saved to {out_png}')

    print('\n--- rQLIKE at h=1 ---')
    for m in plot_models:
        print(f'  {m:15s}: {rel[m]["rqlike"]:.4f}')


if __name__ == '__main__':
    main()
