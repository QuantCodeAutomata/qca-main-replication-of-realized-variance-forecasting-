"""
exp4_pv_star.py

Alternative PV(3)* with intraday periodicity filtering and BPV-standardised
quantile classification.

Design
------
Standard PV(3) classifies intraday returns using within-day empirical quantiles
of RV-standardised returns.  PV(3)* replaces two elements:

  1. Periodicity filter : divide each return by the estimated intraday
     periodicity profile before standardisation.  The profile is estimated
     from the training window only (no look-ahead).

  2. BPV standardisation : use sqrt(BPV_t / N) instead of sqrt(RV_t / N) as
     the daily scale.  BPV is more robust to jumps and outliers.

  3. Normal quantiles : use theoretical N(0,1) quantiles [ppf(alpha1), ppf(alpha2)]
     instead of empirical within-day quantiles.

Additivity check: PV1* + PV2* + PV3* = RV_t (raw returns, not filtered).

Comparison: PV3* forecasting performance vs baseline PV3 across h=1,5,22.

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

from scipy.stats import norm

from src.realized_measures import compute_rv, compute_partial_variances, build_daily_measures
from src.har_models import (
    rolling_har_forecast, rolling_pv3_direct_forecast,
    make_har_target, make_har_regressors, fit_har_ols, forecast_har,
)
from src.reconciliation import (
    build_hierarchy_matrices, estimate_shrinkage_covariance, reconcile_forecasts,
)
from src.evaluation import compute_losses, compute_relative_losses

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
N_DAYS = 500
WINDOW_SIZE = 200
N_OOS = 100
RESERVE = 21
HORIZONS = [1, 5, 22]
ALPHA1 = 0.10
ALPHA2 = 0.75
RESULTS_DIR = Path(__file__).parent.parent / 'results'


# ---------------------------------------------------------------------------
# Synthetic data (same generator as exp2)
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
# PV(3)* construction helpers
# ---------------------------------------------------------------------------

def estimate_intraday_periodicity(returns_matrix: np.ndarray) -> np.ndarray:
    """Estimate intraday periodicity profile from training data.

    Parameters
    ----------
    returns_matrix : (T_train x N_minutes) array of minute returns.

    Returns
    -------
    (N_minutes,) array of periodicity weights normalised so mean = 1.
    """
    profile = np.abs(returns_matrix).mean(axis=0)
    mean_val = profile.mean()
    if mean_val == 0.0:
        return np.ones(returns_matrix.shape[1], dtype=float)
    return profile / mean_val


def compute_bpv(day_returns: np.ndarray, mu1: float = np.sqrt(2.0 / np.pi)) -> float:
    """Compute bipower variation for one day.

    BPV = mu1^{-2} * sum_{i=2}^{N}(|r_i| * |r_{i-1}|)

    Parameters
    ----------
    day_returns : 1-D array of intraday returns for one day.
    mu1         : E[|Z|] for Z ~ N(0,1) = sqrt(2/pi).

    Returns
    -------
    Scalar BPV value.
    """
    if len(day_returns) < 2:
        return 0.0
    return float((1.0 / mu1 ** 2) * np.sum(
        np.abs(day_returns[1:]) * np.abs(day_returns[:-1])
    ))


def compute_pv3_star(
    returns_df: pd.DataFrame,
    periodicity_profile: np.ndarray,
    alpha1: float = 0.10,
    alpha2: float = 0.75,
) -> pd.DataFrame:
    """Compute PV(3)* using periodicity filtering and BPV-standardised quantiles.

    Algorithm (per day t)
    ----------------------
    1. Filter returns: r_f_i = r_i / periodicity[minute_idx_i].
    2. Compute BPV_t = mu1^{-2} * sum |r_f_i| * |r_f_{i-1}|.
    3. Daily scale: sigma_t = sqrt(BPV_t / N).
    4. Standardise: z_i = r_f_i / sigma_t.
    5. Bin thresholds from theoretical normal distribution:
         q1 = norm.ppf(alpha1),  q2 = norm.ppf(alpha2).
    6. Classify raw (not filtered) squared returns:
         PV1*_t = sum r_i^2  where z_i <= q1
         PV2*_t = sum r_i^2  where q1 < z_i <= q2
         PV3*_t = sum r_i^2  where z_i >  q2
    7. Edge case: if BPV_t = 0, set all PV* = 0 for that day.

    Additivity: PV1* + PV2* + PV3* = RV_t (validated to 1e-10).

    Parameters
    ----------
    returns_df          : DataFrame with columns ['date', 'minute_idx', 'return'].
    periodicity_profile : (N_minutes,) profile estimated from training data.
    alpha1, alpha2      : Quantile levels for normal distribution thresholds.

    Returns
    -------
    pd.DataFrame with columns ['PV1_star', 'PV2_star', 'PV3_star'] indexed by date.
    """
    q1_normal = float(norm.ppf(alpha1))
    q2_normal = float(norm.ppf(alpha2))

    records: dict = {}
    for date, group in returns_df.groupby('date'):
        r_arr = group['return'].values.astype(np.float64)
        m_idx = group['minute_idx'].values.astype(int)

        # Filter by periodicity
        prof_vals = periodicity_profile[m_idx]
        prof_vals = np.where(prof_vals == 0.0, 1.0, prof_vals)  # guard zero-profile
        r_filtered = r_arr / prof_vals

        # BPV on filtered returns
        bpv_t = compute_bpv(r_filtered)
        N = len(r_filtered)

        if bpv_t == 0.0 or N == 0:
            records[date] = {'PV1_star': 0.0, 'PV2_star': 0.0, 'PV3_star': 0.0}
            continue

        sigma_t = np.sqrt(bpv_t / N)
        z = r_filtered / sigma_t

        r2 = r_arr ** 2
        pv1 = float(np.sum(r2[z <= q1_normal]))
        pv2 = float(np.sum(r2[(z > q1_normal) & (z <= q2_normal)]))
        pv3 = float(np.sum(r2[z > q2_normal]))

        records[date] = {'PV1_star': pv1, 'PV2_star': pv2, 'PV3_star': pv3}

    pv_star = pd.DataFrame.from_dict(records, orient='index').astype(np.float64)
    pv_star.index.name = 'date'

    # Validate additivity vs raw RV
    rv = compute_rv(returns_df)
    total = pv_star.sum(axis=1)
    residual = (total - rv).abs()
    bad = residual[residual >= 1e-10]
    if len(bad):
        raise AssertionError(
            f'PV3* additivity violated on {len(bad)} date(s); '
            f'max abs error = {residual.max():.3e}.'
        )
    return pv_star


# ---------------------------------------------------------------------------
# Rolling PV(3)* construction with no look-ahead
# ---------------------------------------------------------------------------

def build_pv3_star_rolling(
    returns_df: pd.DataFrame,
    all_dates: pd.Index,
    window_size: int = 200,
    n_oos: int = 100,
    alpha1: float = 0.10,
    alpha2: float = 0.75,
) -> pd.DataFrame:
    """Construct PV(3)* series with rolling, no-look-ahead periodicity profiles.

    At each forecast origin j, the periodicity profile is estimated from the
    training window [j, j+window_size) and used to classify returns on the
    entire in-sample AND the current forecast date.

    For efficiency, the profile is re-estimated at each window step.  The
    resulting PV3* DataFrame covers all dates in all_dates.

    Returns
    -------
    pd.DataFrame with columns ['PV1_star', 'PV2_star', 'PV3_star'] indexed by date.
    PV3* values at each date are computed using the most-recent no-look-ahead
    periodicity profile (i.e., the one estimated from the window ending just
    before that date).
    """
    n_total_dates = len(all_dates)
    pv_star_records: dict = {}

    # For each date, determine which training window profile to use
    # → use the profile estimated from the window ending at date-1
    # We estimate the profile once per date (using the most recent window).
    returns_by_date = {d: grp for d, grp in returns_df.groupby('date')}

    for j in range(n_oos + RESERVE):
        # Window: all_dates[j : j+window_size]
        train_start_j = j
        train_end_j = j + window_size
        if train_end_j > n_total_dates:
            break

        fc_date = all_dates[train_end_j] if train_end_j < n_total_dates else None
        if fc_date is None:
            break

        # Estimate periodicity from training window
        train_dates = all_dates[train_start_j:train_end_j]
        train_records = []
        N_MINUTES = 390
        for d in train_dates:
            if d in returns_by_date:
                grp = returns_by_date[d]
                row_arr = np.zeros(N_MINUTES)
                row_arr[grp['minute_idx'].values] = grp['return'].values
                train_records.append(row_arr)

        if len(train_records) == 0:
            continue
        train_matrix = np.array(train_records)   # (T_train, N_minutes)
        profile = estimate_intraday_periodicity(train_matrix)

        # Compute PV3* for the forecast date using this profile
        if fc_date not in returns_by_date:
            continue
        fc_day_df = returns_by_date[fc_date]
        fc_day_df_wrap = pd.DataFrame([
            {'date': fc_date, 'minute_idx': row['minute_idx'], 'return': row['return']}
            for _, row in fc_day_df.iterrows()
        ])
        pv_star_day = compute_pv3_star(fc_day_df_wrap, profile, alpha1, alpha2)
        if fc_date in pv_star_day.index:
            pv_star_records[fc_date] = pv_star_day.loc[fc_date].to_dict()

    # Also compute PV3* for training dates using the initial window profile
    # (using window [0, window_size) profile for all training dates)
    train_dates_init = all_dates[:window_size]
    init_records = []
    for d in train_dates_init:
        if d in returns_by_date:
            grp = returns_by_date[d]
            row_arr = np.zeros(390)
            row_arr[grp['minute_idx'].values] = grp['return'].values
            init_records.append(row_arr)
    init_profile = estimate_intraday_periodicity(np.array(init_records)) if init_records else np.ones(390)

    init_days_df = returns_df[returns_df['date'].isin(train_dates_init)]
    if len(init_days_df) > 0:
        pv_star_train = compute_pv3_star(init_days_df, init_profile, alpha1, alpha2)
        for d in pv_star_train.index:
            if d not in pv_star_records:
                pv_star_records[d] = pv_star_train.loc[d].to_dict()

    pv_star_df = pd.DataFrame.from_dict(pv_star_records, orient='index').astype(float)
    pv_star_df.index.name = 'date'
    pv_star_df.sort_index(inplace=True)
    return pv_star_df


# ---------------------------------------------------------------------------
# Simple hierarchy rolling forecast (adapted from exp2)
# ---------------------------------------------------------------------------

def run_simple_hierarchy_rolling_forecast(
    node_series_dict: dict,
    hierarchy: dict,
    horizons: list,
    window_size: int = 200,
    n_oos: int = 100,
) -> dict:
    """Rolling own-series HAR for a simple (1-level) hierarchy.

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

def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print('Generating synthetic data...')
    returns_df = generate_synthetic_intraday_returns(N_DAYS, seed=42)
    daily_df = build_daily_measures(returns_df)
    rv_series = daily_df['RV']
    pv1_baseline = daily_df['PV1']
    pv2_baseline = daily_df['PV2']
    pv3_baseline = daily_df['PV3']

    all_dates = rv_series.index
    rv_targets = {h: make_har_target(rv_series, h) for h in HORIZONS}

    print('Building PV3* series with rolling no-look-ahead profiles...')
    pv_star_df = build_pv3_star_rolling(
        returns_df, all_dates, WINDOW_SIZE, N_OOS, ALPHA1, ALPHA2,
    )

    # Align PV3* with RV index (fill missing dates with baseline PV values)
    pv_star_aligned = pv_star_df.reindex(all_dates)
    pv1_star = pv_star_aligned['PV1_star'].fillna(pv1_baseline)
    pv2_star = pv_star_aligned['PV2_star'].fillna(pv2_baseline)
    pv3_star = pv_star_aligned['PV3_star'].fillna(pv3_baseline)

    # ----------------------------------------------------------------
    # Baseline: plain HAR on RV
    # ----------------------------------------------------------------
    print('Fitting plain HAR benchmark...')
    har_result = rolling_har_forecast(
        rv_series, HORIZONS, window_size=WINDOW_SIZE, n_oos=N_OOS, reserve=RESERVE,
    )

    # ----------------------------------------------------------------
    # Baseline PV(3) hierarchy
    # ----------------------------------------------------------------
    print('Fitting PV3 hierarchy...')
    pv3_hier = build_hierarchy_matrices(n_bottom=3)
    pv3_result = run_simple_hierarchy_rolling_forecast(
        {'RV': rv_series, 'PV1': pv1_baseline, 'PV2': pv2_baseline, 'PV3': pv3_baseline},
        pv3_hier, HORIZONS, WINDOW_SIZE, N_OOS,
    )

    # ----------------------------------------------------------------
    # PV(3)* hierarchy
    # ----------------------------------------------------------------
    print('Fitting PV3* hierarchy...')
    pv3_star_result = run_simple_hierarchy_rolling_forecast(
        {'RV': rv_series, 'PV1': pv1_star, 'PV2': pv2_star, 'PV3': pv3_star},
        pv3_hier, HORIZONS, WINDOW_SIZE, N_OOS,
    )

    # ----------------------------------------------------------------
    # Compute losses
    # ----------------------------------------------------------------
    model_names = ['HAR', 'PV3_BU', 'PV3_Rec', 'PV3star_BU', 'PV3star_Rec']
    rows = []
    for h in HORIZONS:
        actual_h = rv_targets[h]
        fc_dates = har_result['forecasts'][h].index
        realized_aligned = actual_h.loc[fc_dates].values

        def _losses(fc_series):
            return compute_losses(realized_aligned, fc_series.reindex(fc_dates).values)

        h_losses = {
            'HAR':          _losses(har_result['forecasts'][h]),
            'PV3_BU':       _losses(pv3_result[h]['bu']),
            'PV3_Rec':      _losses(pv3_result[h]['reconciled']),
            'PV3star_BU':   _losses(pv3_star_result[h]['bu']),
            'PV3star_Rec':  _losses(pv3_star_result[h]['reconciled']),
        }
        for model in model_names:
            rows.append({
                'horizon': h,
                'model': model,
                'mse': h_losses[model]['mse'],
                'qlike': h_losses[model]['qlike'],
            })

    results_df = pd.DataFrame(rows)

    # Relative QLIKE vs HAR
    for h in HORIZONS:
        har_q = results_df.loc[
            (results_df['horizon'] == h) & (results_df['model'] == 'HAR'), 'qlike'
        ].values[0]
        results_df.loc[results_df['horizon'] == h, 'rQLIKE'] = (
            results_df.loc[results_df['horizon'] == h, 'qlike'] / har_q
        )

    out_csv = RESULTS_DIR / 'exp4_pv_star_results.csv'
    results_df.to_csv(out_csv, index=False)
    print(f'Results saved to {out_csv}')

    # ----------------------------------------------------------------
    # Plot: rQLIKE by method for h=1
    # ----------------------------------------------------------------
    h1 = results_df[results_df['horizon'] == 1].set_index('model')

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    ax_mse, ax_q = axes

    colors_pv3 = ['#4c72b0', '#55a868', '#dd8452']
    for ax, metric, title in [
        (ax_mse, 'mse', 'MSE (h=1)'),
        (ax_q, 'rQLIKE', 'rQLIKE vs HAR (h=1)'),
    ]:
        vals = [h1.loc[m, metric] for m in model_names]
        ax.bar(model_names, vals, color=colors_pv3[:len(model_names)],
               alpha=0.8, edgecolor='black')
        if metric == 'rQLIKE':
            ax.axhline(1.0, color='red', linestyle='--', linewidth=1)
        ax.set_title(title)
        ax.set_xticks(range(len(model_names)))
        ax.set_xticklabels(model_names, rotation=30, ha='right')
        ax.set_ylabel(metric)

    plt.suptitle('PV3* vs PV3 Baseline Forecasting Comparison', fontsize=13)
    plt.tight_layout()
    out_png = RESULTS_DIR / 'exp4_comparison.png'
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
    print(f'Plot saved to {out_png}')

    print('\n--- Results at h=1 ---')
    print(results_df[results_df['horizon'] == 1][
        ['model', 'mse', 'qlike', 'rQLIKE']
    ].to_string(index=False))


if __name__ == '__main__':
    main()
