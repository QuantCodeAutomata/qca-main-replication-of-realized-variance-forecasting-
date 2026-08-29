"""
exp1_main_replication.py – Main replication experiment.

Generates synthetic intraday return data (or loads real data from data/ when
available) and runs the full realized-variance forecasting comparison pipeline.

Toggle FULL_SAMPLE=True to switch from the synthetic reduced sample to the
full 27-asset, 4908-day dataset when real data files are present.

Usage:
    python exp/exp1_main_replication.py
"""

import warnings
warnings.filterwarnings('ignore')

import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.realized_measures import build_daily_measures
from src.har_models import (
    make_har_target,
    rolling_har_forecast,
    rolling_sv_direct_forecast,
    rolling_pv3_direct_forecast,
)
from src.reconciliation import build_hierarchy_matrices, rolling_reconciled_forecast
from src.evaluation import compute_losses, dm_test, geometric_mean


# ---------------------------------------------------------------------------
# Experiment configuration
# ---------------------------------------------------------------------------

FULL_SAMPLE = False       # set True when real data files are available
N_ASSETS = 5              # number of assets for the test run
N_DAYS = 650              # synthetic trading days per asset

# Reduced-sample rolling-window parameters (synthetic data)
REDUCED_WINDOW_SIZE = 200
REDUCED_N_OOS = 100
REDUCED_RESERVE = 21
HORIZONS_REDUCED = [1, 5]

# Full-sample parameters (real data, paper replication)
FULL_WINDOW_SIZE = 1007
FULL_N_OOS = 3880
FULL_RESERVE = 21
HORIZONS_FULL = [1, 5, 22]

MODELS = [
    'HAR',
    'SV_direct', 'PV3_direct',
    'SV_bu', 'PV3_bu',
    'SV_shr', 'SV_hac',
    'PV3_shr', 'PV3_hac',
]

ASSETS_REDUCED = ['DIA', 'AAPL', 'MSFT', 'JPM', 'GS']
ASSETS_FULL = [
    'DIA',
    'AAPL', 'AMGN', 'AXP', 'BA', 'CAT', 'CRM', 'CSCO', 'CVX',
    'DIS', 'DOW', 'GS', 'HD', 'HON', 'IBM', 'INTC', 'JNJ',
    'JPM', 'KO', 'MCD', 'MMM', 'MRK', 'MSFT', 'NKE', 'PG',
    'TRV', 'UNH', 'V', 'VZ', 'WBA', 'WMT',
]

RESULTS_DIR = Path(__file__).parent.parent / 'results'


# ---------------------------------------------------------------------------
# Synthetic data generation
# ---------------------------------------------------------------------------

def generate_synthetic_intraday_returns(
    n_days: int, n_minutes: int = 390, seed: int = 42
) -> pd.DataFrame:
    """Generate synthetic intraday returns for one asset.

    Uses a simple GARCH(1,1)-style daily variance with an intraday U-shape
    pattern. Returns a DataFrame with columns ['date', 'minute_idx', 'return'].
    """
    np.random.seed(seed)
    dates = pd.date_range('2010-01-04', periods=n_days, freq='B')
    records = []
    h = 0.0001
    for date in dates:
        h = 0.00001 + 0.1 * h + 0.85 * h * np.random.chisquare(1)
        minute_idx = np.arange(1, n_minutes + 1)
        u_shape = 1.5 - np.cos(np.pi * minute_idx / n_minutes)
        u_shape = u_shape / u_shape.mean()
        sigma_i = np.sqrt(h / n_minutes) * u_shape
        r = np.random.normal(0, sigma_i)
        for i, ri in enumerate(r):
            records.append({'date': date, 'minute_idx': i + 1, 'return': ri})
    return pd.DataFrame(records)


def generate_all_assets(n_days: int, assets: list[str]) -> dict:
    """Generate synthetic return data for every asset with different seeds."""
    print(f"  Generating synthetic data: {len(assets)} assets × {n_days} days")
    data = {}
    for i, ticker in enumerate(assets):
        data[ticker] = generate_synthetic_intraday_returns(n_days, seed=42 + i)
    return data


def _try_load_real_data(ticker: str) -> pd.DataFrame | None:
    """Attempt to load real 1-min parquet data from data/."""
    data_dir = Path(__file__).parent.parent / 'data'
    path = data_dir / f'{ticker}_1min.parquet'
    if not path.exists():
        return None
    from src.utils import filter_complete_days, compute_intraday_returns
    raw = pd.read_parquet(path)
    filtered = filter_complete_days(raw)
    return compute_intraday_returns(filtered)


# ---------------------------------------------------------------------------
# Per-asset pipeline steps
# ---------------------------------------------------------------------------

def compute_measures_for_asset(returns_df: pd.DataFrame) -> pd.DataFrame:
    """Compute daily RV, SV+, SV-, PV1, PV2, PV3 from intraday returns."""
    return build_daily_measures(returns_df)


def run_rolling_forecasts_for_asset(
    daily_measures: pd.DataFrame,
    window_size: int,
    n_oos: int,
    horizons: list[int],
    reserve: int = 21,
) -> dict:
    """Run all nine model families for a single asset.

    Returns
    -------
    dict: {model_name: {h: pd.Series of OOS forecasts}}
    Also returns intermediate residuals panels for reconciliation diagnostics
    via an internal '_residuals' key (not included in MODELS list).
    """
    rv = daily_measures['RV']
    sv_pos = daily_measures['SV_pos']
    sv_neg = daily_measures['SV_neg']
    pv1 = daily_measures['PV1']
    pv2 = daily_measures['PV2']
    pv3 = daily_measures['PV3']

    kw = dict(window_size=window_size, n_oos=n_oos, reserve=reserve)

    # ---- Top-level direct models ----
    har_fc = rolling_har_forecast(rv, horizons, **kw)
    sv_direct_fc = rolling_sv_direct_forecast(rv, sv_pos, sv_neg, horizons, **kw)
    pv3_direct_fc = rolling_pv3_direct_forecast(rv, pv1, pv2, pv3, horizons, **kw)

    # ---- Bottom-level HAR models ----
    sv_pos_fc = rolling_har_forecast(sv_pos, horizons, **kw)
    sv_neg_fc = rolling_har_forecast(sv_neg, horizons, **kw)
    pv1_fc = rolling_har_forecast(pv1, horizons, **kw)
    pv2_fc = rolling_har_forecast(pv2, horizons, **kw)
    pv3_comp_fc = rolling_har_forecast(pv3, horizons, **kw)

    # ---- Bottom-up aggregation ----
    sv_bu_fc = {h: sv_pos_fc['forecasts'][h] + sv_neg_fc['forecasts'][h] for h in horizons}
    pv3_bu_fc = {
        h: pv1_fc['forecasts'][h] + pv2_fc['forecasts'][h] + pv3_comp_fc['forecasts'][h]
        for h in horizons
    }

    # ---- MinT reconciliation (SV hierarchy: n_bottom=2) ----
    sv_hierarchy = build_hierarchy_matrices(n_bottom=2)
    sv_base_panel = {}
    sv_resid_panel = {}
    for h in horizons:
        sv_base_panel[h] = pd.concat([
            sv_direct_fc['forecasts'][h].rename('top'),
            sv_pos_fc['forecasts'][h].rename('sv_pos'),
            sv_neg_fc['forecasts'][h].rename('sv_neg'),
        ], axis=1)
        sv_resid_panel[h] = pd.concat([
            sv_direct_fc['residuals'][h].rename('top'),
            sv_pos_fc['residuals'][h].rename('sv_pos'),
            sv_neg_fc['residuals'][h].rename('sv_neg'),
        ], axis=1).dropna()

    sv_shr_fc = rolling_reconciled_forecast(
        sv_base_panel, sv_resid_panel, sv_hierarchy, 'shrinkage', window_size
    )
    sv_hac_fc = rolling_reconciled_forecast(
        sv_base_panel, sv_resid_panel, sv_hierarchy, 'hac', window_size
    )

    # ---- MinT reconciliation (PV3 hierarchy: n_bottom=3) ----
    pv3_hierarchy = build_hierarchy_matrices(n_bottom=3)
    pv3_base_panel = {}
    pv3_resid_panel = {}
    for h in horizons:
        pv3_base_panel[h] = pd.concat([
            pv3_direct_fc['forecasts'][h].rename('top'),
            pv1_fc['forecasts'][h].rename('pv1'),
            pv2_fc['forecasts'][h].rename('pv2'),
            pv3_comp_fc['forecasts'][h].rename('pv3'),
        ], axis=1)
        pv3_resid_panel[h] = pd.concat([
            pv3_direct_fc['residuals'][h].rename('top'),
            pv1_fc['residuals'][h].rename('pv1'),
            pv2_fc['residuals'][h].rename('pv2'),
            pv3_comp_fc['residuals'][h].rename('pv3'),
        ], axis=1).dropna()

    pv3_shr_fc = rolling_reconciled_forecast(
        pv3_base_panel, pv3_resid_panel, pv3_hierarchy, 'shrinkage', window_size
    )
    pv3_hac_fc = rolling_reconciled_forecast(
        pv3_base_panel, pv3_resid_panel, pv3_hierarchy, 'hac', window_size
    )

    return {
        'HAR':       har_fc['forecasts'],
        'SV_direct': sv_direct_fc['forecasts'],
        'PV3_direct': pv3_direct_fc['forecasts'],
        'SV_bu':     sv_bu_fc,
        'PV3_bu':    pv3_bu_fc,
        'SV_shr':    sv_shr_fc,
        'SV_hac':    sv_hac_fc,
        'PV3_shr':   pv3_shr_fc,
        'PV3_hac':   pv3_hac_fc,
    }


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def evaluate_forecasts(
    forecasts_dict: dict,
    daily_rv: pd.Series,
    horizons: list[int],
) -> dict:
    """Compute MSE and QLIKE for every model and horizon.

    Returns
    -------
    {model: {h: {'mse': float, 'qlike': float, 'n_floored': int}}}
    """
    results = {}
    for model, fc_by_h in forecasts_dict.items():
        results[model] = {}
        for h in horizons:
            fc_series = fc_by_h[h]
            realized_h = make_har_target(daily_rv, h).reindex(fc_series.index)
            valid = realized_h.notna() & fc_series.notna()
            losses = compute_losses(realized_h[valid].values, fc_series[valid].values)
            results[model][h] = losses
    return results


def run_dm_tests(
    forecasts_dict: dict,
    daily_rv: pd.Series,
    horizons: list[int],
) -> pd.DataFrame:
    """Run one-sided DM tests for each challenger vs each benchmark.

    Benchmarks: HAR, SV_direct, PV3_direct.
    H1: challenger has lower loss than benchmark (alternative='less').

    Returns
    -------
    pd.DataFrame with columns [model, benchmark, h, loss, statistic, pvalue, reject_5pct].
    """
    benchmarks = ['HAR', 'SV_direct', 'PV3_direct']
    rows = []
    for h in horizons:
        realized_h = make_har_target(daily_rv, h)
        for bench in benchmarks:
            bench_fc = forecasts_dict[bench][h]
            for model, fc_by_h in forecasts_dict.items():
                if model == bench:
                    continue
                model_fc = fc_by_h[h]
                common = bench_fc.index.intersection(model_fc.index)
                real_arr = realized_h.reindex(common)
                valid = real_arr.notna()
                real_v = real_arr[valid].values
                bench_v = bench_fc.reindex(common)[valid].values
                model_v = model_fc.reindex(common)[valid].values
                for loss in ('mse', 'qlike'):
                    res = dm_test(real_v, model_v, bench_v, h=h, loss=loss, alternative='less')
                    rows.append({
                        'model': model, 'benchmark': bench, 'h': h, 'loss': loss,
                        **res,
                    })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Cross-sectional aggregation
# ---------------------------------------------------------------------------

def aggregate_cross_section(
    all_asset_results: dict,
    horizons: list[int],
) -> pd.DataFrame:
    """Compute geometric-mean relative losses across assets (vs HAR benchmark).

    Returns
    -------
    pd.DataFrame with columns [model, h, mse_geomean_ratio, qlike_geomean_ratio].
    """
    rows = []
    for h in horizons:
        for model in MODELS:
            mse_ratios, qlike_ratios = [], []
            for asset_results in all_asset_results.values():
                har_mse = asset_results['HAR'][h]['mse']
                har_qlike = asset_results['HAR'][h]['qlike']
                if har_mse <= 0 or har_qlike <= 0:
                    continue
                m_mse = asset_results[model][h]['mse']
                m_qlike = asset_results[model][h]['qlike']
                if m_mse > 0:
                    mse_ratios.append(m_mse / har_mse)
                if m_qlike > 0:
                    qlike_ratios.append(m_qlike / har_qlike)
            rows.append({
                'model': model,
                'h': h,
                'mse_geomean_ratio': geometric_mean(mse_ratios) if mse_ratios else np.nan,
                'qlike_geomean_ratio': geometric_mean(qlike_ratios) if qlike_ratios else np.nan,
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _bar_chart(
    summary_df: pd.DataFrame,
    metric_col: str,
    ylabel: str,
    title: str,
    horizons: list[int],
    save_path: Path,
) -> None:
    """Plot a grouped bar chart of geometric-mean ratios by horizon."""
    fig, axes = plt.subplots(1, len(horizons), figsize=(4 * len(horizons), 5), sharey=False)
    if len(horizons) == 1:
        axes = [axes]

    colors = plt.cm.tab10(np.linspace(0, 1, len(MODELS)))

    for ax, h in zip(axes, horizons):
        sub = summary_df[summary_df['h'] == h].set_index('model')
        vals = sub[metric_col].reindex(MODELS)
        bars = ax.bar(range(len(MODELS)), vals.values, color=colors, edgecolor='black', linewidth=0.5)
        ax.axhline(1.0, color='black', linewidth=0.8, linestyle='--', label='HAR benchmark')
        ax.set_xticks(range(len(MODELS)))
        ax.set_xticklabels(MODELS, rotation=45, ha='right', fontsize=8)
        ax.set_title(f'h = {h}', fontsize=10)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_xlabel('Model', fontsize=9)

    fig.suptitle(title, fontsize=12, y=1.01)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {save_path}")


def plot_results(summary_df: pd.DataFrame, results_dir: Path, horizons: list[int]) -> None:
    """Generate and save relative MSE and QLIKE bar charts."""
    _bar_chart(
        summary_df, 'mse_geomean_ratio',
        'Relative MSE (vs HAR)',
        'Geometric-Mean Relative MSE by Horizon',
        horizons,
        results_dir / 'exp1_mse_ratios.png',
    )
    _bar_chart(
        summary_df, 'qlike_geomean_ratio',
        'Relative QLIKE (vs HAR)',
        'Geometric-Mean Relative QLIKE by Horizon',
        horizons,
        results_dir / 'exp1_qlike_ratios.png',
    )


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # ---- Select configuration ----
    if FULL_SAMPLE:
        assets = ASSETS_FULL
        window_size = FULL_WINDOW_SIZE
        n_oos = FULL_N_OOS
        reserve = FULL_RESERVE
        horizons = HORIZONS_FULL
    else:
        assets = ASSETS_REDUCED[:N_ASSETS]
        window_size = REDUCED_WINDOW_SIZE
        n_oos = REDUCED_N_OOS
        reserve = REDUCED_RESERVE
        horizons = HORIZONS_REDUCED

    print("=" * 60)
    print("Exp 1 – Realized Variance Forecasting Comparison")
    print(f"  FULL_SAMPLE : {FULL_SAMPLE}")
    print(f"  Assets      : {assets}")
    print(f"  Window      : {window_size}  |  OOS: {n_oos}  |  Reserve: {reserve}")
    print(f"  Horizons    : {horizons}")
    print("=" * 60)

    # ---- Data loading / generation ----
    all_returns = {}
    if FULL_SAMPLE:
        print("\n[1/4] Loading real intraday data ...")
        for ticker in assets:
            ret = _try_load_real_data(ticker)
            if ret is None:
                raise FileNotFoundError(
                    f"Real data not found for {ticker}. "
                    "Set FULL_SAMPLE=False to use synthetic data."
                )
            all_returns[ticker] = ret
    else:
        print("\n[1/4] Generating synthetic intraday data ...")
        all_returns = generate_all_assets(N_DAYS, assets)

    # ---- Compute daily measures ----
    print("\n[2/4] Computing daily realized measures ...")
    all_measures: dict[str, pd.DataFrame] = {}
    for ticker, ret_df in all_returns.items():
        all_measures[ticker] = compute_measures_for_asset(ret_df)
        print(f"  {ticker}: {len(all_measures[ticker])} days")

    # ---- Rolling forecasts ----
    print("\n[3/4] Running rolling forecasts ...")
    all_forecasts: dict[str, dict] = {}
    all_eval: dict[str, dict] = {}
    for ticker, measures in all_measures.items():
        print(f"  {ticker} ...")
        try:
            fc = run_rolling_forecasts_for_asset(measures, window_size, n_oos, horizons, reserve)
        except ValueError as exc:
            print(f"    Skipped ({exc})")
            continue
        all_forecasts[ticker] = fc
        all_eval[ticker] = evaluate_forecasts(fc, measures['RV'], horizons)

    if not all_eval:
        raise RuntimeError("No assets produced valid forecasts. Check data/config.")

    # ---- DM tests ----
    dm_frames = []
    for ticker, measures in all_measures.items():
        if ticker not in all_forecasts:
            continue
        dm_df = run_dm_tests(all_forecasts[ticker], measures['RV'], horizons)
        dm_df.insert(0, 'ticker', ticker)
        dm_frames.append(dm_df)
    dm_results = pd.concat(dm_frames, ignore_index=True)

    # ---- Aggregate and save ----
    print("\n[4/4] Aggregating results and saving ...")

    # Detailed per-asset results
    detail_rows = []
    for ticker, eval_res in all_eval.items():
        for model, h_res in eval_res.items():
            for h, losses in h_res.items():
                detail_rows.append({
                    'ticker': ticker, 'model': model, 'h': h,
                    'mse': losses['mse'], 'qlike': losses['qlike'],
                })
    detail_df = pd.DataFrame(detail_rows)
    detail_df.to_csv(RESULTS_DIR / 'exp1_results.csv', index=False)
    print(f"  Saved: {RESULTS_DIR / 'exp1_results.csv'}")

    # Cross-sectional summary (geometric-mean relative losses vs HAR)
    summary_df = aggregate_cross_section(all_eval, horizons)
    summary_df.to_csv(RESULTS_DIR / 'exp1_summary.csv', index=False)
    print(f"  Saved: {RESULTS_DIR / 'exp1_summary.csv'}")

    # DM test results
    dm_results.to_csv(RESULTS_DIR / 'exp1_dm_tests.csv', index=False)

    # Print summary table
    print("\nSummary – Geometric-Mean Relative Losses (vs HAR baseline = 1.0):")
    print(summary_df.to_string(index=False, float_format='{:.4f}'.format))

    # ---- Plots ----
    plot_results(summary_df, RESULTS_DIR, horizons)

    print("\nExp 1 complete.")


if __name__ == '__main__':
    main()
