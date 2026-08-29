"""
exp3_subsample_robustness.py – Subsample robustness analysis.

Reuses the synthetic-data generation and rolling-forecast pipeline from
exp1_main_replication and evaluates model performance within four
sub-periods of the out-of-sample window.  The splits approximate the
paper's calendar splits (2007-2010, 2011-2014, 2015-2019, 2020-2022)
via proportional partitioning of the OOS dates.

Usage:
    python exp/exp3_subsample_robustness.py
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
sys.path.insert(0, str(Path(__file__).parent))

from exp1_main_replication import (
    ASSETS_REDUCED,
    MODELS,
    N_DAYS,
    N_ASSETS,
    REDUCED_WINDOW_SIZE,
    REDUCED_N_OOS,
    REDUCED_RESERVE,
    HORIZONS_REDUCED,
    RESULTS_DIR,
    generate_all_assets,
    compute_measures_for_asset,
    run_rolling_forecasts_for_asset,
)
from src.har_models import make_har_target
from src.evaluation import compute_losses, dm_test, geometric_mean

SUBSAMPLE_LABELS = {
    'Period1': '2007–2010',
    'Period2': '2011–2014',
    'Period3': '2015–2019',
    'Period4': '2020–2022 (COVID)',
}


# ---------------------------------------------------------------------------
# Subsample mask definition
# ---------------------------------------------------------------------------

def define_subsample_masks(oos_dates: pd.DatetimeIndex) -> dict:
    """Partition OOS dates into four equal-length sub-periods.

    Approximates the paper's calendar splits (2007-2010, 2011-2014,
    2015-2019, 2020-2022) via proportional division.

    Returns
    -------
    dict: {'Period1': boolean array, ..., 'Period4': boolean array}
    Each boolean array has the same length as *oos_dates*.
    """
    n = len(oos_dates)
    q = n // 4
    return {
        'Period1': oos_dates.isin(oos_dates[:q]),
        'Period2': oos_dates.isin(oos_dates[q:2 * q]),
        'Period3': oos_dates.isin(oos_dates[2 * q:3 * q]),
        'Period4': oos_dates.isin(oos_dates[3 * q:]),
    }


# ---------------------------------------------------------------------------
# Subsample evaluation helpers
# ---------------------------------------------------------------------------

def evaluate_subsample(
    forecasts_dict: dict,
    daily_rv: pd.Series,
    horizons: list[int],
    mask: np.ndarray,
) -> dict:
    """Compute MSE and QLIKE for each model within a subsample mask.

    Parameters
    ----------
    forecasts_dict : {model: {h: pd.Series}} from run_rolling_forecasts_for_asset.
    daily_rv       : Full daily RV series.
    horizons       : Forecast horizons to evaluate.
    mask           : Boolean array aligned with OOS dates (True = include).

    Returns
    -------
    {model: {h: {'mse': float, 'qlike': float}}}
    """
    results = {}
    for model, fc_by_h in forecasts_dict.items():
        results[model] = {}
        for h in horizons:
            fc_series = fc_by_h[h]
            oos_dates = fc_series.index
            realized_h = make_har_target(daily_rv, h).reindex(oos_dates)

            sub_mask = mask & realized_h.notna().values & fc_series.notna().values
            if sub_mask.sum() == 0:
                results[model][h] = {'mse': np.nan, 'qlike': np.nan}
                continue

            losses = compute_losses(
                realized_h.values[sub_mask],
                fc_series.values[sub_mask],
            )
            results[model][h] = {'mse': losses['mse'], 'qlike': losses['qlike']}
    return results


def run_subsample_dm_tests(
    forecasts_dict: dict,
    daily_rv: pd.Series,
    horizons: list[int],
    mask: np.ndarray,
) -> pd.DataFrame:
    """Run one-sided DM tests within a subsample.

    H1: challenger model has lower loss than each benchmark (HAR, SV_direct, PV3_direct).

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
            oos_dates = bench_fc.index
            real_at_oos = realized_h.reindex(oos_dates)

            for model, fc_by_h in forecasts_dict.items():
                if model == bench:
                    continue
                model_fc = fc_by_h[h]
                common = bench_fc.index.intersection(model_fc.index)
                real_arr = real_at_oos.reindex(common)
                sub = mask & real_arr.notna().values

                if sub.sum() < 10:
                    continue

                real_v = real_arr.values[sub]
                bench_v = bench_fc.reindex(common).values[sub]
                model_v = model_fc.reindex(common).values[sub]

                for loss in ('mse', 'qlike'):
                    res = dm_test(real_v, model_v, bench_v, h=h, loss=loss, alternative='less')
                    rows.append({
                        'model': model, 'benchmark': bench, 'h': h, 'loss': loss,
                        **res,
                    })
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def aggregate_subsample_cross_section(
    all_asset_sub_results: dict,
    horizons: list[int],
) -> pd.DataFrame:
    """Geometric-mean relative QLIKE and MSE across assets per subsample per model.

    Parameters
    ----------
    all_asset_sub_results :
        {ticker: {period: {model: {h: {'mse': float, 'qlike': float}}}}}

    Returns
    -------
    pd.DataFrame with columns [period, model, h, mse_geomean_ratio, qlike_geomean_ratio].
    """
    rows = []
    periods = list(next(iter(all_asset_sub_results.values())).keys())
    for period in periods:
        for h in horizons:
            for model in MODELS:
                mse_ratios, qlike_ratios = [], []
                for ticker_data in all_asset_sub_results.values():
                    sub = ticker_data[period]
                    har_mse = sub['HAR'][h]['mse']
                    har_qlike = sub['HAR'][h]['qlike']
                    if not (np.isfinite(har_mse) and har_mse > 0):
                        continue
                    if not (np.isfinite(har_qlike) and har_qlike > 0):
                        continue
                    m_mse = sub[model][h]['mse']
                    m_qlike = sub[model][h]['qlike']
                    if np.isfinite(m_mse) and m_mse > 0:
                        mse_ratios.append(m_mse / har_mse)
                    if np.isfinite(m_qlike) and m_qlike > 0:
                        qlike_ratios.append(m_qlike / har_qlike)
                rows.append({
                    'period': period,
                    'model': model,
                    'h': h,
                    'mse_geomean_ratio': geometric_mean(mse_ratios) if mse_ratios else np.nan,
                    'qlike_geomean_ratio': geometric_mean(qlike_ratios) if qlike_ratios else np.nan,
                })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_regime_comparison(
    subsample_summary: pd.DataFrame,
    horizons: list[int],
    save_path: Path,
) -> None:
    """Bar chart of relative QLIKE (vs HAR) for each model across sub-periods."""
    periods = list(SUBSAMPLE_LABELS.keys())
    n_periods = len(periods)
    n_horizons = len(horizons)

    fig, axes = plt.subplots(
        n_horizons, 1,
        figsize=(max(10, 1.2 * len(MODELS)), 4 * n_horizons),
        squeeze=False,
    )

    x = np.arange(len(MODELS))
    bar_width = 0.8 / n_periods
    colors = plt.cm.Set2(np.linspace(0, 1, n_periods))

    for row_idx, h in enumerate(horizons):
        ax = axes[row_idx, 0]
        sub_h = subsample_summary[subsample_summary['h'] == h]

        for p_idx, period in enumerate(periods):
            sub_p = sub_h[sub_h['period'] == period].set_index('model')
            vals = sub_p['qlike_geomean_ratio'].reindex(MODELS).values
            offset = (p_idx - n_periods / 2 + 0.5) * bar_width
            ax.bar(
                x + offset, vals, bar_width,
                label=SUBSAMPLE_LABELS[period],
                color=colors[p_idx], edgecolor='black', linewidth=0.4,
            )

        ax.axhline(1.0, color='black', linewidth=0.8, linestyle='--')
        ax.set_xticks(x)
        ax.set_xticklabels(MODELS, rotation=40, ha='right', fontsize=8)
        ax.set_ylabel('Relative QLIKE (vs HAR)', fontsize=9)
        ax.set_title(f'h = {h}', fontsize=10)
        ax.legend(fontsize=8, loc='upper right')

    fig.suptitle('Relative QLIKE by Sub-Period', fontsize=12, y=1.01)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {save_path}")


def plot_dm_rejection_counts(
    all_dm_results: dict,
    horizons: list[int],
    save_path: Path,
) -> None:
    """Bar chart of DM-test rejection counts (5% level) per sub-period."""
    periods = list(SUBSAMPLE_LABELS.keys())
    benchmarks = ['HAR', 'SV_direct', 'PV3_direct']
    loss_types = ['mse', 'qlike']

    # Count rejections: for each period × benchmark × loss, how many challengers reject?
    rows = []
    for period, dm_df in all_dm_results.items():
        if dm_df.empty:
            continue
        for bench in benchmarks:
            for loss in loss_types:
                sub = dm_df[(dm_df['benchmark'] == bench) & (dm_df['loss'] == loss)]
                n_reject = int(sub['reject_5pct'].sum()) if not sub.empty else 0
                rows.append({
                    'period': period, 'benchmark': bench, 'loss': loss,
                    'n_rejections': n_reject,
                })

    if not rows:
        return

    count_df = pd.DataFrame(rows)
    n_bench = len(benchmarks)
    fig, axes = plt.subplots(1, len(loss_types), figsize=(7 * len(loss_types), 5))
    if len(loss_types) == 1:
        axes = [axes]

    x = np.arange(n_bench)
    bar_width = 0.8 / len(periods)
    colors = plt.cm.Set1(np.linspace(0, 1, len(periods)))

    for col_idx, loss in enumerate(loss_types):
        ax = axes[col_idx]
        sub_loss = count_df[count_df['loss'] == loss]
        for p_idx, period in enumerate(periods):
            sub_p = sub_loss[sub_loss['period'] == period].set_index('benchmark')
            vals = [sub_p.loc[b, 'n_rejections'] if b in sub_p.index else 0 for b in benchmarks]
            offset = (p_idx - len(periods) / 2 + 0.5) * bar_width
            ax.bar(x + offset, vals, bar_width,
                   label=SUBSAMPLE_LABELS[period],
                   color=colors[p_idx], edgecolor='black', linewidth=0.4)
        ax.set_xticks(x)
        ax.set_xticklabels(benchmarks, fontsize=9)
        ax.set_ylabel('DM Rejection Count (5%)', fontsize=9)
        ax.set_title(f'Loss: {loss.upper()}', fontsize=10)
        ax.legend(fontsize=8)

    fig.suptitle('DM Test Rejections by Sub-Period', fontsize=12)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {save_path}")


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    assets = ASSETS_REDUCED[:N_ASSETS]
    window_size = REDUCED_WINDOW_SIZE
    n_oos = REDUCED_N_OOS
    reserve = REDUCED_RESERVE
    horizons = HORIZONS_REDUCED

    print("=" * 60)
    print("Exp 3 – Subsample Robustness Analysis")
    print(f"  Assets   : {assets}")
    print(f"  Window   : {window_size}  |  OOS: {n_oos}  |  Reserve: {reserve}")
    print(f"  Horizons : {horizons}")
    print("=" * 60)

    # ---- Data ----
    print("\n[1/4] Generating synthetic data ...")
    all_returns = generate_all_assets(N_DAYS, assets)

    print("\n[2/4] Computing daily measures ...")
    all_measures: dict[str, pd.DataFrame] = {}
    for ticker, ret_df in all_returns.items():
        all_measures[ticker] = compute_measures_for_asset(ret_df)
        print(f"  {ticker}: {len(all_measures[ticker])} days")

    # ---- Rolling forecasts ----
    print("\n[3/4] Running rolling forecasts ...")
    all_forecasts: dict[str, dict] = {}
    for ticker, measures in all_measures.items():
        print(f"  {ticker} ...")
        try:
            fc = run_rolling_forecasts_for_asset(measures, window_size, n_oos, horizons, reserve)
        except ValueError as exc:
            print(f"    Skipped ({exc})")
            continue
        all_forecasts[ticker] = fc

    if not all_forecasts:
        raise RuntimeError("No valid forecasts produced.")

    # ---- Define subsample masks from first available asset's OOS dates ----
    ref_ticker = next(iter(all_forecasts))
    ref_h = horizons[0]
    oos_dates = pd.DatetimeIndex(all_forecasts[ref_ticker]['HAR'][ref_h].index)
    masks = define_subsample_masks(oos_dates)

    print(f"\nOOS period: {oos_dates[0].date()} – {oos_dates[-1].date()}  ({len(oos_dates)} days)")
    for period, mask in masks.items():
        n = int(mask.sum())
        first = oos_dates[mask][0].date() if n > 0 else 'N/A'
        last = oos_dates[mask][-1].date() if n > 0 else 'N/A'
        print(f"  {period} ({SUBSAMPLE_LABELS[period]}): {n} days  [{first} – {last}]")

    # ---- Subsample evaluation ----
    print("\n[4/4] Evaluating per subsample ...")
    all_asset_sub_results: dict[str, dict] = {}
    all_dm_by_period: dict[str, list] = {p: [] for p in masks}

    for ticker, measures in all_measures.items():
        if ticker not in all_forecasts:
            continue
        fc = all_forecasts[ticker]
        rv = measures['RV']
        sub_results = {}
        for period, mask in masks.items():
            sub_results[period] = evaluate_subsample(fc, rv, horizons, np.asarray(mask))
            dm_df = run_subsample_dm_tests(fc, rv, horizons, np.asarray(mask))
            if not dm_df.empty:
                dm_df.insert(0, 'ticker', ticker)
                all_dm_by_period[period].append(dm_df)
        all_asset_sub_results[ticker] = sub_results

    # Consolidate DM results per period
    dm_period_dfs: dict[str, pd.DataFrame] = {}
    for period, frames in all_dm_by_period.items():
        dm_period_dfs[period] = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    # ---- Aggregate cross-sectionally ----
    subsample_summary = aggregate_subsample_cross_section(all_asset_sub_results, horizons)

    # ---- Save results ----
    subsample_summary.to_csv(RESULTS_DIR / 'exp3_subsample_results.csv', index=False)
    print(f"\n  Saved: {RESULTS_DIR / 'exp3_subsample_results.csv'}")

    # DM rejection counts per period (flat CSV)
    dm_reject_rows = []
    for period, dm_df in dm_period_dfs.items():
        if dm_df.empty:
            continue
        for _, row in dm_df.iterrows():
            dm_reject_rows.append({'period': period, **row.to_dict()})
    if dm_reject_rows:
        pd.DataFrame(dm_reject_rows).to_csv(
            RESULTS_DIR / 'exp3_dm_tests.csv', index=False
        )
        print(f"  Saved: {RESULTS_DIR / 'exp3_dm_tests.csv'}")

    # Summary of DM rejection counts
    print("\nDM Test Rejection Counts (5% level, H1: challenger < benchmark):")
    for period, dm_df in dm_period_dfs.items():
        if dm_df.empty:
            print(f"  {period}: (no data)")
            continue
        n_total = len(dm_df)
        n_rej = int(dm_df['reject_5pct'].sum())
        print(f"  {period} ({SUBSAMPLE_LABELS[period]}): {n_rej}/{n_total} "
              f"({100 * n_rej / n_total:.1f}%)")

    # Print summary table
    print("\nSubsample relative QLIKE summary (geometric mean vs HAR = 1.0):")
    pivot = subsample_summary.pivot_table(
        index=['period', 'model'], columns='h', values='qlike_geomean_ratio'
    )
    print(pivot.to_string(float_format='{:.4f}'.format))

    # ---- Plots ----
    plot_regime_comparison(
        subsample_summary, horizons, RESULTS_DIR / 'exp3_regime_comparison.png'
    )
    plot_dm_rejection_counts(
        dm_period_dfs, horizons, RESULTS_DIR / 'exp3_dm_rejections.png'
    )

    print("\nExp 3 complete.")


if __name__ == '__main__':
    main()
