"""
evaluation.py – Forecast evaluation engine.

Provides:
  - MSE and QLIKE loss functions
  - Diebold-Mariano (1995) test with Newey-West HAC variance
  - Model Confidence Set (Hansen, Lunde & Nason 2011) via circular block bootstrap
  - Cross-sectional summary utilities (relative losses, geometric means)
"""

from __future__ import annotations

import warnings
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import stats


# ---------------------------------------------------------------------------
# Loss functions
# ---------------------------------------------------------------------------

def mse_loss(realized: np.ndarray, forecast: np.ndarray) -> float:
    """Mean squared error.

    Parameters
    ----------
    realized : Array of realised values.
    forecast : Array of point forecasts (same shape as *realized*).

    Returns
    -------
    Scalar MSE.
    """
    realized = np.asarray(realized, dtype=float)
    forecast = np.asarray(forecast, dtype=float)
    return float(np.mean((realized - forecast) ** 2))


def qlike_loss(
    realized: np.ndarray,
    forecast: np.ndarray,
    floor: float = 1e-12,
) -> dict:
    """Quasi-likelihood (QLIKE) loss for variance forecasts.

    QLIKE = mean( r/f - log(r/f) - 1 )

    where r = realized and f = forecast.  This loss is strictly proper for
    the variance and penalises under-prediction more than over-prediction.

    Forecasts below *floor* are replaced by *floor* to guarantee numerical
    validity (log is undefined for non-positive values).  The number of
    floored observations is reported so that systematic flooring can be
    detected and documented as a methodological deviation.

    Parameters
    ----------
    realized : Array of realised variance values (must be non-negative).
    forecast : Array of variance forecasts.
    floor    : Minimum value applied to forecast before division (default 1e-12).

    Returns
    -------
    dict with keys:
      'qlike'         – scalar mean QLIKE loss
      'n_floored'     – number of observations where forecast was floored
    """
    realized = np.asarray(realized, dtype=float)
    forecast = np.asarray(forecast, dtype=float)

    floored = np.maximum(forecast, floor)
    n_floored = int(np.sum(forecast < floor))

    if n_floored > 0:
        warnings.warn(
            f"qlike_loss: {n_floored} forecast(s) below floor={floor}; "
            "replaced with floor value.  Results may deviate from true QLIKE.",
            RuntimeWarning,
            stacklevel=2,
        )

    ratio = realized / floored
    loss = float(np.mean(ratio - np.log(ratio) - 1.0))
    return {"qlike": loss, "n_floored": n_floored}


def compute_losses(realized: np.ndarray, forecast: np.ndarray) -> dict:
    """Compute MSE and QLIKE together.

    Parameters
    ----------
    realized : Array of realised values.
    forecast : Array of point forecasts.

    Returns
    -------
    dict with keys 'mse', 'qlike', 'n_floored'.
    """
    mse = mse_loss(realized, forecast)
    qlike_result = qlike_loss(realized, forecast)
    return {"mse": mse, "qlike": qlike_result["qlike"], "n_floored": qlike_result["n_floored"]}


# ---------------------------------------------------------------------------
# Newey-West long-run variance
# ---------------------------------------------------------------------------

def newey_west_variance(x: np.ndarray, lags: int) -> float:
    """Newey-West (Bartlett kernel) long-run variance estimator.

    NW = gamma(0) + 2 * sum_{j=1}^{lags} w_j * gamma(j)

    where w_j = 1 - j/(lags+1)  (Bartlett kernel weight)
      and gamma(j) = (1/T) * sum_{t=j}^{T-1} (x_t - x_bar)(x_{t-j} - x_bar).

    Parameters
    ----------
    x    : 1-D array of the time series (e.g. loss differential).
    lags : Bandwidth (number of lags to include).

    Returns
    -------
    Scalar long-run variance estimate (NW hat).
    """
    x = np.asarray(x, dtype=float)
    T = len(x)
    x_dm = x - x.mean()

    # Lag-0 autocovariance
    nw = np.dot(x_dm, x_dm) / T

    for j in range(1, lags + 1):
        weight = 1.0 - j / (lags + 1)
        gamma_j = np.dot(x_dm[j:], x_dm[:-j]) / T
        nw += 2.0 * weight * gamma_j

    return float(nw)


# ---------------------------------------------------------------------------
# Diebold-Mariano test
# ---------------------------------------------------------------------------

def dm_test(
    realized: np.ndarray,
    forecast1: np.ndarray,
    forecast2: np.ndarray,
    h: int = 1,
    loss: str = "mse",
    alternative: str = "less",
) -> dict:
    """One-sided Diebold-Mariano (1995) test of equal predictive accuracy.

    Tests H0: E[L(e1_t) - L(e2_t)] = 0
    vs H1: E[L(e1_t) - L(e2_t)] < 0  (alternative='less', model1 is better)
        or E[L(e1_t) - L(e2_t)] > 0  (alternative='greater', model2 is better)

    For h > 1, the optimal h-step loss differential is autocorrelated up to
    order h-1, so Newey-West variance with lags = h-1 is used.  For h = 1,
    the standard sample variance is used.

    Parameters
    ----------
    realized  : Array of realised values.
    forecast1 : Array of forecasts from model 1.
    forecast2 : Array of forecasts from model 2.
    h         : Forecast horizon (used to set Newey-West lags = h-1).
    loss      : 'mse' (squared error) or 'qlike' (quasi-likelihood).
    alternative : 'less'    – H1: model 1 has lower loss (one-sided left)
                  'greater' – H1: model 2 has lower loss (one-sided right)
                  'two-sided' – standard two-sided test

    Returns
    -------
    dict with keys:
      'statistic'   – DM test statistic (asymptotically N(0,1) under H0)
      'pvalue'      – p-value for the specified alternative
      'reject_5pct' – bool, True if p-value < 0.05
      'loss_diff_mean' – mean of the loss differential d_t
    """
    realized = np.asarray(realized, dtype=float)
    forecast1 = np.asarray(forecast1, dtype=float)
    forecast2 = np.asarray(forecast2, dtype=float)

    e1 = realized - forecast1
    e2 = realized - forecast2

    if loss == "mse":
        L1 = e1 ** 2
        L2 = e2 ** 2
    elif loss == "qlike":
        floor = 1e-12
        f1_fl = np.maximum(forecast1, floor)
        f2_fl = np.maximum(forecast2, floor)
        L1 = realized / f1_fl - np.log(realized / f1_fl) - 1.0
        L2 = realized / f2_fl - np.log(realized / f2_fl) - 1.0
    else:
        raise ValueError(f"dm_test: loss must be 'mse' or 'qlike', got '{loss}'.")

    d = L1 - L2
    T = len(d)
    d_bar = d.mean()

    # Newey-West long-run variance with lags = max(h-1, 0).
    nw_lags = max(h - 1, 0)
    if nw_lags == 0:
        # For h=1 the standard (uncorrected) variance suffices.
        nw_var = float(np.var(d, ddof=0))
    else:
        nw_var = newey_west_variance(d, lags=nw_lags)

    se = np.sqrt(max(nw_var, 1e-16) / T)
    stat = d_bar / se

    if alternative == "less":
        # H1: d_bar < 0  →  small (left-tail) p-value favours model 1
        pvalue = float(stats.norm.cdf(stat))
    elif alternative == "greater":
        pvalue = float(stats.norm.sf(stat))
    elif alternative == "two-sided":
        pvalue = float(2.0 * stats.norm.cdf(-abs(stat)))
    else:
        raise ValueError(
            f"dm_test: alternative must be 'less', 'greater', or 'two-sided', "
            f"got '{alternative}'."
        )

    return {
        "statistic": float(stat),
        "pvalue": pvalue,
        "reject_5pct": pvalue < 0.05,
        "loss_diff_mean": float(d_bar),
    }


# ---------------------------------------------------------------------------
# Model Confidence Set  (Hansen, Lunde & Nason 2011)
# ---------------------------------------------------------------------------

def _circular_block_bootstrap_indices(T: int, block_length: int, rng: np.random.Generator) -> np.ndarray:
    """Generate circular block bootstrap row indices of length T.

    Blocks of consecutive observations are sampled with circular wrap-around
    to preserve short-run temporal dependence (Politis & Romano 1992).

    Parameters
    ----------
    T            : Sample size.
    block_length : Length of each block.
    rng          : numpy random Generator.

    Returns
    -------
    Index array of length T.
    """
    n_blocks = int(np.ceil(T / block_length))
    starts = rng.integers(0, T, size=n_blocks)
    idx = np.concatenate(
        [np.arange(s, s + block_length) % T for s in starts]
    )
    return idx[:T]


def _compute_t_stats(losses_active: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute MCS t-statistics for the active model set.

    For each active model i:
        d_{i,t} = L_{i,t} - (1/|M|) * sum_j L_{j,t}   ← relative loss
        d_bar_i = mean(d_{i,t})

    The t-statistic is d_bar_i / se_i where se_i is set to 1 here; the
    caller scales using bootstrap standard errors.

    Parameters
    ----------
    losses_active : (T x M) loss matrix for the active model set.

    Returns
    -------
    (d_it, d_bar) – (T x M) centred loss differences and their (M,) means.
    """
    M = losses_active.shape[1]
    # Relative loss of model i vs the equal-weighted average.
    mean_loss = losses_active.mean(axis=1, keepdims=True)   # (T, 1)
    d_it = losses_active - mean_loss                         # (T, M)
    d_bar = d_it.mean(axis=0)                               # (M,)
    return d_it, d_bar


def model_confidence_set(
    losses: np.ndarray,
    n_bootstrap: int = 10_000,
    block_length: int = 22,
    alpha: float = 0.20,
    seed: int | None = None,
) -> dict:
    """Model Confidence Set (MCS) with T_max statistic and block bootstrap.

    Implements the elimination algorithm of Hansen, Lunde & Nason (2011):
      1. Start with the full set of n_models models.
      2. Compute T_max = max_i t_i where t_i = d_bar_i / se_i.
      3. Approximate the null distribution of T_max via circular block bootstrap.
      4. p-value = fraction of bootstrap T_max exceeding the observed T_max.
      5. If p-value < alpha: eliminate the model with the largest t_i and
         record its p-value.  Else: all remaining models survive.
      6. Surviving models receive p-value = max(accumulated p-values).

    The 80% MCS (alpha=0.20) includes all models whose p-value exceeds 0.20.

    Parameters
    ----------
    losses      : (T x n_models) matrix of per-period loss values.
    n_bootstrap : Number of circular block bootstrap resamples.
    block_length: Bootstrap block length (default 22 ≈ 1 trading month).
    alpha       : Significance level for model elimination (default 0.20).
    seed        : Random seed for reproducibility.

    Returns
    -------
    dict with keys:
      'pvalues'       – (n_models,) array of MCS p-values
      'included_80pct'– (n_models,) boolean array, True if model is in 80% MCS
    """
    losses = np.asarray(losses, dtype=float)
    if losses.ndim != 2:
        raise ValueError("model_confidence_set: losses must be a 2-D (T x n_models) array.")

    T, n_models = losses.shape
    rng = np.random.default_rng(seed)

    pvalues = np.zeros(n_models, dtype=float)
    active = list(range(n_models))          # global indices of surviving models
    accumulated_pval = 0.0                  # running max p-value for survivors

    while len(active) > 1:
        L_act = losses[:, active]            # (T x M)
        M = len(active)

        d_it, d_bar = _compute_t_stats(L_act)

        # --- Bootstrap standard errors ---
        # For each bootstrap sample, resample rows and compute d_bar^*(b).
        boot_d_bar = np.empty((n_bootstrap, M), dtype=float)
        for b in range(n_bootstrap):
            idx = _circular_block_bootstrap_indices(T, block_length, rng)
            d_it_b = d_it[idx]
            # Centre to impose H0 (E[d] = 0) in the bootstrap world.
            boot_d_bar[b] = d_it_b.mean(axis=0) - d_bar

        # Bootstrap standard error for each model.
        se = boot_d_bar.std(axis=0, ddof=0)
        se = np.maximum(se, 1e-16)           # guard against degenerate se

        # Observed T_max statistic.
        t_stats = d_bar / se
        t_max_obs = float(t_stats.max())

        # Bootstrap distribution of T_max (already centred at 0).
        t_max_boot = (boot_d_bar / se).max(axis=1)    # (n_bootstrap,)
        p_val = float((t_max_boot >= t_max_obs).mean())

        # Accumulate p-values for proper multiple-step MCS p-values.
        accumulated_pval = max(accumulated_pval, p_val)

        if p_val < alpha:
            # Eliminate the worst model (highest relative t-statistic).
            worst_local = int(t_stats.argmax())
            worst_global = active[worst_local]
            pvalues[worst_global] = accumulated_pval
            active.pop(worst_local)
        else:
            # All remaining models are retained; assign accumulated p-value.
            for idx_g in active:
                pvalues[idx_g] = accumulated_pval
            break

    # Last surviving model (if elimination ran to completion).
    if len(active) == 1:
        pvalues[active[0]] = max(accumulated_pval, 1.0)

    return {
        "pvalues": pvalues,
        "included_80pct": pvalues > alpha,
    }


# ---------------------------------------------------------------------------
# Summary and aggregation utilities
# ---------------------------------------------------------------------------

def compute_relative_losses(losses_dict: dict, benchmark_key: str) -> dict:
    """Compute MSE and QLIKE ratios relative to a benchmark model.

    Parameters
    ----------
    losses_dict   : {'model_name': {'mse': float, 'qlike': float}} mapping.
    benchmark_key : Key of the benchmark model in losses_dict.

    Returns
    -------
    {'model_name': {'rmse': float, 'rqlike': float}} where ratios are
    model_loss / benchmark_loss.  Values > 1 indicate worse performance.
    """
    bench = losses_dict[benchmark_key]
    bench_mse = bench["mse"]
    bench_qlike = bench["qlike"]

    if bench_mse == 0 or bench_qlike == 0:
        raise ValueError(
            "compute_relative_losses: benchmark has zero loss; relative ratios undefined."
        )

    return {
        name: {
            "rmse": vals["mse"] / bench_mse,
            "rqlike": vals["qlike"] / bench_qlike,
        }
        for name, vals in losses_dict.items()
    }


def geometric_mean(values: Sequence[float]) -> float:
    """Compute the geometric mean for cross-sectional aggregation of ratios.

    Using log-space arithmetic for numerical stability.

    Parameters
    ----------
    values : Positive values (e.g. relative loss ratios).

    Returns
    -------
    Scalar geometric mean.
    """
    arr = np.asarray(values, dtype=float)
    if np.any(arr <= 0):
        raise ValueError("geometric_mean: all values must be strictly positive.")
    return float(np.exp(np.mean(np.log(arr))))


def arithmetic_mean(values: Sequence[float]) -> float:
    """Arithmetic mean.

    Parameters
    ----------
    values : Numeric values.

    Returns
    -------
    Scalar arithmetic mean.
    """
    return float(np.mean(np.asarray(values, dtype=float)))


def summarize_cross_section(
    stock_results: dict,
    models: list[str],
    horizons: list[int],
    benchmark_model: str,
) -> pd.DataFrame:
    """Generate a cross-sectional summary table with geometric mean ratios.

    Parameters
    ----------
    stock_results  : {ticker: {model: {h: {'mse': float, 'qlike': float}}}}
    models         : List of model names to include (ordered as desired).
    horizons       : List of forecast horizons.
    benchmark_model: The reference model for relative-loss computation.

    Returns
    -------
    pd.DataFrame with MultiIndex columns (metric, horizon) and models as rows.
    Entries are geometric means of relative MSE and QLIKE across stocks.
    """
    tickers = list(stock_results.keys())

    # Collect per-stock relative losses for each (model, horizon, metric).
    records: dict[tuple[str, int, str], list[float]] = {}
    for ticker in tickers:
        ticker_data = stock_results[ticker]
        for h in horizons:
            bench_mse = ticker_data[benchmark_model][h]["mse"]
            bench_qlike = ticker_data[benchmark_model][h]["qlike"]
            for model in models:
                val = ticker_data[model][h]
                rel_mse = val["mse"] / bench_mse if bench_mse != 0 else np.nan
                rel_qlike = val["qlike"] / bench_qlike if bench_qlike != 0 else np.nan
                records.setdefault((model, h, "rmse"), []).append(rel_mse)
                records.setdefault((model, h, "rqlike"), []).append(rel_qlike)

    # Aggregate via geometric mean across tickers.
    rows = []
    for model in models:
        row: dict = {"model": model}
        for h in horizons:
            for metric in ("rmse", "rqlike"):
                vals = records.get((model, h, metric), [])
                finite_vals = [v for v in vals if np.isfinite(v) and v > 0]
                row[(metric, h)] = geometric_mean(finite_vals) if finite_vals else np.nan
        rows.append(row)

    df = pd.DataFrame(rows).set_index("model")
    df.columns = pd.MultiIndex.from_tuples(df.columns, names=["metric", "horizon"])
    return df
