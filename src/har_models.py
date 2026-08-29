"""
har_models.py – HAR model estimation and rolling forecast engine.

All models use OLS (statsmodels) with direct multi-step estimation:
  - For horizon h, the target is x_{t:t+h} = (1/h) * sum_{i=0}^{h-1} x_{t+i}
  - Separate models are fitted for each horizon (direct, not iterated)
  - Rolling estimation window of 1007 training days
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm


# ---------------------------------------------------------------------------
# Target and regressor construction
# ---------------------------------------------------------------------------

def make_har_target(series: pd.Series, h: int) -> pd.Series:
    """Compute the h-day ahead average target at each forecast origin t.

    target_t = (1/h) * sum_{i=0}^{h-1} x_{t+i}

    Equivalent to the h-period centred forward rolling mean aligned so that
    the value at index t is the average of x_t through x_{t+h-1}.

    Parameters
    ----------
    series : Daily time series indexed by date.
    h      : Forecast horizon (e.g. 1, 5, 22).

    Returns
    -------
    pd.Series with the same index as *series*.  The last h-1 entries are NaN
    because the required future observations do not exist.
    """
    # rolling(h).mean() at position k equals mean(x_{k-h+1}, ..., x_k).
    # Shift backward by h-1 so position t maps to mean(x_t, ..., x_{t+h-1}).
    return series.rolling(h, min_periods=h).mean().shift(-(h - 1))


def make_har_regressors(series: pd.Series, date_index) -> pd.DataFrame:
    """Compute HAR regressors (const, lag1, lag5, lag22) for *date_index*.

    Regressors at forecast origin t are built exclusively from observations
    strictly before t (no look-ahead):
      lag1  = x_{t-1}
      lag5  = mean(x_{t-1}, ..., x_{t-5})
      lag22 = mean(x_{t-1}, ..., x_{t-22})

    Parameters
    ----------
    series     : Full daily series (must span all dates needed for lags).
    date_index : Iterable of dates at which regressors are evaluated.

    Returns
    -------
    pd.DataFrame with columns ['const', 'lag1', 'lag5', 'lag22'],
    index = date_index.  Rows that require missing history are NaN.
    """
    # Shift once so lag1[t] = series[t-1]; then rolling operates on past only.
    s_lag = series.shift(1)

    df = pd.DataFrame(
        {
            "const": 1.0,
            "lag1": s_lag,
            "lag5": s_lag.rolling(5, min_periods=5).mean(),
            "lag22": s_lag.rolling(22, min_periods=22).mean(),
        },
        index=series.index,
    )
    return df.loc[date_index]


# ---------------------------------------------------------------------------
# OLS fitting and point forecast
# ---------------------------------------------------------------------------

def fit_har_ols(X: pd.DataFrame, y: pd.Series) -> dict:
    """Fit a HAR model by OLS after aligning and dropping NaN rows.

    Parameters
    ----------
    X : Regressor DataFrame (must already contain a constant column).
    y : Target Series.

    Returns
    -------
    dict with keys:
      'coef'      – pd.Series of OLS coefficients (index = X columns)
      'residuals' – pd.Series of in-sample residuals (index = training dates)
      'fitted'    – pd.Series of fitted values (index = training dates)
    """
    combined = pd.concat([y.rename("__y__"), X], axis=1).dropna()
    if combined.empty:
        raise ValueError("fit_har_ols: no valid observations after dropping NaN.")

    Y_clean = combined["__y__"]
    X_clean = combined.drop(columns="__y__")

    result = sm.OLS(Y_clean, X_clean).fit()
    return {
        "coef": result.params,
        "residuals": result.resid,
        "fitted": result.fittedvalues,
    }


def forecast_har(model_params: dict, X_forecast: pd.DataFrame) -> float:
    """Generate a point forecast from a fitted HAR model.

    Parameters
    ----------
    model_params : dict returned by fit_har_ols.
    X_forecast   : Single-row DataFrame with the same columns used in fitting.

    Returns
    -------
    Scalar forecast.
    """
    coef = model_params["coef"]
    # Align columns so order matches; missing columns default to NaN and will
    # propagate visibly rather than silently.
    x_vec = X_forecast[coef.index].values.ravel()
    return float(x_vec @ coef.values)


# ---------------------------------------------------------------------------
# General rolling direct forecast
# ---------------------------------------------------------------------------

def rolling_direct_forecast(
    target_series: pd.Series,
    regressor_dict: dict[str, pd.Series],
    horizons: list[int],
    window_size: int = 1007,
    n_oos: int = 3880,
    reserve: int = 21,
) -> dict:
    """Rolling direct multi-step forecast with user-specified regressors.

    For each horizon h a *separate* OLS model is estimated:
        target_{t,h} ~ const + sum_k beta_k * regressor_k_{t}

    where target_{t,h} = (1/h) * sum_{i=0}^{h-1} target_series_{t+i} and
    regressor_k_{t} is the k-th entry of regressor_dict evaluated at t.

    Parameters
    ----------
    target_series   : Daily realised-variance series to be forecast.
    regressor_dict  : Ordered dict of {'name': pd.Series} used as right-hand-
                      side variables (evaluated at the forecast origin).
                      Each series is used with a lag of 1 relative to the
                      forecast origin (i.e. the series value at t is already
                      the lagged value; no additional shifting is applied).
    horizons        : List of forecast horizons (e.g. [1, 5, 22]).
    window_size     : Number of training observations per rolling window.
    n_oos           : Number of out-of-sample forecast origins.
    reserve         : Dates reserved at the tail so h-step targets exist.

    Returns
    -------
    dict with keys:
      'forecasts'  – {h: pd.Series} of OOS point forecasts indexed by fc date
      'residuals'  – {h: pd.Series} of in-sample OLS residuals from the
                     *initial* training window, used for covariance estimation
    """
    # Combine all regressor series into a single DataFrame aligned to the
    # target's index.
    reg_frame = pd.DataFrame(regressor_dict, index=target_series.index)
    reg_frame.insert(0, "const", 1.0)

    all_dates = target_series.index
    required = window_size + n_oos + reserve
    if len(all_dates) < required:
        raise ValueError(
            f"rolling_direct_forecast: need at least {required} dates "
            f"({window_size} train + {n_oos} OOS + {reserve} reserve), "
            f"got {len(all_dates)}."
        )

    out_forecasts: dict[int, dict] = {h: {} for h in horizons}
    out_residuals: dict[int, pd.Series] = {}

    for h in horizons:
        target_h = make_har_target(target_series, h)

        fc_dates = []
        fc_vals = []
        for j in range(n_oos):
            train_idx = all_dates[j : j + window_size]
            fc_date = all_dates[j + window_size]

            X_train = reg_frame.loc[train_idx]
            y_train = target_h.loc[train_idx]

            model = fit_har_ols(X_train, y_train)

            X_fc = reg_frame.loc[[fc_date]]
            fc_dates.append(fc_date)
            fc_vals.append(forecast_har(model, X_fc))

        out_forecasts[h] = pd.Series(fc_vals, index=fc_dates)

        # Residuals from initial window for covariance estimation.
        init_idx = all_dates[0:window_size]
        init_model = fit_har_ols(reg_frame.loc[init_idx], target_h.loc[init_idx])
        out_residuals[h] = init_model["residuals"]

    return {"forecasts": out_forecasts, "residuals": out_residuals}


# ---------------------------------------------------------------------------
# Standard HAR rolling forecast
# ---------------------------------------------------------------------------

def rolling_har_forecast(
    series: pd.Series,
    horizons: list[int],
    window_size: int = 1007,
    n_oos: int = 3880,
    reserve: int = 21,
) -> dict:
    """Run rolling HAR forecasts for all horizons.

    Model for each horizon h:
        target_{t,h} ~ const + x_{t-1} + mean(x_{t-1:t-5}) + mean(x_{t-1:t-22})

    where target_{t,h} = (1/h) * sum_{i=0}^{h-1} x_{t+i}.

    Separate OLS models are fitted for each h (direct multi-step estimation).

    Parameters
    ----------
    series      : Daily series indexed by date (e.g. realised variance).
    horizons    : List of forecast horizons, e.g. [1, 5, 22].
    window_size : Number of training days per rolling window (default 1007).
    n_oos       : Number of out-of-sample forecast origins (default 3880).
    reserve     : Days reserved at the tail for h-step target availability.

    Returns
    -------
    dict with keys:
      'forecasts' – {h: pd.Series of OOS point forecasts indexed by fc date}
      'residuals' – {h: pd.Series of in-sample OLS residuals from the initial
                    training window, for covariance estimation}
    """
    all_dates = series.index
    required = window_size + n_oos + reserve
    if len(all_dates) < required:
        raise ValueError(
            f"rolling_har_forecast: need at least {required} dates, "
            f"got {len(all_dates)}."
        )

    # Precompute regressor matrix for the entire series once.
    X_full = make_har_regressors(series, all_dates)

    out_forecasts: dict[int, pd.Series] = {}
    out_residuals: dict[int, pd.Series] = {}

    for h in horizons:
        target_h = make_har_target(series, h)

        fc_dates = []
        fc_vals = []
        for j in range(n_oos):
            train_idx = all_dates[j : j + window_size]
            fc_date = all_dates[j + window_size]

            model = fit_har_ols(X_full.loc[train_idx], target_h.loc[train_idx])

            fc_vals.append(forecast_har(model, X_full.loc[[fc_date]]))
            fc_dates.append(fc_date)

        out_forecasts[h] = pd.Series(fc_vals, index=fc_dates)

        # Initial-window in-sample residuals for covariance estimation.
        init_model = fit_har_ols(
            X_full.loc[all_dates[0:window_size]],
            target_h.loc[all_dates[0:window_size]],
        )
        out_residuals[h] = init_model["residuals"]

    return {"forecasts": out_forecasts, "residuals": out_residuals}


# ---------------------------------------------------------------------------
# SV (semi-variance) direct HAR forecast
# ---------------------------------------------------------------------------

def rolling_sv_direct_forecast(
    rv: pd.Series,
    sv_pos: pd.Series,
    sv_neg: pd.Series,
    horizons: list[int],
    window_size: int = 1007,
    n_oos: int = 3880,
    reserve: int = 21,
) -> dict:
    """Rolling direct HAR-SV forecast for top-level RV.

    Model for each horizon h:
        RV_target_{t,h} ~ const
                        + SV+_{t-1}
                        + SV-_{t-1}
                        + mean(RV_{t-1:t-5})
                        + mean(RV_{t-1:t-22})

    The SV regressors use only the most-recent lag; the weekly and monthly
    aggregation terms use the top-level RV (consistent with Patton & Sheppard
    2015 style SV models).

    Parameters
    ----------
    rv      : Daily realised-variance series.
    sv_pos  : Daily positive semi-variance series.
    sv_neg  : Daily negative semi-variance series.
    horizons, window_size, n_oos, reserve : See rolling_har_forecast.

    Returns
    -------
    dict with keys 'forecasts' and 'residuals' (same structure as
    rolling_har_forecast).
    """
    s = rv.shift(1)                                    # x_{t-1}
    rv5 = s.rolling(5, min_periods=5).mean()           # mean(x_{t-1:t-5})
    rv22 = s.rolling(22, min_periods=22).mean()        # mean(x_{t-1:t-22})

    regressors = {
        "sv_pos": sv_pos.shift(1),
        "sv_neg": sv_neg.shift(1),
        "rv5": rv5,
        "rv22": rv22,
    }
    return rolling_direct_forecast(rv, regressors, horizons, window_size, n_oos, reserve)


# ---------------------------------------------------------------------------
# PV(3) (partial-variance) direct HAR forecast
# ---------------------------------------------------------------------------

def rolling_pv3_direct_forecast(
    rv: pd.Series,
    pv1: pd.Series,
    pv2: pd.Series,
    pv3: pd.Series,
    horizons: list[int],
    window_size: int = 1007,
    n_oos: int = 3880,
    reserve: int = 21,
) -> dict:
    """Rolling direct HAR-PV(3) forecast for top-level RV.

    Model for each horizon h:
        RV_target_{t,h} ~ const
                        + PV1_{t-1}
                        + PV2_{t-1}
                        + PV3_{t-1}
                        + mean(RV_{t-1:t-5})
                        + mean(RV_{t-1:t-22})

    Parameters
    ----------
    rv  : Daily realised-variance series.
    pv1 : Daily first partial-variance series.
    pv2 : Daily second partial-variance series.
    pv3 : Daily third partial-variance series.
    horizons, window_size, n_oos, reserve : See rolling_har_forecast.

    Returns
    -------
    dict with keys 'forecasts' and 'residuals'.
    """
    s = rv.shift(1)
    rv5 = s.rolling(5, min_periods=5).mean()
    rv22 = s.rolling(22, min_periods=22).mean()

    regressors = {
        "pv1": pv1.shift(1),
        "pv2": pv2.shift(1),
        "pv3": pv3.shift(1),
        "rv5": rv5,
        "rv22": rv22,
    }
    return rolling_direct_forecast(rv, regressors, horizons, window_size, n_oos, reserve)
