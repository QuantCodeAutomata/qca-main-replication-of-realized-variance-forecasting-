"""
utils.py – Shared utility functions for the realized variance forecasting project.

Covers:
  - NYSE trading calendar
  - Filtering complete-day observations
  - Intraday log-return computation
  - Rolling estimation-window date generation
  - HAR feature construction
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal


# ---------------------------------------------------------------------------
# Trading calendar
# ---------------------------------------------------------------------------

def get_trading_days(start_date: str, to_date: str) -> list[pd.Timestamp]:
    """
    Return a sorted list of NYSE trading days in [start_date, to_date].

    Parameters
    ----------
    start_date : Inclusive start, 'YYYY-MM-DD'.
    to_date    : Inclusive end,   'YYYY-MM-DD'.

    Returns
    -------
    List of pd.Timestamp (midnight, timezone-naive) for each NYSE session.
    """
    nyse = mcal.get_calendar("NYSE")
    schedule = nyse.schedule(start_date=start_date, end_date=to_date)
    trading_days = mcal.date_range(schedule, frequency="1D")
    # date_range returns timestamps with tz info; normalise to midnight tz-naive
    return [ts.normalize().tz_localize(None) for ts in trading_days]


# ---------------------------------------------------------------------------
# Data quality filter
# ---------------------------------------------------------------------------

def filter_complete_days(
    df_1min: pd.DataFrame,
    n_minutes: int = 390,
) -> pd.DataFrame:
    """
    Keep only calendar days with *exactly* n_minutes=390 one-minute bars.

    The standard NYSE continuous session runs 09:30–16:00, giving exactly
    390 one-minute bars per day.  Days with early closures, data gaps, or
    extra bars are dropped.

    Parameters
    ----------
    df_1min   : DataFrame indexed by a DatetimeIndex (timezone-naive, ET).
                Expected columns: ticker, open, high, low, close, volume.
    n_minutes : Required bar count per day (default 390).

    Returns
    -------
    Filtered DataFrame preserving the original dtype and index structure.
    """
    date_labels = df_1min.index.normalize()
    counts = date_labels.value_counts()
    valid_dates = counts[counts == n_minutes].index
    return df_1min[date_labels.isin(valid_dates)]


# ---------------------------------------------------------------------------
# Return computation
# ---------------------------------------------------------------------------

def compute_intraday_returns(df_1min: pd.DataFrame) -> pd.DataFrame:
    """
    Compute intraday log returns from 1-minute close prices.

    For each day, returns are r_{i,t} = log(P_{i,t}) - log(P_{i-1,t}) for
    i = 2, …, 390 (the first bar's log-difference to the previous day's close
    is the overnight return and is **excluded**).

    Parameters
    ----------
    df_1min : DataFrame indexed by a DatetimeIndex, containing a 'close' column.
              Must already be filtered so each day has exactly 390 bars
              (see filter_complete_days).

    Returns
    -------
    DataFrame with columns ['date', 'minute_idx', 'return'] indexed by the
    original DatetimeIndex.  'date' is a date-normalised Timestamp; 'minute_idx'
    is 0-based within each day (0 = first *kept* bar, i.e., the 2nd raw bar).
    """
    df = df_1min[["close"]].copy().sort_index()

    log_ret = np.log(df["close"]).diff()

    # Null out overnight returns (first bar of each day).
    # Convert to a plain Series before .shift(1) to avoid the
    # DatetimeIndex.shift() requirement for a freq parameter.
    date_labels = df.index.normalize()
    date_series = pd.Series(date_labels, index=df.index)
    is_day_start = date_series != date_series.shift(1)
    log_ret[is_day_start] = np.nan

    result = pd.DataFrame(
        {"date": date_labels, "return": log_ret},
        index=df.index,
    )
    result = result.dropna(subset=["return"])

    # 0-based minute index within each day
    result["minute_idx"] = result.groupby("date").cumcount()

    return result[["date", "minute_idx", "return"]].astype(
        {"return": np.float64}
    )


# ---------------------------------------------------------------------------
# Rolling estimation windows
# ---------------------------------------------------------------------------

def rolling_window_dates(
    all_dates: list,
    window_size: int = 1007,
    min_oos_size: int = 3880,
    reserve_days: int = 21,
) -> list[tuple]:
    """
    Generate rolling (train_start, train_end, forecast_date) tuples.

    The first estimation window spans all_dates[0:window_size] with
    forecast_date = all_dates[window_size].  Each subsequent window shifts
    one day forward.  Exactly min_oos_size tuples are returned.  The final
    reserve_days dates of all_dates are never used as forecast_dates so that
    multi-step targets up to h=22 are always available for every forecast
    origin.

    Layout of all_dates (minimum length = window_size + min_oos_size + reserve_days):
    ┌──────────────────┬─────────────────────────────┬────────────────┐
    │  training window │  out-of-sample (OOS) block  │ reserved tail  │
    │  (window_size)   │  (min_oos_size forecast      │ (reserve_days) │
    │                  │   origins roll across here)  │                │
    └──────────────────┴─────────────────────────────┴────────────────┘

    Parameters
    ----------
    all_dates    : Sorted list of trading dates (any comparable type).
    window_size  : Number of days in each estimation window (default 1007 ≈ 4 yrs).
    min_oos_size : Number of forecast origins to generate (default 3880).
    reserve_days : Days reserved at the end for target availability (default 21).

    Returns
    -------
    List of (train_start, train_end, forecast_date) tuples, length = min_oos_size.

    Raises
    ------
    ValueError if len(all_dates) < window_size + min_oos_size + reserve_days.
    """
    dates = sorted(all_dates)
    required = window_size + min_oos_size + reserve_days
    if len(dates) < required:
        raise ValueError(
            f"rolling_window_dates: need at least {required} dates "
            f"({window_size} train + {min_oos_size} OOS + {reserve_days} reserve), "
            f"got {len(dates)}."
        )

    windows = []
    for i in range(min_oos_size):
        train_start = dates[i]
        train_end = dates[i + window_size - 1]
        forecast_date = dates[i + window_size]
        windows.append((train_start, train_end, forecast_date))

    return windows


# ---------------------------------------------------------------------------
# HAR feature construction
# ---------------------------------------------------------------------------

def make_har_features(series: pd.Series, date) -> dict[str, float]:
    """
    Compute HAR lag features from a daily time series at a given forecast date.

    Extracts the three standard Corsi (2009) lags from the history strictly
    *before* `date`:

    - lag1  : value on the most recent past date
    - lag5  : mean over the 5 most recent past dates
    - lag22 : mean over the 22 most recent past dates

    Parameters
    ----------
    series : pd.Series indexed by dates (any comparable type), e.g. daily RV.
    date   : The forecast origin; lags are computed from observations < date.

    Returns
    -------
    dict with keys 'lag1', 'lag5', 'lag22' (float64 values).

    Raises
    ------
    ValueError if fewer than 22 historical observations precede `date`.
    """
    past = series[series.index < date].sort_index()
    if len(past) < 22:
        raise ValueError(
            f"make_har_features: need at least 22 observations before {date}, "
            f"found {len(past)}."
        )
    lag1 = float(past.iloc[-1])
    lag5 = float(past.iloc[-5:].mean())
    lag22 = float(past.iloc[-22:].mean())
    return {"lag1": lag1, "lag5": lag5, "lag22": lag22}
