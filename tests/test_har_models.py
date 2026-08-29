import pytest
import numpy as np
import pandas as pd
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.har_models import make_har_target, make_har_regressors, fit_har_ols, forecast_har


def make_rv_series(n=200, seed=42):
    np.random.seed(seed)
    dates = pd.bdate_range('2015-01-01', periods=n)
    return pd.Series(np.abs(np.random.normal(0.001, 0.0005, n)), index=dates, name='RV')


def test_har_target_h1():
    s = make_rv_series(100)
    target = make_har_target(s, h=1)
    # h=1: rolling(1).mean().shift(0) = series itself — all 100 non-NaN
    assert len(target.dropna()) == 100


def test_har_target_h5():
    s = make_rv_series(100)
    target = make_har_target(s, h=5)
    # rolling(5) requires 5 obs → first 4 NaN; shift(-4) drops last 4 → 92 valid
    assert len(target.dropna()) <= 96  # last 4 shifted out become NaN


def test_har_target_values():
    s = make_rv_series(30)
    target = make_har_target(s, h=5)
    # First non-NaN target at t=0 should be mean of s[0:5]
    t0 = target.dropna().index[0]
    t0_loc = s.index.get_loc(t0)
    expected = s.iloc[t0_loc:t0_loc + 5].mean()
    np.testing.assert_allclose(target[t0], expected, rtol=1e-10)


def test_har_regressors_shape():
    s = make_rv_series(100)
    dates = s.index[25:30]
    X = make_har_regressors(s, dates)
    assert X.shape == (5, 4)  # const, lag1, lag5, lag22
    assert 'const' in X.columns
    assert 'lag1' in X.columns


def test_har_regressors_no_lookahead():
    """Regressors at date t use only observations before t."""
    s = make_rv_series(50)
    date_t = s.index[25]
    X = make_har_regressors(s, [date_t])
    # lag1 at t should equal s[t-1]
    expected_lag1 = s.iloc[24]
    np.testing.assert_allclose(X.loc[date_t, 'lag1'], expected_lag1, rtol=1e-12)


def test_fit_har_ols_coefficients():
    s = make_rv_series(200)
    target = make_har_target(s, h=1)
    X = make_har_regressors(s, s.index)
    # Align
    valid = X.index.intersection(target.dropna().index)
    result = fit_har_ols(X.loc[valid], target.loc[valid])
    assert 'coef' in result
    assert len(result['coef']) == 4  # const + 3 lags


def test_fit_har_ols_residuals_structure():
    s = make_rv_series(200)
    target = make_har_target(s, h=1)
    X = make_har_regressors(s, s.index)
    valid = X.index.intersection(target.dropna().index)
    result = fit_har_ols(X.loc[valid], target.loc[valid])
    assert 'residuals' in result
    assert 'fitted' in result
    # Residuals + fitted == actual target
    np.testing.assert_allclose(
        result['residuals'] + result['fitted'],
        target.loc[result['residuals'].index],
        rtol=1e-10,
    )


def test_forecast_har_output():
    s = make_rv_series(200)
    target = make_har_target(s, h=1)
    X = make_har_regressors(s, s.index)
    valid = X.index.intersection(target.dropna().index)
    model = fit_har_ols(X.loc[valid], target.loc[valid])
    X_last = X.iloc[[-1]]
    fc = forecast_har(model, X_last)
    assert np.isfinite(fc)


def test_har_no_negative_issue():
    """Forecasts can be negative for unconstrained OLS — just check they're finite."""
    s = make_rv_series(200)
    target = make_har_target(s, h=1)
    X = make_har_regressors(s, s.index)
    valid = X.index.intersection(target.dropna().index)
    model = fit_har_ols(X.loc[valid], target.loc[valid])
    X_fc = X.iloc[[-1]]
    fc = forecast_har(model, X_fc)
    assert np.isfinite(fc)


def test_fit_har_ols_raises_on_empty():
    """fit_har_ols must raise when there are no valid observations."""
    s = make_rv_series(5)
    X = pd.DataFrame({'const': [np.nan] * 5, 'lag1': [np.nan] * 5}, index=s.index)
    y = pd.Series([np.nan] * 5, index=s.index)
    with pytest.raises(ValueError, match='no valid observations'):
        fit_har_ols(X, y)
