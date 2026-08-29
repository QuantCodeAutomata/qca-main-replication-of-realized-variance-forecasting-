import pytest
import numpy as np
import pandas as pd
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.realized_measures import (
    compute_rv, compute_semi_variances, compute_partial_variances, build_daily_measures,
    compute_time_block_measures,
)


def make_returns_df(n_days=10, n_minutes=390, seed=42):
    """Create synthetic returns DataFrame for testing."""
    np.random.seed(seed)
    records = []
    dates = pd.date_range('2020-01-02', periods=n_days, freq='B').date
    for d in dates:
        returns = np.random.normal(0, 0.001, n_minutes)
        for i, r in enumerate(returns):
            records.append({'date': d, 'minute_idx': i, 'return': r})
    return pd.DataFrame(records)


def test_rv_positive():
    df = make_returns_df()
    rv = compute_rv(df)
    assert (rv >= 0).all(), 'RV must be non-negative'


def test_rv_zero_returns():
    df = make_returns_df()
    df['return'] = 0.0
    rv = compute_rv(df)
    assert (rv == 0).all(), 'Zero returns must give zero RV'


def test_semi_variance_additivity():
    df = make_returns_df()
    rv = compute_rv(df)
    sv = compute_semi_variances(df)
    np.testing.assert_allclose(
        sv['SV_pos'] + sv['SV_neg'], rv,
        rtol=1e-10, err_msg='SV+ + SV- must equal RV'
    )


def test_semi_variance_non_negative():
    df = make_returns_df()
    sv = compute_semi_variances(df)
    assert (sv['SV_pos'] >= 0).all()
    assert (sv['SV_neg'] >= 0).all()


def test_partial_variance_additivity():
    df = make_returns_df()
    rv = compute_rv(df)
    pv = compute_partial_variances(df)
    np.testing.assert_allclose(
        pv['PV1'] + pv['PV2'] + pv['PV3'], rv,
        rtol=1e-10, err_msg='PV1+PV2+PV3 must equal RV'
    )


def test_partial_variance_non_negative():
    df = make_returns_df()
    pv = compute_partial_variances(df)
    assert (pv['PV1'] >= 0).all()
    assert (pv['PV2'] >= 0).all()
    assert (pv['PV3'] >= 0).all()


def test_partial_variance_zero_rv():
    """When all returns are zero, all PV should be zero."""
    df = make_returns_df(n_days=3)
    df['return'] = 0.0
    pv = compute_partial_variances(df)
    np.testing.assert_allclose(pv.values, 0.0, atol=1e-15)


def test_partial_variance_different_thresholds():
    df = make_returns_df()
    pv1 = compute_partial_variances(df, alpha1=0.10, alpha2=0.75)
    pv2 = compute_partial_variances(df, alpha1=0.20, alpha2=0.80)
    rv = compute_rv(df)
    # Both must still sum to RV
    np.testing.assert_allclose(pv1['PV1'] + pv1['PV2'] + pv1['PV3'], rv, rtol=1e-10)
    np.testing.assert_allclose(pv2['PV1'] + pv2['PV2'] + pv2['PV3'], rv, rtol=1e-10)


def test_build_daily_measures_columns():
    df = make_returns_df()
    dm = build_daily_measures(df)
    expected_cols = {'RV', 'SV_pos', 'SV_neg', 'PV1', 'PV2', 'PV3'}
    assert set(dm.columns) == expected_cols


def test_build_daily_measures_additivity():
    df = make_returns_df()
    dm = build_daily_measures(df)
    np.testing.assert_allclose(dm['SV_pos'] + dm['SV_neg'], dm['RV'], rtol=1e-10)
    np.testing.assert_allclose(dm['PV1'] + dm['PV2'] + dm['PV3'], dm['RV'], rtol=1e-10)


def test_single_day():
    """Test with exactly one day of data."""
    df = make_returns_df(n_days=1)
    dm = build_daily_measures(df)
    assert len(dm) == 1


def test_extreme_returns():
    """Test with very large returns (crash scenario)."""
    df = make_returns_df(n_days=5)
    df.loc[df['minute_idx'] == 195, 'return'] = -0.10  # large negative return
    dm = build_daily_measures(df)
    assert (dm['RV'] >= 0).all()
    np.testing.assert_allclose(dm['PV1'] + dm['PV2'] + dm['PV3'], dm['RV'], rtol=1e-10)


def test_time_block_measures_shape():
    """compute_time_block_measures returns correct MultiIndex column shape."""
    df = make_returns_df(n_days=5, n_minutes=390)
    block_df = compute_time_block_measures(df, n_blocks=5)
    assert isinstance(block_df.columns, pd.MultiIndex)
    assert set(block_df.columns.get_level_values(0)) == {'T1', 'T2', 'T3', 'T4', 'T5'}
    assert set(block_df.columns.get_level_values(1)) == {'w', 'SV_pos', 'SV_neg', 'PV1', 'PV2', 'PV3'}


def test_time_block_rv_additivity():
    """Sum of block w columns must equal daily RV."""
    df = make_returns_df(n_days=5, n_minutes=390)
    block_df = compute_time_block_measures(df, n_blocks=5)
    rv = compute_rv(df)
    w_total = block_df.loc[:, (slice(None), 'w')].sum(axis=1)
    np.testing.assert_allclose(w_total.values, rv.values, rtol=1e-10)


def test_time_block_sv_additivity_within_block():
    """Within each block: w = SV_pos + SV_neg."""
    df = make_returns_df(n_days=5, n_minutes=390)
    block_df = compute_time_block_measures(df, n_blocks=5)
    for blk in ['T1', 'T2', 'T3', 'T4', 'T5']:
        np.testing.assert_allclose(
            block_df[(blk, 'SV_pos')] + block_df[(blk, 'SV_neg')],
            block_df[(blk, 'w')],
            rtol=1e-10,
        )
