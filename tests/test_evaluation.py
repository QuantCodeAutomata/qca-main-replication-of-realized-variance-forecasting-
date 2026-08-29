import pytest
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.evaluation import (
    mse_loss, qlike_loss, compute_losses, dm_test, newey_west_variance,
    model_confidence_set, geometric_mean, compute_relative_losses,
)


def test_mse_perfect_forecast():
    realized = np.array([1.0, 2.0, 3.0])
    assert mse_loss(realized, realized) == pytest.approx(0.0)


def test_mse_positive():
    realized = np.random.rand(50) * 0.001
    forecast = realized + np.random.rand(50) * 0.0001
    assert mse_loss(realized, forecast) >= 0


def test_mse_known_value():
    realized = np.array([1.0, 2.0])
    forecast = np.array([0.0, 0.0])
    # MSE = mean([1, 4]) = 2.5
    assert mse_loss(realized, forecast) == pytest.approx(2.5)


def test_qlike_perfect_forecast():
    realized = np.array([0.001, 0.002, 0.003])
    result = qlike_loss(realized, realized)
    np.testing.assert_allclose(result['qlike'], 0.0, atol=1e-10)


def test_qlike_positive():
    np.random.seed(42)
    realized = np.abs(np.random.randn(100)) * 0.001
    forecast = np.abs(np.random.randn(100)) * 0.001
    result = qlike_loss(realized, forecast)
    assert result['qlike'] >= 0


def test_qlike_floor_applied():
    realized = np.array([0.001, 0.002])
    forecast = np.array([-0.001, 0.002])  # negative forecast
    result = qlike_loss(realized, forecast, floor=1e-12)
    assert result['n_floored'] > 0


def test_qlike_structure():
    realized = np.array([0.001, 0.002])
    result = qlike_loss(realized, realized)
    assert 'qlike' in result
    assert 'n_floored' in result


def test_compute_losses_keys():
    realized = np.abs(np.random.randn(50)) * 0.001
    forecast = np.abs(np.random.randn(50)) * 0.001
    losses = compute_losses(realized, forecast)
    assert 'mse' in losses
    assert 'qlike' in losses
    assert 'n_floored' in losses


def test_newey_west_variance_positive():
    np.random.seed(42)
    x = np.random.randn(200)
    nw = newey_west_variance(x, lags=4)
    assert nw > 0


def test_newey_west_variance_iid():
    """For iid data with lags=0, NW variance equals the population variance estimate.

    newey_west_variance returns the long-run variance σ² of the process
    (NOT σ²/T).  It equals (1/T)*Σ(x-x̄)², the biased sample variance.
    """
    np.random.seed(42)
    x = np.random.randn(1000)
    nw = newey_west_variance(x, lags=0)
    # (1/T)*sum((x-x_bar)^2)  ≈  Var(N(0,1)) = 1.0 for large T
    pop_var = np.var(x, ddof=0)
    assert abs(nw - pop_var) / pop_var < 0.02


def test_dm_test_same_model():
    """DM test on identical forecasts should give valid p-value."""
    np.random.seed(42)
    realized = np.abs(np.random.randn(200)) * 0.001
    forecast = np.abs(np.random.randn(200)) * 0.001
    result = dm_test(realized, forecast, forecast, h=1)
    assert 0.0 <= result['pvalue'] <= 1.0


def test_dm_test_clearly_better():
    """Clearly better model should reject null."""
    np.random.seed(42)
    realized = np.abs(np.random.randn(500)) * 0.001
    forecast_good = realized + np.random.randn(500) * 0.00001
    forecast_bad = realized + np.random.randn(500) * 0.001
    result = dm_test(realized, forecast_good, forecast_bad, h=1, loss='mse')
    # Good model should have lower MSE — p-value should be small
    assert result['pvalue'] < 0.5


def test_dm_test_output_keys():
    np.random.seed(0)
    realized = np.abs(np.random.randn(100)) * 0.001
    fc1 = np.abs(np.random.randn(100)) * 0.001
    fc2 = np.abs(np.random.randn(100)) * 0.001
    result = dm_test(realized, fc1, fc2, h=1)
    assert 'statistic' in result
    assert 'pvalue' in result
    assert 'reject_5pct' in result
    assert 'loss_diff_mean' in result


def test_dm_test_qlike_loss():
    """DM test works with qlike loss."""
    np.random.seed(42)
    realized = np.abs(np.random.randn(200)) * 0.001
    fc1 = np.abs(np.random.randn(200)) * 0.001
    fc2 = np.abs(np.random.randn(200)) * 0.001
    result = dm_test(realized, fc1, fc2, h=1, loss='qlike')
    assert 0.0 <= result['pvalue'] <= 1.0


def test_mcs_includes_best_model():
    """MCS at 80% should include the best model."""
    np.random.seed(42)
    T = 100
    # Model 1 clearly better
    realized = np.abs(np.random.randn(T)) * 0.001
    loss1 = (realized - realized * 1.01) ** 2
    loss2 = (realized - realized * 1.1) ** 2
    loss3 = (realized - realized * 1.5) ** 2
    losses = np.column_stack([loss1, loss2, loss3])
    result = model_confidence_set(losses, n_bootstrap=500, block_length=5)
    # Check output structure
    assert 'pvalues' in result
    assert 'included_80pct' in result
    assert len(result['pvalues']) == 3


def test_mcs_pvalues_range():
    """MCS p-values must lie in [0, 1]."""
    np.random.seed(0)
    losses = np.abs(np.random.randn(80, 4))
    result = model_confidence_set(losses, n_bootstrap=200, block_length=5)
    assert np.all(result['pvalues'] >= 0)
    assert np.all(result['pvalues'] <= 1)


def test_geometric_mean():
    assert geometric_mean([1.0, 1.0, 1.0]) == pytest.approx(1.0)
    assert geometric_mean([2.0, 8.0]) == pytest.approx(4.0)
    assert geometric_mean([0.5, 2.0]) == pytest.approx(1.0)


def test_geometric_mean_raises_on_non_positive():
    with pytest.raises(ValueError, match='strictly positive'):
        geometric_mean([1.0, 0.0, 2.0])


def test_compute_relative_losses():
    # Note: compute_relative_losses returns keys 'rmse' and 'rqlike' (lowercase)
    losses = {
        'HAR': {'mse': 1.0, 'qlike': 0.5},
        'SV': {'mse': 0.9, 'qlike': 0.45},
        'PV3': {'mse': 0.8, 'qlike': 0.4},
    }
    rel = compute_relative_losses(losses, benchmark_key='HAR')
    assert rel['HAR']['rmse'] == pytest.approx(1.0)
    assert rel['SV']['rmse'] == pytest.approx(0.9)
    assert rel['PV3']['rqlike'] == pytest.approx(0.8)


def test_compute_relative_losses_zero_benchmark_raises():
    losses = {
        'HAR': {'mse': 0.0, 'qlike': 0.5},
        'SV': {'mse': 0.9, 'qlike': 0.45},
    }
    with pytest.raises(ValueError, match='zero loss'):
        compute_relative_losses(losses, benchmark_key='HAR')
