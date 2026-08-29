import pytest
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.reconciliation import (
    build_hierarchy_matrices, build_grouped_hierarchy_matrices,
    estimate_shrinkage_covariance, estimate_hac_covariance,
    reconcile_forecasts, bottom_up_forecast,
)


def test_sv_hierarchy_matrices():
    h = build_hierarchy_matrices(n_bottom=2)
    assert h['S'].shape == (3, 2)  # n_total=3, n_bottom=2
    assert h['A'].shape == (1, 2)
    assert h['C'].shape == (1, 3)
    # S[0] = [1,1] (top row sums to bottom)
    np.testing.assert_array_equal(h['S'][0], [1, 1])
    # Bottom rows = identity
    np.testing.assert_array_equal(h['S'][1:], np.eye(2))


def test_pv3_hierarchy_matrices():
    h = build_hierarchy_matrices(n_bottom=3)
    assert h['S'].shape == (4, 3)
    np.testing.assert_array_equal(h['S'][0], [1, 1, 1])


def test_grouped_hierarchy_matrices():
    # 5 time blocks x 2 SV components = 10 bottom
    # n_upper = 1 (top) + 5 (time) + 2 (decomp) = 8
    # n_total = 8 + 10 = 18
    h = build_grouped_hierarchy_matrices(time_blocks=5, n_decomp=2)
    n_bottom = 5 * 2   # 10
    n_upper = 1 + 5 + 2  # 8 (top + time marginals + decomp marginals)
    n_total = n_upper + n_bottom  # 18
    assert h['S'].shape == (n_total, n_bottom)


def test_grouped_hierarchy_pv3():
    # 5 time blocks x 3 PV components = 15 bottom; n_upper=9; n_total=24
    h = build_grouped_hierarchy_matrices(time_blocks=5, n_decomp=3)
    n_bottom = 5 * 3  # 15
    n_upper = 1 + 5 + 3  # 9
    n_total = n_upper + n_bottom  # 24
    assert h['S'].shape == (n_total, n_bottom)
    assert h['n_bottom'] == n_bottom
    assert h['n_total'] == n_total


def test_grouped_hierarchy_aggregation_rows():
    """Row 0 of A sums all bottom cells; row 1 sums first M cells."""
    h = build_grouped_hierarchy_matrices(time_blocks=3, n_decomp=2)
    A = h['A']
    # Top row: all ones
    np.testing.assert_array_equal(A[0], np.ones(6))
    # First time-block marginal sums cells 0 and 1
    np.testing.assert_array_equal(A[1], [1, 1, 0, 0, 0, 0])


def test_reconcile_coherence_sv():
    """Reconciled forecasts must satisfy the aggregation constraint."""
    h = build_hierarchy_matrices(n_bottom=2)
    # Base: top=3, bottom=[1.5, 1.8] (incoherent: 3 != 1.5+1.8=3.3)
    base = np.array([3.0, 1.5, 1.8])
    W = np.eye(3) * 0.01
    reconciled = reconcile_forecasts(base, h['S'], W, h['C'])
    # Top should equal sum of bottoms
    np.testing.assert_allclose(reconciled[0], reconciled[1] + reconciled[2], rtol=1e-8)


def test_reconcile_coherence_pv3():
    """MinT-reconciled PV3 hierarchy satisfies RV = PV1 + PV2 + PV3."""
    h = build_hierarchy_matrices(n_bottom=3)
    base = np.array([4.0, 1.0, 1.5, 2.0])   # incoherent: 4 != 4.5
    W = np.eye(4)
    reconciled = reconcile_forecasts(base, h['S'], W)
    np.testing.assert_allclose(
        reconciled[0], reconciled[1] + reconciled[2] + reconciled[3], rtol=1e-8
    )


def test_bottom_up_sv():
    h = build_hierarchy_matrices(n_bottom=2)
    bottom = np.array([1.5, 1.8])
    bu_top = bottom_up_forecast(bottom, h['S'])
    np.testing.assert_allclose(bu_top, 3.3, rtol=1e-10)


def test_bottom_up_pv3():
    h = build_hierarchy_matrices(n_bottom=3)
    bottom = np.array([1.0, 2.0, 1.5])
    bu_top = bottom_up_forecast(bottom, h['S'])
    np.testing.assert_allclose(bu_top, 4.5, rtol=1e-10)


def test_shrinkage_covariance_positive_definite():
    np.random.seed(42)
    residuals = np.random.randn(100, 4)
    W = estimate_shrinkage_covariance(residuals)
    # Must be positive definite
    eigenvalues = np.linalg.eigvalsh(W)
    assert (eigenvalues > 0).all(), 'Shrinkage covariance must be PD'


def test_shrinkage_covariance_shape():
    np.random.seed(42)
    residuals = np.random.randn(100, 3)
    W = estimate_shrinkage_covariance(residuals)
    assert W.shape == (3, 3)


def test_hac_covariance_symmetric():
    np.random.seed(42)
    residuals = np.random.randn(100, 3)
    W = estimate_hac_covariance(residuals)
    np.testing.assert_allclose(W, W.T, atol=1e-10)


def test_hac_covariance_shape():
    np.random.seed(42)
    residuals = np.random.randn(80, 4)
    W = estimate_hac_covariance(residuals)
    assert W.shape == (4, 4)


def test_reconcile_already_coherent():
    """If base is already coherent, reconciled should be very close to base."""
    h = build_hierarchy_matrices(n_bottom=2)
    base = np.array([3.3, 1.5, 1.8])  # coherent: 3.3 = 1.5+1.8
    W = np.eye(3)
    reconciled = reconcile_forecasts(base, h['S'], W)
    np.testing.assert_allclose(reconciled, base, rtol=1e-6)


def test_reconcile_output_length():
    """Reconciled vector length equals n_total."""
    h = build_hierarchy_matrices(n_bottom=3)
    base = np.array([4.0, 1.0, 2.0, 0.5])
    W = np.eye(4)
    reconciled = reconcile_forecasts(base, h['S'], W)
    assert len(reconciled) == h['n_total']
