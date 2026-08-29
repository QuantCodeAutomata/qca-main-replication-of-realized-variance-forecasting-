"""
reconciliation.py – Forecast reconciliation engine (MinT-style).

Supports two hierarchy types:
  SV  – RV = SV_pos + SV_neg           (n_bottom=2, n_total=3)
  PV3 – RV = PV1 + PV2 + PV3           (n_bottom=3, n_total=4)

And a grouped time × decomposition hierarchy used for experimental setups.

References
----------
Wickramasuriya, Athanasopoulos & Hyndman (2019) – MinT reconciliation.
Ledoit & Wolf (2004) – Shrinkage covariance estimation.
Andrews (1991) – Automatic bandwidth selection (HAC).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from sklearn.covariance import LedoitWolf


# ---------------------------------------------------------------------------
# Hierarchy matrix builders
# ---------------------------------------------------------------------------

def build_hierarchy_matrices(n_bottom: int) -> dict:
    """Build S, A, C matrices for a one-level hierarchy with n_bottom leaves.

    Hierarchy layout:
      - 1 top node:   RV (sum of all bottom nodes)
      - n_bottom leaf nodes

    Matrices
    --------
    A : (1 x n_bottom) summation matrix  –  A = [[1, 1, ..., 1]]
    S : (n_total x n_bottom) structural matrix  –  S = [A; I_b]
    C : (1 x n_total) coherency matrix  –  C = [I_1 | -A]

    The coherency constraint C @ y = 0 encodes RV = sum(bottom).

    Parameters
    ----------
    n_bottom : Number of leaf (bottom) nodes.

    Returns
    -------
    dict with keys 'S', 'A', 'C', 'n_bottom', 'n_total'.
    """
    n_total = 1 + n_bottom

    A = np.ones((1, n_bottom), dtype=float)          # (1 x n_bottom)
    I_b = np.eye(n_bottom, dtype=float)              # (n_bottom x n_bottom)
    S = np.vstack([A, I_b])                          # (n_total x n_bottom)
    C = np.hstack([np.eye(1), -A])                   # (1 x n_total)

    return {"S": S, "A": A, "C": C, "n_bottom": n_bottom, "n_total": n_total}


def build_grouped_hierarchy_matrices(time_blocks: int, n_decomp: int) -> dict:
    """Build S, A, C matrices for a grouped time × decomposition hierarchy.

    Node ordering (top → bottom):
      1. Top node (grand total)
      2. Time-block marginals  (time_blocks nodes)
      3. Decomposition marginals (n_decomp nodes)
      4. Crossed bottom cells   (time_blocks * n_decomp nodes)

    Bottom cells are ordered (time=0, decomp=0), (time=0, decomp=1), …,
    (time=K-1, decomp=M-1) with decomposition as the inner (fast) index.

    Parameters
    ----------
    time_blocks : Number of time-block groupings (K).
    n_decomp    : Number of decomposition components (M); 2 for SV, 3 for PV3.

    Returns
    -------
    dict with keys 'S', 'A', 'C', 'n_bottom', 'n_total',
    'n_upper' (= 1 + time_blocks + n_decomp).
    """
    K = time_blocks
    M = n_decomp
    n_bottom = K * M
    n_upper = 1 + K + M           # top + time marginals + decomp marginals
    n_total = n_upper + n_bottom

    # --- Build A: (n_upper x n_bottom) aggregation from bottom to upper ---
    A = np.zeros((n_upper, n_bottom), dtype=float)

    # Row 0: top node – sum all bottom cells.
    A[0, :] = 1.0

    # Rows 1..K: time-block marginals – each sums M consecutive bottom cells.
    for k in range(K):
        A[1 + k, k * M : (k + 1) * M] = 1.0

    # Rows K+1..K+M: decomposition marginals – each picks every K-th cell.
    for m in range(M):
        A[1 + K + m, m::M] = 1.0

    I_b = np.eye(n_bottom, dtype=float)
    S = np.vstack([A, I_b])                          # (n_total x n_bottom)

    # C = [I_{n_upper} | -A]  –  encodes n_upper coherency constraints
    C = np.hstack([np.eye(n_upper), -A])             # (n_upper x n_total)

    return {
        "S": S,
        "A": A,
        "C": C,
        "n_bottom": n_bottom,
        "n_total": n_total,
        "n_upper": n_upper,
    }


# ---------------------------------------------------------------------------
# Covariance estimators
# ---------------------------------------------------------------------------

def estimate_shrinkage_covariance(residuals: np.ndarray) -> np.ndarray:
    """Estimate shrinkage covariance matrix W via Ledoit-Wolf.

    Uses sklearn's LedoitWolf analytical shrinkage estimator:
        W_shr = lambda * W_D + (1 - lambda) * W_hat
    where W_hat is the sample covariance and W_D its diagonal.

    Parameters
    ----------
    residuals : (T x n) array of forecast residuals.

    Returns
    -------
    (n x n) positive-definite covariance matrix.
    """
    if residuals.ndim == 1:
        residuals = residuals.reshape(-1, 1)

    lw = LedoitWolf()
    lw.fit(residuals)
    return lw.covariance_


def estimate_hac_covariance(residuals: np.ndarray, bandwidth: int = None) -> np.ndarray:
    """Estimate HAC covariance matrix with a Bartlett (Newey-West) kernel.

    Bandwidth is chosen automatically as int(4 * (T/100)^(2/9)) following
    the Andrews (1991) rule for the Bartlett kernel.

    W_HAC = Gamma(0) + sum_{j=1}^{B} w_j * [Gamma(j) + Gamma(j)']

    where Gamma(j) = (1/T) * E[j:T]' @ E[:T-j]  and  w_j = 1 - j/(B+1).

    Parameters
    ----------
    residuals : (T x n) array of forecast residuals.
    bandwidth : Lag truncation.  If None, uses the automatic rule above.

    Returns
    -------
    (n x n) positive-definite HAC covariance matrix.
    """
    if residuals.ndim == 1:
        residuals = residuals.reshape(-1, 1)

    T, n = residuals.shape
    e = residuals - residuals.mean(axis=0)           # demean

    if bandwidth is None:
        bandwidth = int(4 * (T / 100) ** (2 / 9))

    # Lag-0 term (sample covariance, not divided by T-1 to match HAC convention)
    W = (e.T @ e) / T

    for j in range(1, bandwidth + 1):
        weight = 1.0 - j / (bandwidth + 1)           # Bartlett weight
        gamma_j = (e[j:].T @ e[:-j]) / T
        W = W + weight * (gamma_j + gamma_j.T)

    # Symmetrise to correct floating-point drift.
    W = (W + W.T) / 2
    return W


# ---------------------------------------------------------------------------
# MinT reconciliation
# ---------------------------------------------------------------------------

def reconcile_forecasts(
    base_forecasts: np.ndarray,
    S: np.ndarray,
    W: np.ndarray,
    C: np.ndarray = None,         # noqa: ARG001 – retained for API compatibility
) -> np.ndarray:
    """MinT (minimum-trace) forecast reconciliation.

    Computes:
        y_tilde = S @ G @ y_hat
        G = (S' W^{-1} S)^{-1} S' W^{-1}

    which minimises the trace of the reconciled forecast error covariance
    (Wickramasuriya et al. 2019).

    Numerical implementation uses Cholesky factorisation for stability:
      1.  Solve  W @ V = S  →  V = W^{-1} S          (n_total x n_bottom)
      2.  M = S' @ V                                  (n_bottom x n_bottom)
      3.  Solve  M @ G = V'  →  G = M^{-1} V'        (n_bottom x n_total)
      4.  y_tilde = S @ G @ y_hat

    Parameters
    ----------
    base_forecasts : (n_total,) base forecast vector [top, bottom_1, ..., bottom_K].
    S              : (n_total x n_bottom) structural matrix from build_hierarchy_matrices.
    W              : (n_total x n_total) positive-definite covariance matrix.
    C              : Ignored; included for API symmetry.

    Returns
    -------
    (n_total,) reconciled forecast vector.
    """
    # Step 1: V = W^{-1} @ S via Cholesky of W.
    cho_W = cho_factor(W)
    V = cho_solve(cho_W, S)                          # (n_total x n_bottom)

    # Step 2: M = S' @ V  (symmetric positive-definite n_bottom x n_bottom).
    M = S.T @ V

    # Step 3: G = M^{-1} @ V'  via Cholesky of M.
    cho_M = cho_factor(M)
    G = cho_solve(cho_M, V.T)                        # (n_bottom x n_total)

    # Step 4: reconciled forecast.
    y_tilde = S @ (G @ base_forecasts)
    return y_tilde


def bottom_up_forecast(bottom_forecasts: np.ndarray, S: np.ndarray) -> float:
    """Compute the bottom-up top-level forecast.

    Sums the bottom-level forecasts using the first row of S (which encodes
    the aggregation constraint RV = sum(bottom_i)).

    Parameters
    ----------
    bottom_forecasts : (n_bottom,) array of leaf-node forecasts.
    S                : (n_total x n_bottom) structural matrix.

    Returns
    -------
    Scalar top-level aggregate forecast.
    """
    # Row 0 of S is the top-node aggregation vector (all ones for simple hierarchies).
    return float(S[0] @ bottom_forecasts)


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

def _verify_reconciliation(y_tilde: np.ndarray, S: np.ndarray, tol: float = 1e-6) -> None:
    """Assert that reconciled forecasts satisfy S @ b = y_tilde.

    The MinT output lives in the column space of S, i.e. there exists a vector
    b such that S @ b = y_tilde.  This verifies the coherency property.

    Raises AssertionError if the residual exceeds *tol*.
    """
    n_total, n_bottom = S.shape
    # Recover implied bottom-level vector via least-squares projection.
    b, _, _, _ = np.linalg.lstsq(S, y_tilde, rcond=None)
    reconstructed = S @ b
    np.testing.assert_allclose(
        y_tilde,
        reconstructed,
        atol=tol,
        err_msg="Reconciled forecast is not in the column space of S.",
    )


# ---------------------------------------------------------------------------
# Rolling MinT reconciliation
# ---------------------------------------------------------------------------

def rolling_reconciled_forecast(
    base_forecast_panel: dict,
    residuals_panel: dict,
    hierarchy: dict,
    cov_method: str,
    window_size: int = 1007,
) -> dict:
    """Run rolling MinT reconciliation across all forecast origins and horizons.

    For each horizon h and forecast origin t:
      1. Use in-window residuals to estimate W_h (fixed from initial window,
         refreshed if the residual panel has sufficient rows for a rolling
         window of size *window_size*).
      2. Apply MinT reconciliation formula.
      3. Return the top-level reconciled forecast.

    Parameters
    ----------
    base_forecast_panel : {h: pd.DataFrame} where each DataFrame has one
                          column per hierarchy node (ordered [top, bottom…])
                          and is indexed by forecast origin date.
    residuals_panel     : {h: pd.DataFrame} with columns matching hierarchy
                          nodes and rows indexed by date.  Residuals from the
                          initial training window are used to estimate W_h.
                          If the panel has ≥ window_size rows, the last
                          window_size rows before each forecast step are used
                          (rolling covariance).
    hierarchy           : dict with at minimum key 'S' (structural matrix).
    cov_method          : 'shrinkage' (Ledoit-Wolf) or 'hac' (Bartlett kernel).
    window_size         : Length of the rolling residual window.

    Returns
    -------
    {h: pd.Series} of reconciled top-level forecasts indexed by fc date.
    """
    if cov_method not in ("shrinkage", "hac"):
        raise ValueError(f"cov_method must be 'shrinkage' or 'hac', got '{cov_method}'.")

    S = hierarchy["S"]

    def _estimate_W(resid_arr: np.ndarray) -> np.ndarray:
        if cov_method == "shrinkage":
            return estimate_shrinkage_covariance(resid_arr)
        return estimate_hac_covariance(resid_arr)

    horizons = list(base_forecast_panel.keys())
    out: dict[int, pd.Series] = {}

    for h in horizons:
        fc_df = base_forecast_panel[h]      # rows = forecast dates, cols = nodes
        res_df = residuals_panel[h]         # rows = training dates, cols = nodes

        res_arr = res_df.to_numpy(dtype=float)
        rolling = len(res_arr) >= window_size

        # Pre-compute a fixed W if the residual window is smaller than window_size.
        W_fixed: np.ndarray | None = None
        if not rolling:
            W_fixed = _estimate_W(res_arr)

        reconciled: dict = {}
        for fc_date, row in fc_df.iterrows():
            y_hat = row.to_numpy(dtype=float)

            if rolling:
                # Use the window_size rows of residuals immediately preceding
                # the forecast date.
                mask = res_df.index < fc_date
                recent = res_arr[mask][-window_size:]
                W = _estimate_W(recent) if len(recent) > S.shape[0] else (
                    W_fixed if W_fixed is not None else _estimate_W(res_arr)
                )
            else:
                W = W_fixed

            y_tilde = reconcile_forecasts(y_hat, S, W)
            reconciled[fc_date] = float(y_tilde[0])   # top-level forecast

        out[h] = pd.Series(reconciled)

    return out
