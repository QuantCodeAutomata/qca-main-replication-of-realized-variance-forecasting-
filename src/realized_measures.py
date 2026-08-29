"""
realized_measures.py – Realized variance and its intraday decompositions.

All public functions accept a *returns_df* DataFrame produced by
``src.utils.compute_intraday_returns``.  The DataFrame must have columns
['date', 'minute_idx', 'return'] (overnight returns already excluded, sorted
within each day by minute_idx).

Design notes
------------
- All computations use float64 throughout.
- Empirical within-day quantiles use ``numpy.quantile(..., method='midpoint')``.
  This gives symmetric, continuous-interpolation-free quantile estimates and is
  consistent across all functions.  The choice follows Kirilenko et al. (2017)
  and avoids the step-function artefacts of the 'lower'/'higher' methods.
- Additive identities (SV⁺ + SV⁻ = RV, PV1+PV2+PV3 = RV) are validated to
  machine precision (abs error < 1e-10) after every computation.
- Edge case: when RV_t = 0 for a day (zero-variance day), partial variances
  are set to zero (standardisation is undefined).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

_TOL = 1e-10  # tolerance for additive-identity validation


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _validate_additivity(
    total: pd.Series,
    parts: pd.DataFrame,
    label: str,
) -> None:
    """Raise AssertionError if parts do not sum to total within _TOL."""
    residual = (parts.sum(axis=1) - total).abs()
    bad = residual[residual >= _TOL]
    if len(bad):
        raise AssertionError(
            f"{label} additivity violated on {len(bad)} date(s); "
            f"max abs error = {residual.max():.3e}.\n{bad}"
        )


def _daily_quantile_thresholds(
    r: np.ndarray,
    rv: float,
    alpha1: float,
    alpha2: float,
) -> tuple[float, float]:
    """
    Compute return-space quantile thresholds for a single day.

    Parameters
    ----------
    r      : 1-D array of intraday returns for one day.
    rv     : Pre-computed RV for that day (sum of squared returns).
    alpha1 : Lower quantile level (e.g. 0.10).
    alpha2 : Upper quantile level (e.g. 0.75).

    Returns
    -------
    (q_r1, q_r2) threshold pair in return space.
    Returns (-inf, +inf) when rv == 0 (degenerate day).
    """
    if rv == 0.0:
        return -np.inf, np.inf

    N = len(r)
    sigma = np.sqrt(rv / N)
    z = r / sigma  # standardised intraday returns

    # method='midpoint' gives the average of the two surrounding order statistics
    # when the desired quantile falls between observations; consistent & symmetric.
    q_z1 = np.quantile(z, alpha1, method="midpoint")
    q_z2 = np.quantile(z, alpha2, method="midpoint")

    q_r1 = sigma * q_z1
    q_r2 = sigma * q_z2
    return float(q_r1), float(q_r2)


# ---------------------------------------------------------------------------
# Public functions
# ---------------------------------------------------------------------------

def compute_rv(returns_df: pd.DataFrame) -> pd.Series:
    """
    Compute daily realised variance RV_t = Σ r_{i,t}².

    Parameters
    ----------
    returns_df : DataFrame with columns ['date', 'return'].

    Returns
    -------
    pd.Series indexed by date, named 'RV'.
    """
    r2 = returns_df["return"].values.astype(np.float64) ** 2
    rv = (
        pd.Series(r2, index=returns_df["date"])
        .groupby(level=0)
        .sum()
        .rename("RV")
    )
    return rv


def compute_semi_variances(returns_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute daily signed semi-variances.

    SV⁺_t = Σ r_{i,t}² · 𝟙(r_{i,t} ≥ 0)
    SV⁻_t = Σ r_{i,t}² · 𝟙(r_{i,t} < 0)

    Validates SV⁺ + SV⁻ = RV_t to within 1e-10.

    Parameters
    ----------
    returns_df : DataFrame with columns ['date', 'return'].

    Returns
    -------
    pd.DataFrame with columns ['SV_pos', 'SV_neg'] indexed by date.
    """
    r = returns_df["return"].values.astype(np.float64)
    r2 = r ** 2
    date = returns_df["date"].values

    sv_pos_vals = np.where(r >= 0.0, r2, 0.0)
    sv_neg_vals = np.where(r < 0.0, r2, 0.0)

    sv = pd.DataFrame(
        {"SV_pos": sv_pos_vals, "SV_neg": sv_neg_vals},
        index=date,
    ).groupby(level=0).sum()
    sv.index.name = "date"

    rv = compute_rv(returns_df)
    _validate_additivity(rv, sv, "Semi-variance")
    return sv


def compute_partial_variances(
    returns_df: pd.DataFrame,
    alpha1: float = 0.10,
    alpha2: float = 0.75,
) -> pd.DataFrame:
    """
    Compute daily partial variances by within-day quantile binning.

    For each day t:
    1. Compute RV_t = Σ r_i².
    2. Standardise: z_{i,t} = r_{i,t} / sqrt(RV_t / N)  (N = bars that day).
    3. Compute within-day empirical quantiles Q_z(α₁), Q_z(α₂) of z_{i,t}
       using ``numpy.quantile(..., method='midpoint')``.
    4. Map back: Q_r(α) = sqrt(RV_t / N) · Q_z(α).
    5. Assign returns to three bins:
         bin 1: r ≤ Q_r(α₁)
         bin 2: Q_r(α₁) < r ≤ Q_r(α₂)
         bin 3: r > Q_r(α₂)
    6. PV_t^{(l)} = Σ r_{i,t}² · 𝟙(r in bin l).

    Edge case: if RV_t = 0, all partial variances are set to 0.
    Validates PV1 + PV2 + PV3 = RV_t to within 1e-10.

    Parameters
    ----------
    returns_df : DataFrame with columns ['date', 'return'].
    alpha1     : Lower quantile level (default 0.10).
    alpha2     : Upper quantile level (default 0.75).

    Returns
    -------
    pd.DataFrame with columns ['PV1', 'PV2', 'PV3'] indexed by date.
    """
    records: dict = {}
    for date, group in returns_df.groupby("date"):
        r_arr = group["return"].values.astype(np.float64)
        rv = np.dot(r_arr, r_arr)

        if rv == 0.0:
            records[date] = {"PV1": 0.0, "PV2": 0.0, "PV3": 0.0}
            continue

        q_r1, q_r2 = _daily_quantile_thresholds(r_arr, rv, alpha1, alpha2)
        r2 = r_arr ** 2
        records[date] = {
            "PV1": float(np.sum(r2[r_arr <= q_r1])),
            "PV2": float(np.sum(r2[(r_arr > q_r1) & (r_arr <= q_r2)])),
            "PV3": float(np.sum(r2[r_arr > q_r2])),
        }

    pv = pd.DataFrame.from_dict(records, orient="index").astype(np.float64)
    pv.index.name = "date"

    rv = compute_rv(returns_df)
    _validate_additivity(rv, pv, "Partial variance")
    return pv


def build_daily_measures(
    returns_df: pd.DataFrame,
    alpha1: float = 0.10,
    alpha2: float = 0.75,
) -> pd.DataFrame:
    """
    Compute the full set of daily realised measures in one call.

    Columns: ['RV', 'SV_pos', 'SV_neg', 'PV1', 'PV2', 'PV3']
    All additive identities are validated before returning.

    Parameters
    ----------
    returns_df : DataFrame with columns ['date', 'return'].
    alpha1     : Lower quantile level for partial variances (default 0.10).
    alpha2     : Upper quantile level for partial variances (default 0.75).

    Returns
    -------
    pd.DataFrame indexed by date.
    """
    rv = compute_rv(returns_df)
    sv = compute_semi_variances(returns_df)       # validates SV+ + SV- == RV
    pv = compute_partial_variances(returns_df, alpha1=alpha1, alpha2=alpha2)  # validates PV1+PV2+PV3 == RV

    measures = pd.concat([rv, sv, pv], axis=1)
    return measures.astype(np.float64)


def compute_time_block_measures(
    returns_df: pd.DataFrame,
    n_blocks: int = 5,
    alpha1: float = 0.10,
    alpha2: float = 0.75,
) -> pd.DataFrame:
    """
    Compute block-level realised measures for the intraday time-block decomposition.

    The 390-minute NYSE session is divided into *n_blocks* equal segments
    (default 5 × 78 min).  For each block k and each day t, the function
    computes:

    - ``w``      : block realised variance   Σ_{i ∈ block_k} r_i²
    - ``SV_pos`` : block positive semi-variance
    - ``SV_neg`` : block negative semi-variance
    - ``PV1/2/3``: block partial variances, using the **same** return-space
                   quantile thresholds (q_r1, q_r2) as the full-day decomposition
                   (i.e., thresholds derived from all returns for that day).

    Block assignment uses ``minute_idx`` (0-based within-day index from
    ``compute_intraday_returns``):
        block_k  =  returns where  k·block_size ≤ minute_idx < (k+1)·block_size
    with ``block_size = 390 // n_blocks``.  The last block absorbs any
    remainder (≤ 77 returns when n_blocks=5 from 389 intraday returns).

    Validates: Σ_k w_k = RV_t for every day.

    Parameters
    ----------
    returns_df : DataFrame with columns ['date', 'minute_idx', 'return'].
    n_blocks   : Number of time blocks (default 5).
    alpha1     : Lower quantile level (default 0.10).
    alpha2     : Upper quantile level (default 0.75).

    Returns
    -------
    pd.DataFrame with a 2-level MultiIndex on columns:
        level 0 : block label  ('T1', 'T2', …, 'T5')
        level 1 : measure name ('w', 'SV_pos', 'SV_neg', 'PV1', 'PV2', 'PV3')
    Indexed by date.
    """
    N_MINUTES = 390
    block_size = N_MINUTES // n_blocks  # 78 when n_blocks=5

    block_labels = [f"T{k + 1}" for k in range(n_blocks)]
    measure_names = ["w", "SV_pos", "SV_neg", "PV1", "PV2", "PV3"]
    col_index = pd.MultiIndex.from_product([block_labels, measure_names])

    records: dict = {}  # date → flat dict of column values

    for date, day_df in returns_df.groupby("date"):
        r_all = day_df["return"].values.astype(np.float64)
        idx_all = day_df["minute_idx"].values

        rv = np.dot(r_all, r_all)
        q_r1, q_r2 = _daily_quantile_thresholds(r_all, rv, alpha1, alpha2)

        row: dict[tuple[str, str], float] = {}
        for k in range(n_blocks):
            lo = k * block_size
            hi = (k + 1) * block_size  # exclusive; last block absorbs remainder
            label = block_labels[k]

            # Select returns belonging to this block
            if k < n_blocks - 1:
                mask = (idx_all >= lo) & (idx_all < hi)
            else:
                mask = idx_all >= lo  # last block: absorb any remainder

            r_k = r_all[mask]
            r2_k = r_k ** 2

            w_k = float(np.sum(r2_k))
            sv_pos_k = float(np.sum(r2_k[r_k >= 0.0]))
            sv_neg_k = float(np.sum(r2_k[r_k < 0.0]))

            # Apply daily quantile thresholds to block returns
            pv1_k = float(np.sum(r2_k[r_k <= q_r1]))
            pv2_k = float(np.sum(r2_k[(r_k > q_r1) & (r_k <= q_r2)]))
            pv3_k = float(np.sum(r2_k[r_k > q_r2]))

            row[(label, "w")] = w_k
            row[(label, "SV_pos")] = sv_pos_k
            row[(label, "SV_neg")] = sv_neg_k
            row[(label, "PV1")] = pv1_k
            row[(label, "PV2")] = pv2_k
            row[(label, "PV3")] = pv3_k

        records[date] = row

    block_df = pd.DataFrame.from_dict(records, orient="index").astype(np.float64)
    block_df.columns = pd.MultiIndex.from_tuples(block_df.columns)
    block_df = block_df.reindex(columns=col_index)
    block_df.index.name = "date"

    # Validate: sum of block totals == RV_t
    w_total = block_df.loc[:, (slice(None), "w")].sum(axis=1)
    rv_total = compute_rv(returns_df)
    residual = (w_total - rv_total).abs()
    bad = residual[residual >= _TOL]
    if len(bad):
        raise AssertionError(
            f"Time-block RV additivity violated on {len(bad)} date(s); "
            f"max abs error = {residual.max():.3e}."
        )

    return block_df
