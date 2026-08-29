"""
fetch_data.py – Download 1-minute OHLCV bars from the Massive Financial Data API.

Usage (smoke test):
    python data/fetch_data.py

Environment variable:
    MASSIVE_TOKEN  – API key for the Massive REST client
"""

import logging
import os
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Universe definition
# ---------------------------------------------------------------------------
# DJIA index itself is not directly tradeable; we use the DIA ETF as a proxy.
UNIVERSE: list[str] = [
    "DIA",   # DJIA proxy (DIA ETF)
    "AAPL", "AMGN", "AXP", "BA", "CAT", "CSCO", "CVX", "DIS",
    "GS", "HD", "HON", "IBM", "INTC", "JNJ", "JPM", "KO",
    "MCD", "MMM", "MRK", "MSFT", "NKE", "PG", "UNH", "VZ",
    "WBA", "WMT",
]

# Conceptual ticker → actual download ticker mapping.
# The key 'DJIA' is the logical name used in the research; 'DIA' is fetched.
TICKER_MAP: dict[str, str] = {"DJIA": "DIA"}

_CHUNK_DAYS = 30          # paginate the date range in 30-day windows
_MAX_RETRIES = 5          # maximum retry attempts per chunk
_BACKOFF_BASE = 2.0       # exponential back-off base (seconds)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _date_chunks(
    from_date: str,
    to_date: str,
    chunk_days: int = _CHUNK_DAYS,
) -> list[tuple[date, date]]:
    """Split [from_date, to_date] into chunks of at most chunk_days calendar days."""
    start = date.fromisoformat(from_date)
    end = date.fromisoformat(to_date)
    chunks: list[tuple[date, date]] = []
    cursor = start
    while cursor <= end:
        chunk_end = min(cursor + timedelta(days=chunk_days - 1), end)
        chunks.append((cursor, chunk_end))
        cursor = chunk_end + timedelta(days=1)
    return chunks


def _fetch_chunk_with_retry(
    client,
    ticker: str,
    chunk_start: date,
    chunk_end: date,
) -> list[dict]:
    """
    Fetch one 30-day chunk of 1-minute bars with exponential back-off retry.

    Returns a list of row dicts with keys:
        timestamp, open, high, low, close, volume
    """
    for attempt in range(1, _MAX_RETRIES + 1):
        try:
            aggs = client.list_aggs(
                ticker=ticker,
                multiplier=1,
                timespan="minute",
                from_=chunk_start.isoformat(),
                to=chunk_end.isoformat(),
                adjusted=True,
                sort="asc",
                limit=50_000,
            )
            rows = [
                {
                    "timestamp": pd.Timestamp(a.timestamp, unit="ms", tz="UTC")
                    .tz_convert("America/New_York")
                    .tz_localize(None),
                    "open":   float(a.open),
                    "high":   float(a.high),
                    "low":    float(a.low),
                    "close":  float(a.close),
                    "volume": float(a.volume),
                }
                for a in aggs
            ]
            return rows

        except Exception as exc:  # noqa: BLE001
            wait = _BACKOFF_BASE ** attempt
            if attempt == _MAX_RETRIES:
                log.error(
                    "Chunk %s→%s for %s failed after %d attempts: %s",
                    chunk_start, chunk_end, ticker, _MAX_RETRIES, exc,
                )
                raise
            log.warning(
                "Attempt %d/%d for %s [%s, %s] failed (%s). Retrying in %.1fs…",
                attempt, _MAX_RETRIES, ticker, chunk_start, chunk_end, exc, wait,
            )
            time.sleep(wait)

    return []  # unreachable; satisfies type checker


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def fetch_intraday_1min(
    ticker: str,
    from_date: str,
    to_date: str,
    data_dir: str = "data/",
) -> pd.DataFrame:
    """
    Download 1-minute OHLCV bars for *ticker* and save to a Parquet file.

    The download is split into 30-calendar-day chunks to stay well within
    the Massive API's per-request row limits.  Each chunk is retried up to
    _MAX_RETRIES times with exponential back-off.

    Parameters
    ----------
    ticker    : Asset ticker as recognised by the Massive API (e.g. 'AAPL').
                Use 'DIA' for the DJIA proxy – do NOT pass 'DJIA'.
    from_date : Inclusive start date, ISO format 'YYYY-MM-DD'.
    to_date   : Inclusive end date, ISO format 'YYYY-MM-DD'.
    data_dir  : Directory where the Parquet file will be written.

    Returns
    -------
    pd.DataFrame with columns [timestamp, ticker, open, high, low, close, volume]
        indexed by *timestamp* (timezone-naive, America/New_York local time).
    """
    from massive import RESTClient  # imported here to avoid hard dependency at import time

    api_key = os.getenv("MASSIVE_TOKEN")
    if not api_key:
        raise EnvironmentError(
            "MASSIVE_TOKEN environment variable is not set. "
            "Export your Massive API key before calling fetch_intraday_1min()."
        )

    client = RESTClient(api_key=api_key)

    chunks = _date_chunks(from_date, to_date)
    log.info(
        "Fetching %s from %s to %s in %d chunk(s)…",
        ticker, from_date, to_date, len(chunks),
    )

    all_rows: list[dict] = []
    for i, (chunk_start, chunk_end) in enumerate(chunks, 1):
        log.info("  Chunk %d/%d: %s → %s", i, len(chunks), chunk_start, chunk_end)
        rows = _fetch_chunk_with_retry(client, ticker, chunk_start, chunk_end)
        log.info("    → %d bars", len(rows))
        all_rows.extend(rows)

    if not all_rows:
        log.warning("No data returned for %s [%s, %s].", ticker, from_date, to_date)
        return pd.DataFrame(
            columns=["timestamp", "ticker", "open", "high", "low", "close", "volume"]
        )

    df = pd.DataFrame(all_rows)
    df.insert(1, "ticker", ticker)
    df = df.set_index("timestamp").sort_index()

    # De-duplicate (Massive API may return overlapping bars at chunk boundaries)
    df = df[~df.index.duplicated(keep="first")]

    out_path = Path(data_dir) / f"{ticker}_1min.parquet"
    df.to_parquet(out_path, engine="pyarrow", compression="snappy")
    log.info("Saved %d bars to %s", len(df), out_path)

    return df


def load_intraday_1min(ticker: str, data_dir: str = "data/") -> pd.DataFrame:
    """
    Load a previously saved 1-minute bar Parquet file for *ticker*.

    Parameters
    ----------
    ticker   : Asset ticker (e.g. 'AAPL' or 'DIA').
    data_dir : Directory that contains the Parquet file.

    Returns
    -------
    pd.DataFrame with columns [ticker, open, high, low, close, volume]
        indexed by *timestamp*.

    Raises
    ------
    FileNotFoundError if the Parquet file does not exist.
    """
    path = Path(data_dir) / f"{ticker}_1min.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"Parquet file not found: {path}. "
            f"Run fetch_intraday_1min('{ticker}', ...) first."
        )
    df = pd.read_parquet(path, engine="pyarrow")
    log.info("Loaded %d bars for %s from %s", len(df), ticker, path)
    return df


def fetch_all_universe(
    from_date: str,
    to_date: str,
    data_dir: str = "data/",
    tickers: Optional[list[str]] = None,
) -> dict[str, pd.DataFrame]:
    """
    Fetch 1-minute bars for all assets in UNIVERSE (or a custom list).

    Failures for individual tickers are logged but do not abort the loop,
    so a partial result is always returned.

    Parameters
    ----------
    from_date : Inclusive start date, ISO format 'YYYY-MM-DD'.
    to_date   : Inclusive end date, ISO format 'YYYY-MM-DD'.
    data_dir  : Directory where Parquet files will be written.
    tickers   : Optional override list of tickers. Defaults to UNIVERSE.

    Returns
    -------
    dict mapping ticker → DataFrame (only successfully fetched tickers).
    """
    Path(data_dir).mkdir(parents=True, exist_ok=True)
    target = tickers if tickers is not None else UNIVERSE
    results: dict[str, pd.DataFrame] = {}

    for ticker in target:
        try:
            df = fetch_intraday_1min(ticker, from_date, to_date, data_dir)
            results[ticker] = df
        except Exception as exc:  # noqa: BLE001
            log.error("Failed to fetch %s: %s", ticker, exc)

    log.info(
        "fetch_all_universe complete: %d/%d tickers fetched successfully.",
        len(results), len(target),
    )
    return results


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    from datetime import date

    api_key = os.getenv("MASSIVE_TOKEN")
    if not api_key:
        log.warning(
            "MASSIVE_TOKEN not set – skipping smoke test. "
            "Set the environment variable and re-run to download data."
        )
        sys.exit(0)

    # Fetch roughly 2 months of AAPL 1-minute data
    _to = date.today().isoformat()
    _from = (date.today() - timedelta(days=62)).isoformat()

    log.info("=== Smoke test: AAPL 1-min bars from %s to %s ===", _from, _to)
    df = fetch_intraday_1min("AAPL", _from, _to, data_dir="data/")
    log.info("Result shape: %s", df.shape)
    log.info("Date range  : %s → %s", df.index.min(), df.index.max())
    log.info("Columns     : %s", list(df.columns))
    print(df.head())
