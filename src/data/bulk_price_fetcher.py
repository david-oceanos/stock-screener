"""Bulk daily price history via yfinance.

The per-ticker fetchers in this package make one request per stock, which is
what the full signal scan needs because it also pulls fundamentals. The
Minervini screen only needs OHLCV, so it downloads in chunks instead: a couple
of thousand tickers in a few minutes rather than an hour.

Prices are split-adjusted but not dividend-adjusted (``auto_adjust=False``), so
pivots, stops and moving averages line up with what a standard chart shows.
"""

import logging
import time
from datetime import datetime, timezone
from typing import Callable, Dict, Iterable, List, Optional, Tuple
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

OHLCV_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]
NEW_YORK = ZoneInfo("America/New_York")
# Daily bars are treated as final a little after the 16:00 ET close.
SESSION_FINAL_HOUR, SESSION_FINAL_MINUTE = 16, 15


def _chunks(items: List[str], size: int) -> Iterable[List[str]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _extract_ticker_frame(data: Optional[pd.DataFrame], ticker: str) -> pd.DataFrame:
    """Pull one ticker's OHLCV out of a yfinance download result."""
    if data is None or data.empty:
        return pd.DataFrame()

    if isinstance(data.columns, pd.MultiIndex):
        if ticker in data.columns.get_level_values(0):
            frame = data[ticker]
        elif ticker in data.columns.get_level_values(-1):
            frame = data.xs(ticker, axis=1, level=-1)
        else:
            return pd.DataFrame()
    else:
        frame = data

    columns = [c for c in OHLCV_COLUMNS if c in frame.columns]
    if "Close" not in columns:
        return pd.DataFrame()

    frame = frame[columns].dropna(subset=["Close"])
    if frame.empty:
        return pd.DataFrame()
    if isinstance(frame.index, pd.DatetimeIndex) and frame.index.tz is not None:
        frame = frame.copy()
        frame.index = frame.index.tz_localize(None)
    return frame.sort_index()


def _download(tickers: List[str], period: str, threads: bool) -> Optional[pd.DataFrame]:
    return yf.download(
        tickers,
        period=period,
        interval="1d",
        auto_adjust=False,
        actions=False,
        group_by="ticker",
        threads=threads,
        progress=False,
    )


def fetch_bulk_history(
    tickers: List[str],
    period: str = "2y",
    chunk_size: int = 100,
    pause_seconds: float = 1.0,
    max_retries: int = 2,
    retry_chunk_size: int = 20,
    downloader: Optional[Callable[[List[str], str, bool], Optional[pd.DataFrame]]] = None,
    sleep: Callable[[float], None] = time.sleep,
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, str]]:
    """Download daily OHLCV for many tickers.

    Tickers that come back empty are retried in smaller, single-threaded chunks
    with a growing pause, which clears both rate limiting and yfinance's
    occasional cache-lock errors.

    Returns ``(frames, failures)``: a frame per ticker that returned data, and a
    reason per ticker that never did.
    """
    downloader = downloader or _download
    unique = list(dict.fromkeys(t for t in tickers if t))
    frames: Dict[str, pd.DataFrame] = {}
    pending = unique

    for attempt in range(max_retries + 1):
        if not pending:
            break
        size = chunk_size if attempt == 0 else retry_chunk_size
        threads = attempt == 0
        if attempt > 0:
            wait = 5.0 * attempt
            logger.info(f"Retry {attempt}: {len(pending)} tickers after {wait:.0f}s")
            sleep(wait)

        still_missing: List[str] = []
        batches = list(_chunks(pending, size))
        for number, chunk in enumerate(batches, 1):
            try:
                data = downloader(chunk, period, threads)
            except Exception as error:  # yfinance raises a wide range of errors
                logger.warning(f"Chunk {number}/{len(batches)} failed: {error}")
                data = None

            for ticker in chunk:
                frame = _extract_ticker_frame(data, ticker)
                if frame.empty:
                    still_missing.append(ticker)
                else:
                    frames[ticker] = frame

            if attempt == 0 and (number % 5 == 0 or number == len(batches)):
                logger.info(
                    f"Prices: {min(number * size, len(pending))}/{len(pending)} requested, "
                    f"{len(frames)} received"
                )
            if number < len(batches):
                sleep(pause_seconds)

        pending = still_missing

    failures = {ticker: "No price data returned" for ticker in pending}
    return frames, failures


def drop_incomplete_session(
    frame: pd.DataFrame, now: Optional[datetime] = None
) -> Tuple[pd.DataFrame, bool]:
    """Remove today's bar if the US session it belongs to has not finished.

    During market hours yfinance returns a partial bar for the current day. Its
    volume and close would distort dry-up ratios and pivot distances, so the
    screen works on completed sessions only.

    Returns the frame and whether a bar was dropped.
    """
    if frame is None or frame.empty or not isinstance(frame.index, pd.DatetimeIndex):
        return frame, False

    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    now_ny = now.astimezone(NEW_YORK)
    final_at = now_ny.replace(
        hour=SESSION_FINAL_HOUR, minute=SESSION_FINAL_MINUTE, second=0, microsecond=0
    )

    last_bar_date = frame.index[-1].date()
    if last_bar_date == now_ny.date() and now_ny < final_at:
        return frame.iloc[:-1], True
    return frame, False
