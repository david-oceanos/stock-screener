#!/usr/bin/env python3
"""Strict Minervini screen of US stocks, written to data/minervini/latest.json
(with a small data/minervini/summary.json beside it).

All eight Trend Template criteria must pass. RS ratings come from
Fred6725/rs-log, prices from yfinance, and VCP contraction and pivot detection
from the calculators vendored out of tradermonty/claude-trading-skills. No API
keys and no paid data.

Usage:
    python run_minervini_scan.py                      # full US scan (about a minute)
    python run_minervini_scan.py --max-tickers 150    # quick smoke run
    python run_minervini_scan.py --tickers AAPL,NVDA  # named stocks, with the reason each passed or failed
    python run_minervini_scan.py --min-rs 80          # stricter RS cut

Exit status is non-zero, and the previous latest.json is left untouched, when
RS ratings cannot be loaded or most price downloads fail.
"""

import argparse
import logging
import sys

from src.data.rs_ratings import (
    DEFAULT_RS_URL,
    RSDataError,
    load_leading_industries,
    load_rs_ratings,
)
from src.data.universe_fetcher import USStockUniverseFetcher
from src.screening.minervini import TemplateThresholds
from src.screening.minervini_scan import (
    ScanConfig,
    ScanError,
    format_summary,
    run_scan,
    write_report,
)

logger = logging.getLogger("minervini_scan")

DEFAULT_OUT_DIR = "./data/minervini"
ADHOC_OUT_DIR = "./data/minervini/adhoc"


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Strict Minervini Trend Template + VCP screen")
    parser.add_argument(
        "--out-dir",
        help="Where latest.json and summary.json are written. Default ./data/minervini for a "
        "full scan, ./data/minervini/adhoc for --tickers or --max-tickers, so a partial "
        "run never replaces the full screen",
    )
    parser.add_argument("--min-rs", type=int, default=70, help="Criterion 8: minimum RS rating (default 70)")
    parser.add_argument("--min-above-low", type=float, default=25.0,
                        help="Criterion 6: minimum %% above the 52-week low (default 25)")
    parser.add_argument("--max-below-high", type=float, default=25.0,
                        help="Criterion 7: maximum %% below the 52-week high (default 25)")
    parser.add_argument("--min-price", type=float, default=5.0, help="Minimum share price (default 5)")
    parser.add_argument("--min-avg-volume", type=int, default=250_000,
                        help="Minimum 50-day average volume (default 250,000)")
    parser.add_argument("--max-risk-pct", type=float, default=5.0,
                        help="Cap on stop distance from the pivot, in %% (default 5)")
    parser.add_argument("--target-gain-pct", type=float, default=20.0,
                        help="First target as %% above the pivot (default 20)")
    parser.add_argument("--no-rs-prefilter", action="store_true",
                        help="Price every rated stock, not just those at or above --min-rs. "
                             "Slower; only changes the failure statistics.")
    parser.add_argument("--tickers", help="Comma-separated tickers to scan instead of the universe")
    parser.add_argument("--max-tickers", type=int, help="Scan only the first N tickers (smoke test)")
    parser.add_argument("--rs-url", default=DEFAULT_RS_URL, help="rs_stocks.csv location")
    parser.add_argument("--period", default="2y", help="Price history to download (default 2y)")
    parser.add_argument("--chunk-size", type=int, default=100, help="Tickers per download request")
    parser.add_argument("--pause", type=float, default=1.0, help="Seconds between download requests")
    parser.add_argument("--include-partial-session", action="store_true",
                        help="Keep today's unfinished bar when run during market hours")
    parser.add_argument("--quiet", action="store_true", help="Only log warnings and errors")
    args = parser.parse_args(argv)

    if not 0 <= args.min_rs <= 99:
        parser.error("--min-rs must be between 0 and 99")
    if not 0 < args.max_risk_pct <= 50:
        parser.error("--max-risk-pct must be between 0 and 50")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        force=True,
    )
    # yfinance logs every delisted or empty ticker at ERROR; those are counted
    # in the report instead.
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)

    config = ScanConfig(
        thresholds=TemplateThresholds(
            min_rs_rating=args.min_rs,
            min_pct_above_52w_low=args.min_above_low,
            max_pct_below_52w_high=args.max_below_high,
        ),
        min_price=args.min_price,
        min_avg_volume=args.min_avg_volume,
        rs_prefilter=not args.no_rs_prefilter,
        period=args.period,
        max_risk_pct=args.max_risk_pct,
        target_gain_pct=args.target_gain_pct,
        chunk_size=args.chunk_size,
        pause_seconds=args.pause,
        max_tickers=args.max_tickers,
        only_tickers=[t.strip() for t in args.tickers.split(",") if t.strip()] if args.tickers else None,
        include_partial_session=args.include_partial_session,
    )

    try:
        rs = load_rs_ratings(url=args.rs_url)
    except RSDataError as error:
        logger.error(f"RS ratings unavailable, scan aborted: {error}")
        return 1

    listed = None
    if not config.only_tickers:
        try:
            listed = USStockUniverseFetcher().fetch_universe() or None
        except Exception as error:  # FTP directory fetch; any failure falls back
            logger.warning(f"Could not fetch US listings: {error}")
        if listed is None:
            logger.warning("Falling back to rs-log tickers as the universe")

    try:
        report = run_scan(config, rs, listed, leading_industries=load_leading_industries())
    except ScanError as error:
        logger.error(f"Scan aborted: {error}")
        return 1

    out_dir = args.out_dir or (DEFAULT_OUT_DIR if config.scope == "full" else ADHOC_OUT_DIR)
    path = write_report(report, out_dir)
    print(format_summary(report))
    print(f"\nWrote {path} and {path.with_name('summary.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
