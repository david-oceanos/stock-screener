"""Minervini Trend Template + VCP screen over US-listed stocks, written as JSON.

Pipeline:

1. Load RS ratings (Fred6725/rs-log). No ratings, no scan.
2. Take the US-listed universe and keep the stocks that have an RS rating. By
   default only those at or above the RS minimum are priced, because a stock
   below it cannot pass criterion 8 whatever its chart looks like.
3. Bulk-download two years of daily bars (yfinance) and drop any unfinished
   session so every number comes from completed days.
4. Apply all eight Trend Template criteria. Only 8-of-8 stocks become
   candidates.
5. For each candidate, detect VCP contractions and the pivot, and derive
   entry, stop, target and support.
6. Check the market itself (SPX, QQQ, IWM) and write one JSON report.
"""

import json
import logging
import math
import os
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from ..data.bulk_price_fetcher import drop_incomplete_session, fetch_bulk_history
from ..data.rs_ratings import RSRatings
from .minervini import (
    CRITERIA_KEYS,
    DEFAULT_THRESHOLDS,
    MIN_BARS_FOR_TEMPLATE,
    TRADING_DAYS_PER_MONTH,
    TemplateThresholds,
    analyze_vcp,
    build_levels,
    clean_price_frame,
    evaluate_trend_template,
    rank_score,
)
from .vcp_calculators import VENDORED_COMMIT, VENDORED_FROM

logger = logging.getLogger(__name__)

SCHEMA_VERSION = "1.0"
LATEST_FILENAME = "latest.json"
SUMMARY_FILENAME = "summary.json"

# Label -> Yahoo symbols to try in order. SPY stands in if the index itself
# does not download.
INDEX_SYMBOLS: Dict[str, List[str]] = {
    "SPX": ["^GSPC", "SPY"],
    "QQQ": ["QQQ"],
    "IWM": ["IWM"],
}

ACTIONABLE_HINTS = ("triggered", "at_trigger", "near_trigger")
RS_STALE_AFTER_DAYS = 3


class ScanError(RuntimeError):
    """The scan could not produce a trustworthy report."""


@dataclass
class ScanConfig:
    thresholds: TemplateThresholds = DEFAULT_THRESHOLDS
    min_price: float = 5.0
    min_avg_volume: int = 250_000
    rs_prefilter: bool = True
    period: str = "2y"
    lookback_days: int = 120
    breakout_volume_ratio: float = 1.5
    max_risk_pct: float = 5.0
    target_gain_pct: float = 20.0
    chunk_size: int = 100
    pause_seconds: float = 1.0
    max_tickers: Optional[int] = None
    only_tickers: Optional[List[str]] = None
    include_partial_session: bool = False
    max_price_failure_rate: float = 0.5
    shortlist_size: int = 25

    @property
    def scope(self) -> str:
        """``full`` for the whole universe, ``tickers`` or ``sample`` otherwise."""
        if self.only_tickers:
            return "tickers"
        return "full" if self.max_tickers is None else "sample"

    def criteria_dict(self) -> Dict:
        return {
            **self.thresholds.as_dict(),
            "criteria_required": len(CRITERIA_KEYS),
            "min_price": self.min_price,
            "min_avg_volume_50d": self.min_avg_volume,
            "rs_prefilter": self.rs_prefilter,
            "vcp_lookback_days": self.lookback_days,
            "breakout_volume_ratio": self.breakout_volume_ratio,
            "max_risk_pct": self.max_risk_pct,
            "target_gain_pct": self.target_gain_pct,
        }


def select_universe(
    rs: RSRatings, listed: Optional[Set[str]], config: ScanConfig
) -> Tuple[List[str], Dict]:
    """Choose which tickers to price.

    ``listed`` is the US-listed common stock universe, or ``None`` if it could
    not be fetched, in which case every rs-log ticker is used.
    """
    rated = set(rs.records)
    if config.only_tickers:
        # Named stocks are always priced and judged, whatever their rating, so
        # the report can say exactly why each one passed or failed.
        wanted = list(dict.fromkeys(t.strip().upper() for t in config.only_tickers if t.strip()))
        with_rating = sum(1 for t in wanted if t in rated)
        stats = {
            "source": "explicit ticker list",
            "listed": None,
            "with_rs_rating": with_rating,
            "without_rs_rating": len(wanted) - with_rating,
            "below_rs_minimum_not_priced": 0,
            "illiquid_on_rs_snapshot_not_priced": 0,
            "priced": len(wanted),
        }
        return wanted, stats
    else:
        in_scope = sorted(rated if listed is None else rated & listed)
        stats = {
            "source": "rs-log tickers only" if listed is None else "US listings with an RS rating",
            "listed": None if listed is None else len(listed),
            "with_rs_rating": len(in_scope),
            "without_rs_rating": None if listed is None else len(listed - rated),
        }

    below_rs = 0
    prefiltered_illiquid = 0
    to_fetch: List[str] = []
    for ticker in in_scope:
        record = rs.records[ticker]
        if config.rs_prefilter and record["rs_rating"] < config.thresholds.min_rs_rating:
            below_rs += 1
            continue
        # Coarse liquidity pre-check on rs-log's own snapshot, with slack so a
        # borderline stock is still priced and judged on fresh data.
        snapshot_price = record.get("price")
        snapshot_volume = record.get("avg_volume_50d")
        if config.rs_prefilter and (
            (snapshot_price is not None and snapshot_price < 0.8 * config.min_price)
            or (snapshot_volume is not None and snapshot_volume < 0.5 * config.min_avg_volume)
        ):
            prefiltered_illiquid += 1
            continue
        to_fetch.append(ticker)

    if config.max_tickers is not None:
        to_fetch = to_fetch[: config.max_tickers]

    stats.update(
        {
            "below_rs_minimum_not_priced": below_rs,
            "illiquid_on_rs_snapshot_not_priced": prefiltered_illiquid,
            "priced": len(to_fetch),
        }
    )
    return to_fetch, stats


def evaluate_ticker(
    ticker: str, frame: pd.DataFrame, rs_record: Optional[Dict], config: ScanConfig
) -> Dict:
    """Screen one stock. ``outcome`` says where it stopped."""
    frame = clean_price_frame(frame)
    bars = len(frame)
    if bars < MIN_BARS_FOR_TEMPLATE:
        return {"ticker": ticker, "outcome": "insufficient_history", "history_bars": bars}

    price = float(frame["Close"].iloc[-1])
    if price < config.min_price:
        return {"ticker": ticker, "outcome": "below_min_price", "price": round(price, 2)}

    avg_volume = None
    if "Volume" in frame.columns:
        recent_volume = frame["Volume"].iloc[-50:].dropna()
        if len(recent_volume):
            avg_volume = float(recent_volume.mean())
    if avg_volume is None or avg_volume < config.min_avg_volume:
        return {
            "ticker": ticker,
            "outcome": "below_min_volume",
            "avg_volume_50d": None if avg_volume is None else int(avg_volume),
        }

    rs_rating = None if rs_record is None else rs_record.get("rs_rating")
    template = evaluate_trend_template(frame, rs_rating, config.thresholds)
    if not template["passed"]:
        return {
            "ticker": ticker,
            "outcome": "failed_template",
            "criteria_passed": template["criteria_passed"],
            "failed": template["failed"],
            "rs_rating": rs_rating,
            "values": template["values"],
        }

    vcp = analyze_vcp(
        frame,
        current_price=price,
        lookback_days=config.lookback_days,
        breakout_volume_ratio=config.breakout_volume_ratio,
    )
    levels = build_levels(
        vcp.get("pivot_price"),
        vcp.get("last_contraction_low"),
        vcp.get("stop_loss_price"),
        sma_50=template["values"]["sma_50"],
        max_risk_pct=config.max_risk_pct,
        target_gain_pct=config.target_gain_pct,
    )

    record = rs_record or {}
    candidate = {
        "ticker": ticker,
        "exchange": record.get("exchange"),
        "sector": record.get("sector"),
        "industry": record.get("industry"),
        "price": round(price, 2),
        "price_date": frame.index[-1].strftime("%Y-%m-%d"),
        "avg_volume_50d": int(avg_volume),
        "market_cap": record.get("market_cap"),
        "float_shares": record.get("float_shares"),
        "revenue_growth": record.get("revenue_growth"),
        "rs": {
            "rating": rs_rating,
            "rating_1m_ago": record.get("rs_rating_1m_ago"),
            "rating_3m_ago": record.get("rs_rating_3m_ago"),
            "rating_6m_ago": record.get("rs_rating_6m_ago"),
            "rank": record.get("rs_rank"),
        },
        "trend_template": {
            "passed": True,
            "criteria_passed": template["criteria_passed"],
            "criteria": template["criteria"],
            "values": template["values"],
            "sma200_rising_months": template["sma200_rising_months"],
            "history_bars": template["history_bars"],
        },
        "setup": "vcp" if vcp.get("valid_vcp") else "trend_template_only",
        "trigger_hint": vcp.get("trigger_hint"),
        "vcp": vcp,
        "levels": levels,
        "rank_score": rank_score(vcp, rs_rating),
    }
    return {"ticker": ticker, "outcome": "candidate", "candidate": candidate}


def check_index(frame: pd.DataFrame) -> Optional[Dict]:
    """Market-direction check for one index: the three M conditions.

    Passes when price is above the 50-day SMA, the 50-day is above the 150-day,
    and the 200-day has risen over the past month.
    """
    frame = clean_price_frame(frame)
    if len(frame) < MIN_BARS_FOR_TEMPLATE:
        return None
    close = frame["Close"]
    sma_50 = close.rolling(50).mean().iloc[-1]
    sma_150 = close.rolling(150).mean().iloc[-1]
    sma_200_series = close.rolling(200).mean()
    sma_200 = sma_200_series.iloc[-1]
    sma_200_month_ago = sma_200_series.iloc[-1 - TRADING_DAYS_PER_MONTH]
    price = close.iloc[-1]
    if any(pd.isna(v) for v in (price, sma_50, sma_150, sma_200, sma_200_month_ago)):
        return None

    conditions = {
        "price_above_sma50": bool(price > sma_50),
        "sma50_above_sma150": bool(sma_50 > sma_150),
        "sma200_rising_1_month": bool(sma_200 > sma_200_month_ago),
    }
    return {
        "pass": all(conditions.values()),
        **conditions,
        "price_above_sma200": bool(price > sma_200),
        "price": round(float(price), 2),
        "sma_50": round(float(sma_50), 2),
        "sma_150": round(float(sma_150), 2),
        "sma_200": round(float(sma_200), 2),
        "price_date": frame.index[-1].strftime("%Y-%m-%d"),
    }


def market_check(index_frames: Dict[str, pd.DataFrame]) -> Dict:
    """Evaluate SPX, QQQ and IWM. ``m_criterion_pass`` is None if any is missing."""
    indexes: Dict[str, Optional[Dict]] = {}
    for label, symbols in INDEX_SYMBOLS.items():
        result = None
        for symbol in symbols:
            frame = index_frames.get(symbol)
            if frame is None or frame.empty:
                continue
            result = check_index(frame)
            if result is not None:
                result["symbol"] = symbol
                break
        indexes[label] = result

    evaluated = [r for r in indexes.values() if r is not None]
    if len(evaluated) < len(indexes):
        overall = None
    else:
        overall = all(r["pass"] for r in evaluated)
    return {
        "m_criterion_pass": overall,
        "indexes_passing": sum(1 for r in evaluated if r["pass"]),
        "indexes_evaluated": len(evaluated),
        "rule": "price > 50-day SMA, 50-day > 150-day, 200-day SMA rising over 1 month",
        "indexes": indexes,
    }


def _shortlist_entry(candidate: Dict) -> Dict:
    vcp = candidate["vcp"]
    levels = candidate.get("levels") or {}
    return {
        "ticker": candidate["ticker"],
        "exchange": candidate.get("exchange"),
        "industry": candidate.get("industry"),
        "price": candidate["price"],
        "rs_rating": candidate["rs"]["rating"],
        "setup": candidate["setup"],
        "trigger_hint": candidate["trigger_hint"],
        "pattern": vcp.get("pattern"),
        "distance_from_pivot_pct": vcp.get("distance_from_pivot_pct"),
        "entry": levels.get("entry"),
        "stop": levels.get("stop"),
        "risk_pct": levels.get("risk_pct"),
        "target": levels.get("target"),
        "support": levels.get("support"),
        "structure_wider_than_max_risk": levels.get("structure_wider_than_max_risk"),
        "volume_dry_up_ratio": (vcp.get("volume") or {}).get("dry_up_ratio"),
        "breakout_volume_detected": (vcp.get("volume") or {}).get("breakout_volume_detected"),
        "rank_score": candidate["rank_score"],
    }


def _ticker_check(result: Dict, rs_record: Optional[Dict]) -> Dict:
    """One row of ``ticker_checks``: why a named stock passed or stopped."""
    outcome = result["outcome"]
    check = {
        "ticker": result["ticker"],
        "outcome": outcome,
        "passed": outcome == "candidate",
        "rs_rating": None if rs_record is None else rs_record.get("rs_rating"),
    }
    if outcome == "candidate":
        candidate = result["candidate"]
        check.update(
            criteria_passed=len(CRITERIA_KEYS),
            failed_criteria=[],
            setup=candidate["setup"],
            trigger_hint=candidate["trigger_hint"],
            values=candidate["trend_template"]["values"],
        )
    elif outcome == "failed_template":
        check.update(
            criteria_passed=result["criteria_passed"],
            failed_criteria=result["failed"],
            values=result["values"],
        )
    else:
        check.update({k: v for k, v in result.items() if k not in ("ticker", "outcome")})
    return check


def sort_candidates(candidates: List[Dict]) -> List[Dict]:
    """Valid VCPs first, then by rank score, RS rating and ticker."""
    return sorted(
        candidates,
        key=lambda c: (
            not c["vcp"].get("valid_vcp", False),
            -c["rank_score"],
            -(c["rs"]["rating"] or 0),
            c["ticker"],
        ),
    )


def build_shortlists(candidates: List[Dict], size: int) -> Dict[str, List[Dict]]:
    """Split the candidates at, through or near their pivot into two lists.

    ``vcp_setups`` are valid volatility contraction patterns. ``developing``
    passed the Trend Template but have no confirmed VCP; their "pivot" is only
    the last swing high, so they need a base confirmed on the chart before they
    are treated as setups. Wide-and-loose patterns are left out of both.
    """
    actionable = [
        c
        for c in candidates
        if c["trigger_hint"] in ACTIONABLE_HINTS and not c["vcp"].get("wide_and_loose")
    ]
    vcp_setups = [c for c in actionable if c["vcp"].get("valid_vcp")]
    # Without a confirmed pattern the pattern score says little, so developing
    # names are ordered by RS rating, then by how close they sit to the pivot.
    developing = sorted(
        (c for c in actionable if not c["vcp"].get("valid_vcp")),
        key=lambda c: (
            -(c["rs"]["rating"] or 0),
            abs(c["vcp"].get("distance_from_pivot_pct") or 0),
            c["ticker"],
        ),
    )
    return {
        "vcp_setups": [_shortlist_entry(c) for c in vcp_setups[:size]],
        "developing": [_shortlist_entry(c) for c in developing[:size]],
    }


def _jsonable(value):
    """Convert numpy and pandas scalars to plain JSON types; NaN becomes null."""
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    return value


def run_scan(
    config: ScanConfig,
    rs: RSRatings,
    listed: Optional[Iterable[str]],
    now: Optional[datetime] = None,
    price_fetcher: Callable[..., Tuple[Dict[str, pd.DataFrame], Dict[str, str]]] = fetch_bulk_history,
    leading_industries: Optional[List[Dict]] = None,
) -> Dict:
    """Run the screen and return the report dict.

    Raises ``ScanError`` rather than return a report built on too little data.
    """
    now = now or datetime.now(timezone.utc)
    warnings: List[str] = list(rs.warnings)

    listed_set = None if listed is None else set(listed)
    if listed_set is None and not config.only_tickers:
        warnings.append("US listing directory unavailable; universe is rs-log tickers only")

    to_fetch, universe_stats = select_universe(rs, listed_set, config)
    if not to_fetch:
        raise ScanError("No tickers to scan after applying the RS minimum")

    index_symbols = [s for symbols in INDEX_SYMBOLS.values() for s in symbols]
    logger.info(f"Pricing {len(to_fetch):,} stocks and {len(index_symbols)} index symbols")
    frames, failures = price_fetcher(
        index_symbols + to_fetch,
        period=config.period,
        chunk_size=config.chunk_size,
        pause_seconds=config.pause_seconds,
    )

    # Completed sessions only.
    partial_dropped = 0
    if not config.include_partial_session:
        for symbol in list(frames):
            frames[symbol], dropped = drop_incomplete_session(frames[symbol], now)
            partial_dropped += int(dropped)
        if partial_dropped:
            warnings.append(
                "US session in progress at scan time; today's partial bar was excluded"
            )

    stock_failures = {t: reason for t, reason in failures.items() if t in set(to_fetch)}
    failure_rate = len(stock_failures) / len(to_fetch)
    # A named-ticker run reports a missing stock as such instead of aborting.
    if failure_rate > config.max_price_failure_rate and not config.only_tickers:
        raise ScanError(
            f"Price download failed for {len(stock_failures)}/{len(to_fetch)} stocks "
            f"({failure_rate:.0%}); not writing a report"
        )
    if failure_rate > 0.05:
        warnings.append(
            f"Price data missing for {len(stock_failures)} of {len(to_fetch)} stocks "
            f"({failure_rate:.0%})"
        )

    market = market_check({s: frames.get(s) for s in index_symbols})
    if market["m_criterion_pass"] is None:
        warnings.append("Index data incomplete; market direction not confirmed")

    outcomes: Counter = Counter()
    criterion_failures: Counter = Counter()
    failed_exactly_one: Counter = Counter()
    candidates: List[Dict] = []
    ticker_checks: List[Dict] = []
    for ticker in to_fetch:
        frame = frames.get(ticker)
        if frame is None or frame.empty:
            outcomes["no_price_data"] += 1
            ticker_checks.append({"ticker": ticker, "outcome": "no_price_data", "passed": False})
            continue
        result = evaluate_ticker(ticker, frame, rs.get(ticker), config)
        outcomes[result["outcome"]] += 1
        ticker_checks.append(_ticker_check(result, rs.get(ticker)))
        if result["outcome"] == "candidate":
            candidates.append(result["candidate"])
        elif result["outcome"] == "failed_template":
            for key in result["failed"]:
                criterion_failures[key] += 1
            if len(result["failed"]) == 1:
                failed_exactly_one[result["failed"][0]] += 1

    candidates = sort_candidates(candidates)

    price_dates = [c["price_date"] for c in candidates]
    index_dates = [r["price_date"] for r in market["indexes"].values() if r]
    price_date = max(index_dates) if index_dates else (max(price_dates) if price_dates else None)

    rs_provenance = rs.provenance(now)
    rs_age = rs_provenance["age_days"]
    if rs_age is not None and rs_age > RS_STALE_AFTER_DAYS:
        warnings.append(f"RS ratings are {rs_age} days old (published {rs.as_of})")

    hint_counts = Counter(c["trigger_hint"] for c in candidates)
    valid_vcp_count = sum(1 for c in candidates if c["vcp"].get("valid_vcp"))

    report = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": now.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "market": "US",
        "scope": config.scope,
        "price_date": price_date,
        "status": "degraded" if warnings else "ok",
        "warnings": warnings,
        "sources": {
            "prices": {
                "provider": "yfinance",
                "period": config.period,
                "adjustment": "split-adjusted, not dividend-adjusted",
                "partial_session_excluded": bool(partial_dropped),
            },
            "rs_ratings": rs_provenance,
            "vcp_calculators": {"provider": VENDORED_FROM, "commit": VENDORED_COMMIT},
        },
        "criteria": config.criteria_dict(),
        "market_check": market,
        "universe": {
            **universe_stats,
            "price_data_missing": outcomes.get("no_price_data", 0),
            "insufficient_history": outcomes.get("insufficient_history", 0),
            "below_min_price": outcomes.get("below_min_price", 0),
            "below_min_volume": outcomes.get("below_min_volume", 0),
            "failed_trend_template": outcomes.get("failed_template", 0),
            "passed_trend_template": len(candidates),
        },
        "trend_template_failures": {
            "note": "Counts among priced stocks only. Stocks failing one criterion are "
            "not candidates; they are counted here, not listed.",
            "by_criterion": {key: criterion_failures.get(key, 0) for key in CRITERIA_KEYS},
            "failed_exactly_one": {key: failed_exactly_one.get(key, 0) for key in CRITERIA_KEYS},
        },
        "summary": {
            "candidates": len(candidates),
            "valid_vcp": valid_vcp_count,
            "by_trigger_hint": dict(sorted(hint_counts.items())),
            **build_shortlists(candidates, config.shortlist_size),
        },
        "leading_industries": leading_industries or [],
    }
    if config.only_tickers:
        report["ticker_checks"] = ticker_checks
    report["candidates"] = candidates
    return _jsonable(report)


def render_report(report: Dict) -> str:
    """Serialise a report: indented header, then one candidate per line.

    Keeping each candidate on its own line holds the file to a few hundred
    bytes per stock, gives line-level diffs between daily scans and lets a
    single stock be pulled out with grep.
    """
    header = {key: value for key, value in report.items() if key != "candidates"}
    text = json.dumps(header, indent=1, allow_nan=False, ensure_ascii=False)
    rows = [
        "  " + json.dumps(c, separators=(",", ":"), allow_nan=False, ensure_ascii=False)
        for c in report.get("candidates", [])
    ]
    body = "[\n" + ",\n".join(rows) + "\n ]" if rows else "[]"
    return text[: text.rstrip().rfind("}")].rstrip() + ',\n "candidates": ' + body + "\n}\n"


def build_summary(report: Dict) -> Dict:
    """The report without per-stock detail: small enough to read in one go.

    Everything in ``latest.json`` except ``candidates``, plus the list of
    tickers that passed, so a reader can check whether a stock is still a
    candidate without loading the full file.
    """
    summary = {key: value for key, value in report.items() if key != "candidates"}
    summary["full_report"] = LATEST_FILENAME
    summary["candidate_tickers"] = sorted(c["ticker"] for c in report.get("candidates", []))
    return summary


def render_summary(report: Dict) -> str:
    """Serialise :func:`build_summary`, with the ticker list on one line."""
    summary = build_summary(report)
    tickers = summary.pop("candidate_tickers")
    text = json.dumps(summary, indent=1, allow_nan=False, ensure_ascii=False)
    ticker_text = json.dumps(tickers, separators=(",", ":"), ensure_ascii=False)
    return text[: text.rstrip().rfind("}")].rstrip() + ',\n "candidate_tickers": ' + ticker_text + "\n}\n"


def write_report(report: Dict, out_dir: str = "./data/minervini") -> Path:
    """Write ``latest.json`` and ``summary.json`` to ``out_dir``.

    Both files are rendered and parsed back before either is replaced, so a
    report that cannot be serialised leaves the previous pair untouched. Each
    replace is atomic. Returns the path of ``latest.json``.
    """
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    outputs = [
        (directory / LATEST_FILENAME, render_report(report)),
        (directory / SUMMARY_FILENAME, render_summary(report)),
    ]
    for _, text in outputs:
        json.loads(text)  # never replace a good file with one that does not parse

    staged = []
    try:
        for target, text in outputs:
            handle, temp_name = tempfile.mkstemp(dir=directory, prefix=f".{target.stem}-", suffix=".json")
            staged.append((temp_name, target))
            with os.fdopen(handle, "w", encoding="utf-8") as temp_file:
                temp_file.write(text)
            os.chmod(temp_name, 0o644)
        for temp_name, target in staged:
            os.replace(temp_name, target)
    finally:
        for temp_name, _ in staged:
            if os.path.exists(temp_name):
                os.unlink(temp_name)
    return directory / LATEST_FILENAME


def format_summary(report: Dict) -> str:
    """Plain-text digest of a report for the terminal and CI logs."""
    market = report["market_check"]
    rs = report["sources"]["rs_ratings"]
    universe = report["universe"]
    summary = report["summary"]

    def verdict(value) -> str:
        return "PASS" if value else ("UNKNOWN" if value is None else "FAIL")

    lines = [
        f"Minervini scan  {report['generated_at']}  (prices to {report['price_date']})",
        f"Status: {report['status']}",
    ]
    lines += [f"  warning: {w}" for w in report["warnings"]]
    lines.append(
        f"RS ratings: {rs['rows']:,} tickers, published {rs['as_of'] or 'unknown'}"
        + (f" ({rs['age_days']}d old)" if rs["age_days"] is not None else "")
    )
    index_bits = [
        f"{label} {verdict(result['pass'] if result else None)}"
        for label, result in market["indexes"].items()
    ]
    lines.append(f"Market direction: {verdict(market['m_criterion_pass'])}  ({', '.join(index_bits)})")
    lines.append(
        f"Universe: {universe['with_rs_rating']:,} rated, {universe['priced']:,} priced, "
        f"{universe['passed_trend_template']:,} passed 8/8, {summary['valid_vcp']} valid VCP"
    )
    lines.append(f"By trigger: {summary['by_trigger_hint']}")

    def number(value, spec):
        return format(value, spec) if value is not None else "-"

    sections = (
        ("VCP setups (valid pattern, at or near pivot)", summary["vcp_setups"]),
        ("Developing (8/8 template, no confirmed VCP; pivot = last swing high)", summary["developing"]),
    )
    for title, rows in sections:
        lines += ["", f"{title}: {len(rows)}"]
        if not rows:
            lines.append("  (none)")
            continue
        lines.append(
            f"  {'Ticker':<7}{'RS':>3}  {'Trigger':<13}{'Price':>9}{'Pivot':>9}"
            f"{'Dist%':>7}{'Stop':>9}{'Risk%':>6}  Pattern"
        )
        for row in rows:
            lines.append(
                f"  {row['ticker']:<7}{number(row['rs_rating'], 'd'):>3}  "
                f"{row['trigger_hint']:<13}{number(row['price'], '.2f'):>9}"
                f"{number(row['entry'], '.2f'):>9}{number(row['distance_from_pivot_pct'], '.1f'):>7}"
                f"{number(row['stop'], '.2f'):>9}{number(row['risk_pct'], '.1f'):>6}  "
                f"{row['pattern'] or '-'}"
            )
    return "\n".join(lines)
