"""Strict Minervini Trend Template and VCP setup analysis.

Two things live here:

1. The Trend Template. All eight criteria must pass; there is no 7-of-8
   allowance. Criterion 8 uses a real 0-99 RS rating (Fred6725/rs-log) instead
   of the phase-based proxy this project used before. A missing or NaN input
   fails its criterion, so an unknown RS rating is a fail, never a pass.

2. A pandas adapter over the VCP calculators vendored from
   tradermonty/claude-trading-skills (``vcp_calculators/``): contraction
   detection, pivot proximity and volume dry-up, plus mechanical entry, stop
   and target levels derived from the pivot.

Everything here is pure computation on data handed in. Nothing touches the
network.
"""

import math
import numbers
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

import pandas as pd

from .vcp_calculators import (
    calculate_pivot_proximity,
    calculate_vcp_pattern,
    calculate_volume_pattern,
)

TRADING_DAYS_PER_MONTH = 21
TRADING_DAYS_PER_YEAR = 252
# SMA200 today plus SMA200 one month back needs 200 + 21 bars.
MIN_BARS_FOR_TEMPLATE = 200 + TRADING_DAYS_PER_MONTH
MAX_RISING_MONTHS_CHECKED = 5
# Absorbs floating point error so the 25% boundaries are inclusive as stated.
BOUNDARY_TOLERANCE = 1e-9

CRITERIA_KEYS = (
    "c1_price_above_sma150_and_sma200",
    "c2_sma150_above_sma200",
    "c3_sma200_rising_1_month",
    "c4_sma50_above_sma150_and_sma200",
    "c5_price_above_sma50",
    "c6_price_25pct_above_52w_low",
    "c7_price_within_25pct_of_52w_high",
    "c8_rs_rating_70_plus",
)


@dataclass(frozen=True)
class TemplateThresholds:
    """Trend Template cut-offs.

    Defaults follow the 25% / 25% / RS 70 form of the template. Minervini's
    first book uses 30% above the 52-week low; set ``min_pct_above_52w_low`` to
    30 for that variant.
    """

    min_rs_rating: int = 70
    min_pct_above_52w_low: float = 25.0
    max_pct_below_52w_high: float = 25.0
    sma200_rising_sessions: int = TRADING_DAYS_PER_MONTH

    def as_dict(self) -> Dict:
        return asdict(self)


DEFAULT_THRESHOLDS = TemplateThresholds()


def _number(value) -> Optional[float]:
    """Return ``value`` as a float when it is a real, finite number.

    Strings and booleans are rejected rather than coerced: a rating or price
    that arrives as text means something upstream went wrong.
    """
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _positive(value) -> Optional[float]:
    """Return ``value`` as a float when it is a finite number above zero."""
    number = _number(value)
    return number if number is not None and number > 0 else None


def _rating(value) -> Optional[float]:
    """Return an RS rating as a float when it is a finite number in 0-99."""
    number = _number(value)
    return number if number is not None and 0 <= number <= 99 else None


def _round(value: Optional[float], digits: int = 2) -> Optional[float]:
    return None if value is None else round(value, digits)


def check_trend_template(
    *,
    price,
    sma_50,
    sma_150,
    sma_200,
    sma_200_month_ago,
    high_52w,
    low_52w,
    rs_rating,
    thresholds: TemplateThresholds = DEFAULT_THRESHOLDS,
) -> Dict:
    """Apply the eight Trend Template criteria to already-computed values.

    Returns ``passed`` (True only when all eight hold), the per-criterion
    booleans, the list of failed criteria and the values they were judged on.
    """
    price = _positive(price)
    sma_50 = _positive(sma_50)
    sma_150 = _positive(sma_150)
    sma_200 = _positive(sma_200)
    sma_200_month_ago = _positive(sma_200_month_ago)
    high_52w = _positive(high_52w)
    low_52w = _positive(low_52w)
    rs_rating = _rating(rs_rating)

    def known(*values) -> bool:
        return all(v is not None for v in values)

    pct_above_low = (
        (price - low_52w) / low_52w * 100 if known(price, low_52w) else None
    )
    pct_below_high = (
        (high_52w - price) / high_52w * 100 if known(price, high_52w) else None
    )

    criteria = {
        CRITERIA_KEYS[0]: known(price, sma_150, sma_200) and price > sma_150 and price > sma_200,
        CRITERIA_KEYS[1]: known(sma_150, sma_200) and sma_150 > sma_200,
        CRITERIA_KEYS[2]: known(sma_200, sma_200_month_ago) and sma_200 > sma_200_month_ago,
        CRITERIA_KEYS[3]: known(sma_50, sma_150, sma_200)
        and sma_50 > sma_150
        and sma_50 > sma_200,
        CRITERIA_KEYS[4]: known(price, sma_50) and price > sma_50,
        CRITERIA_KEYS[5]: pct_above_low is not None
        and pct_above_low >= thresholds.min_pct_above_52w_low - BOUNDARY_TOLERANCE,
        CRITERIA_KEYS[6]: pct_below_high is not None
        and pct_below_high <= thresholds.max_pct_below_52w_high + BOUNDARY_TOLERANCE,
        CRITERIA_KEYS[7]: rs_rating is not None and rs_rating >= thresholds.min_rs_rating,
    }
    criteria = {key: bool(value) for key, value in criteria.items()}
    failed = [key for key, value in criteria.items() if not value]

    return {
        "passed": not failed,
        "criteria_passed": len(criteria) - len(failed),
        "criteria_total": len(criteria),
        "criteria": criteria,
        "failed": failed,
        "values": {
            "price": _round(price),
            "sma_50": _round(sma_50),
            "sma_150": _round(sma_150),
            "sma_200": _round(sma_200),
            "sma_200_1m_ago": _round(sma_200_month_ago),
            "high_52w": _round(high_52w),
            "low_52w": _round(low_52w),
            "pct_above_52w_low": _round(pct_above_low, 1),
            "pct_below_52w_high": _round(pct_below_high, 1),
            "rs_rating": None if rs_rating is None else int(rs_rating),
        },
    }


def clean_price_frame(price_data: pd.DataFrame) -> pd.DataFrame:
    """Drop bars with no OHLC and return the frame in chronological order.

    A multi-ticker download pads each ticker to the union of all dates, so a
    stock that listed later or did not trade on a day carries all-NaN rows.
    Those are non-sessions for that stock, not data errors.
    """
    if price_data is None or price_data.empty:
        return pd.DataFrame()
    required = [c for c in ("Open", "High", "Low", "Close") if c in price_data.columns]
    if "Close" not in required:
        return pd.DataFrame()
    frame = price_data.dropna(subset=required)
    return frame.sort_index()


def count_sma200_rising_months(sma_200: pd.Series) -> int:
    """Consecutive months, ending today, in which the 200-day SMA rose.

    Each step compares the SMA to its value 21 sessions earlier. Capped at five,
    the top of Minervini's preferred four-to-five month range.
    """
    months = 0
    for step in range(MAX_RISING_MONTHS_CHECKED):
        newer_pos = -1 - step * TRADING_DAYS_PER_MONTH
        older_pos = -1 - (step + 1) * TRADING_DAYS_PER_MONTH
        if abs(older_pos) > len(sma_200):
            break
        newer, older = sma_200.iloc[newer_pos], sma_200.iloc[older_pos]
        if pd.isna(newer) or pd.isna(older) or not newer > older:
            break
        months += 1
    return months


def evaluate_trend_template(
    price_data: pd.DataFrame,
    rs_rating,
    thresholds: TemplateThresholds = DEFAULT_THRESHOLDS,
) -> Dict:
    """Run the Trend Template on a daily OHLCV frame.

    ``price_data`` needs High, Low and Close columns in any order of dates. With
    fewer than ``MIN_BARS_FOR_TEMPLATE`` usable bars the moving averages cannot
    be formed, so the result fails with ``error`` set.
    """
    frame = clean_price_frame(price_data)
    bars = len(frame)

    if bars < MIN_BARS_FOR_TEMPLATE or not {"High", "Low"} <= set(frame.columns):
        result = check_trend_template(
            price=None,
            sma_50=None,
            sma_150=None,
            sma_200=None,
            sma_200_month_ago=None,
            high_52w=None,
            low_52w=None,
            rs_rating=rs_rating,
            thresholds=thresholds,
        )
        result["history_bars"] = bars
        result["sma200_rising_months"] = 0
        result["error"] = f"Insufficient price history ({bars} bars, need {MIN_BARS_FOR_TEMPLATE})"
        return result

    close = frame["Close"]
    sma_50 = close.rolling(50).mean()
    sma_150 = close.rolling(150).mean()
    sma_200 = close.rolling(200).mean()
    window = min(bars, TRADING_DAYS_PER_YEAR)

    result = check_trend_template(
        price=close.iloc[-1],
        sma_50=sma_50.iloc[-1],
        sma_150=sma_150.iloc[-1],
        sma_200=sma_200.iloc[-1],
        sma_200_month_ago=sma_200.iloc[-1 - thresholds.sma200_rising_sessions],
        high_52w=frame["High"].iloc[-window:].max(),
        low_52w=frame["Low"].iloc[-window:].min(),
        rs_rating=rs_rating,
        thresholds=thresholds,
    )
    result["history_bars"] = bars
    result["sma200_rising_months"] = count_sma200_rising_months(sma_200)
    result["error"] = None
    return result


def bars_from_frame(price_data: pd.DataFrame) -> List[Dict]:
    """Convert an OHLCV frame to the newest-first bar dicts the calculators read."""
    frame = clean_price_frame(price_data)
    bars: List[Dict] = []
    for timestamp, row in frame.iloc[::-1].iterrows():
        volume = row.get("Volume")
        bars.append(
            {
                "date": timestamp.strftime("%Y-%m-%d") if hasattr(timestamp, "strftime") else str(timestamp),
                "open": _positive(row.get("Open")),
                "high": _positive(row.get("High")),
                "low": _positive(row.get("Low")),
                "close": _positive(row.get("Close")),
                "volume": None if volume is None or pd.isna(volume) else int(volume),
            }
        )
    return bars


def trigger_hint(distance_from_pivot_pct: Optional[float], trade_status: Optional[str]) -> str:
    """Bucket a setup by where price sits against its pivot.

    ``triggered``    0 to +5% above the pivot (through it, inside the buy zone)
    ``at_trigger``   within 2% below the pivot
    ``near_trigger`` 2 to 5% below
    ``watching``     more than 5% below
    ``extended``     more than 5% above (do not chase)
    ``invalidated``  price is under the stop level
    ``no_pivot``     no pivot could be established
    """
    if trade_status == "BELOW STOP LEVEL":
        return "invalidated"
    if distance_from_pivot_pct is None:
        return "no_pivot"
    if distance_from_pivot_pct > 5:
        return "extended"
    if distance_from_pivot_pct > 0:
        return "triggered"
    if distance_from_pivot_pct >= -2:
        return "at_trigger"
    if distance_from_pivot_pct >= -5:
        return "near_trigger"
    return "watching"


def build_levels(
    pivot_price: Optional[float],
    last_contraction_low: Optional[float],
    structural_stop: Optional[float],
    sma_50: Optional[float] = None,
    max_risk_pct: float = 5.0,
    target_gain_pct: float = 20.0,
) -> Optional[Dict]:
    """Derive mechanical entry, stop, target and support from a pivot.

    Entry is the pivot. The structural stop sits 1% under the last contraction
    low; if that risks more than ``max_risk_pct`` from the pivot, the stop is
    capped at ``max_risk_pct`` and ``structure_wider_than_max_risk`` is set so
    the position can be sized down rather than the stop widened. The target is
    a flat ``target_gain_pct`` above the pivot. These are starting levels for
    chart review, not a substitute for it.
    """
    entry = _positive(pivot_price)
    if entry is None:
        return None

    structural_stop = _positive(structural_stop)
    if structural_stop is not None and structural_stop >= entry:
        structural_stop = None
    structural_risk_pct = (
        (entry - structural_stop) / entry * 100 if structural_stop is not None else None
    )

    capped_stop = entry * (1 - max_risk_pct / 100)
    stop = capped_stop if structural_stop is None else max(structural_stop, capped_stop)
    risk_pct = (entry - stop) / entry * 100

    support = _positive(last_contraction_low)
    support_basis = "last contraction low"
    if support is None or support >= entry:
        support = _positive(sma_50)
        support_basis = "50-day SMA"
        if support is None or support >= entry:
            support, support_basis = None, None

    return {
        "entry": round(entry, 2),
        "stop": round(stop, 2),
        "risk_pct": round(risk_pct, 2),
        "target": round(entry * (1 + target_gain_pct / 100), 2),
        "target_basis": f"pivot +{target_gain_pct:g}%",
        "support": _round(support),
        "support_basis": support_basis,
        "structural_stop": _round(structural_stop),
        "structural_risk_pct": _round(structural_risk_pct),
        "structure_wider_than_max_risk": bool(
            structural_risk_pct is not None and structural_risk_pct > max_risk_pct
        ),
        "max_risk_pct": max_risk_pct,
    }


def _empty_vcp(error: str, **extra) -> Dict:
    result = {
        "valid_vcp": False,
        "score": 0,
        "num_contractions": 0,
        "contractions": [],
        "pattern": None,
        "issues": [],
        "pivot_price": None,
        "last_contraction_low": None,
        "distance_from_pivot_pct": None,
        "trade_status": "NO PIVOT",
        "pivot_score": 0,
        "trigger_hint": "no_pivot",
        "stop_loss_price": None,
        "risk_pct_from_price": None,
        "pattern_duration_days": None,
        "atr_compression_ratio": None,
        "right_side_range_ratio": None,
        "wide_and_loose": False,
        "volume": None,
        "data_available": True,
        "error": error,
    }
    result.update(extra)
    return result


def analyze_vcp(
    price_data: pd.DataFrame,
    current_price: Optional[float] = None,
    lookback_days: int = 120,
    breakout_volume_ratio: float = 1.5,
) -> Dict:
    """Detect VCP contractions and the pivot on a daily OHLCV frame.

    Runs the three vendored calculators in the order their own screener does:
    contraction pattern, then volume over the same lookback slice, then pivot
    proximity. ``current_price`` defaults to the latest close.
    """
    bars = bars_from_frame(price_data)
    if len(bars) < 30:
        return _empty_vcp(f"Insufficient data ({len(bars)} bars, need 30)")

    price = _positive(current_price) or bars[0]["close"]
    if price is None:
        return _empty_vcp("No valid current price")

    pattern = calculate_vcp_pattern(bars, lookback_days=lookback_days)
    if pattern.get("data_available") is False:
        return _empty_vcp(pattern.get("error") or "Price data unavailable", data_available=False)

    contractions = pattern.get("contractions") or []
    pivot_price = _round(_positive(pattern.get("pivot_price")))
    last_low = contractions[-1].get("low_price") if contractions else None

    # The contraction indices are positions inside the lookback slice, so the
    # volume calculator must be given that same slice.
    volume = calculate_volume_pattern(
        bars[:lookback_days],
        pivot_price=pivot_price,
        contractions=contractions,
        breakout_volume_ratio=breakout_volume_ratio,
    )
    volume_available = volume.get("data_available") is not False and not volume.get("error")

    pivot = calculate_pivot_proximity(
        current_price=price,
        pivot_price=pivot_price,
        last_contraction_low=last_low,
        breakout_volume=bool(volume.get("breakout_volume_detected", False)),
    )

    validation = pattern.get("validation") or {}
    pattern_text = (
        " → ".join(f"{c['label']} {c['depth_pct']:.1f}%" for c in contractions)
        if contractions
        else None
    )
    trend = volume.get("contraction_volume_trend") or {}

    return {
        "valid_vcp": bool(pattern.get("valid_vcp", False)),
        "score": int(pattern.get("score") or 0),
        "num_contractions": len(contractions),
        "contractions": [
            {
                "label": c.get("label"),
                "high_date": c.get("high_date"),
                "high_price": c.get("high_price"),
                "low_date": c.get("low_date"),
                "low_price": c.get("low_price"),
                "depth_pct": c.get("depth_pct"),
                "duration_days": c.get("duration_days"),
            }
            for c in contractions
        ],
        "pattern": pattern_text,
        "issues": list(validation.get("issues") or ([pattern["error"]] if pattern.get("error") else [])),
        "pivot_price": pivot_price,
        "last_contraction_low": last_low,
        "distance_from_pivot_pct": pivot.get("distance_from_pivot_pct"),
        "trade_status": pivot.get("trade_status"),
        "pivot_score": int(pivot.get("score") or 0),
        "trigger_hint": trigger_hint(pivot.get("distance_from_pivot_pct"), pivot.get("trade_status")),
        "stop_loss_price": pivot.get("stop_loss_price"),
        "risk_pct_from_price": pivot.get("risk_pct"),
        "pattern_duration_days": pattern.get("pattern_duration_days"),
        "atr_compression_ratio": pattern.get("atr_compression_ratio"),
        "right_side_range_ratio": pattern.get("right_side_range_ratio"),
        "wide_and_loose": bool(pattern.get("wide_and_loose", False)),
        "volume": {
            "score": int(volume.get("score") or 0),
            "dry_up_ratio": volume.get("dry_up_ratio"),
            "avg_volume_50d": volume.get("avg_volume_50d"),
            "breakout_volume_detected": bool(volume.get("breakout_volume_detected", False)),
            "net_accumulation_days_20d": volume.get("net_accumulation"),
            "contraction_volume_declining": trend.get("declining"),
        }
        if volume_available
        else None,
        "data_available": True,
        "error": None,
    }


def rank_score(vcp: Dict, rs_rating: Optional[float]) -> float:
    """Composite 0-100 ordering score: pivot proximity, pattern, RS, volume.

    Used only to sort candidates. It is not a buy signal.
    """
    volume_score = (vcp.get("volume") or {}).get("score", 0)
    rs_component = (rs_rating or 0) / 99 * 100
    score = (
        0.35 * vcp.get("pivot_score", 0)
        + 0.30 * vcp.get("score", 0)
        + 0.20 * rs_component
        + 0.15 * volume_score
    )
    return round(score, 1)


def to_legacy_vcp_data(vcp: Dict, price_data: pd.DataFrame) -> Dict:
    """Reshape ``analyze_vcp`` output into the dict the signal engine expects.

    Keeps the keys ``score_buy_signal`` and ``detect_breakout`` read
    (``is_vcp``, ``vcp_quality``, ``contraction_count``, ``pattern_details``,
    per-contraction ``peak_price``) and carries the new fields alongside them.
    """
    contractions = [
        {
            "number": index + 1,
            "peak_date": c.get("high_date"),
            "trough_date": c.get("low_date"),
            "peak_price": c.get("high_price"),
            "trough_price": c.get("low_price"),
            "drawdown_pct": c.get("depth_pct"),
            "duration_days": c.get("duration_days"),
        }
        for index, c in enumerate(vcp.get("contractions") or [])
    ]

    breakout_volume_ratio = 1.0
    if price_data is not None and "Volume" in price_data.columns and len(price_data) > 20:
        volume = price_data["Volume"]
        average = volume.iloc[-21:-1].mean()
        if average and average > 0:
            breakout_volume_ratio = float(volume.iloc[-1] / average)

    count = len(contractions)
    duration = vcp.get("pattern_duration_days") or 0
    if count >= 2:
        pattern_details = f"{count} contractions: " + " → ".join(
            f"{c['drawdown_pct']:.1f}%" for c in contractions
        )
    else:
        pattern_details = f"Only {count} contraction(s) detected (need 2+)"

    volume = vcp.get("volume") or {}
    quality_factors = [f"{count} contractions", f"pattern score {vcp.get('score', 0)}/100"]
    if volume.get("dry_up_ratio") is not None:
        quality_factors.append(f"volume dry-up ratio {volume['dry_up_ratio']:.2f}")
    if vcp.get("trade_status"):
        quality_factors.append(vcp["trade_status"])

    return {
        "is_vcp": bool(vcp.get("valid_vcp")),
        "vcp_quality": float(vcp.get("score") or 0),
        "contractions": contractions,
        "contraction_count": count,
        "base_length_weeks": round(duration / 5, 1),
        "breakout_volume_ratio": round(breakout_volume_ratio, 2),
        "pattern_details": pattern_details,
        "quality_factors": quality_factors,
        "pivot_price": vcp.get("pivot_price"),
        "distance_from_pivot_pct": vcp.get("distance_from_pivot_pct"),
        "trade_status": vcp.get("trade_status"),
        "stop_loss_price": vcp.get("stop_loss_price"),
        "source": "tradermonty vcp-screener calculators",
    }
