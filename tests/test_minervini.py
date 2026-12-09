"""Tests for the strict Trend Template and the VCP adapter."""

import numpy as np
import pandas as pd
import pytest

from src.screening.minervini import (
    CRITERIA_KEYS,
    MIN_BARS_FOR_TEMPLATE,
    TemplateThresholds,
    analyze_vcp,
    bars_from_frame,
    build_levels,
    check_trend_template,
    count_sma200_rising_months,
    evaluate_trend_template,
    rank_score,
    to_legacy_vcp_data,
    trigger_hint,
)
from src.screening.phase_indicators import (
    calculate_relative_strength,
    calculate_sma,
    classify_phase,
    validate_minervini_trend_template,
)
from src.screening.signal_engine import score_buy_signal

# A stock that satisfies every criterion with room to spare.
PASSING = dict(
    price=100.0,
    sma_50=95.0,
    sma_150=90.0,
    sma_200=85.0,
    sma_200_month_ago=83.0,
    high_52w=105.0,
    low_52w=60.0,
    rs_rating=85,
)


def frame_from_closes(closes, volume=1_000_000, spread=0.005, end="2026-12-04"):
    """Daily OHLCV frame with highs and lows a fixed fraction around the close."""
    closes = np.asarray(closes, dtype=float)
    index = pd.bdate_range(end=end, periods=len(closes))
    volumes = np.full(len(closes), volume) if np.isscalar(volume) else np.asarray(volume)
    return pd.DataFrame(
        {
            "Open": closes,
            "High": closes * (1 + spread),
            "Low": closes * (1 - spread),
            "Close": closes,
            "Volume": volumes,
        },
        index=index,
    )


def uptrend_frame(bars=320, start=40.0, end=100.0):
    return frame_from_closes(np.linspace(start, end, bars))


def vcp_closes():
    """A long advance, then three pullbacks of roughly 18%, 9% and 4%."""
    legs = [
        np.linspace(30, 100, 400),  # advance into the base
        np.linspace(100, 82, 13)[1:],  # T1: -18%
        np.linspace(82, 99, 13)[1:],
        np.linspace(99, 90, 9)[1:],  # T2: -9%
        np.linspace(90, 98.5, 9)[1:],
        np.linspace(98.5, 94.5, 7)[1:],  # T3: -4%
        np.linspace(94.5, 97.5, 6)[1:],  # recovery toward the pivot
    ]
    return np.concatenate(legs)


# --------------------------------------------------------------------------
# check_trend_template
# --------------------------------------------------------------------------


def test_all_eight_criteria_pass():
    result = check_trend_template(**PASSING)

    assert result["passed"] is True
    assert result["criteria_passed"] == 8
    assert result["criteria_total"] == 8
    assert result["failed"] == []
    assert list(result["criteria"]) == list(CRITERIA_KEYS)
    assert all(result["criteria"].values())


@pytest.mark.parametrize(
    "override, failed_key",
    [
        # c1 alone: price under the 200-day while every MA relationship holds
        # is impossible, so c1 is checked together with c5 below instead.
        (dict(sma_150=84.0), "c2_sma150_above_sma200"),
        (dict(sma_200_month_ago=85.0), "c3_sma200_rising_1_month"),
        (dict(low_52w=81.0), "c6_price_25pct_above_52w_low"),
        (dict(high_52w=140.0), "c7_price_within_25pct_of_52w_high"),
        (dict(rs_rating=69), "c8_rs_rating_70_plus"),
    ],
)
def test_one_failed_criterion_fails_the_template(override, failed_key):
    """Seven of eight is a fail. This is the behaviour the fork changed."""
    result = check_trend_template(**{**PASSING, **override})

    assert result["passed"] is False
    assert result["failed"] == [failed_key]
    assert result["criteria_passed"] == 7


def test_price_below_moving_averages_fails_c1_and_c5():
    result = check_trend_template(**{**PASSING, "price": 84.0})

    assert result["passed"] is False
    assert "c1_price_above_sma150_and_sma200" in result["failed"]
    assert "c5_price_above_sma50" in result["failed"]


def test_sma50_below_sma150_fails_c4():
    result = check_trend_template(**{**PASSING, "sma_50": 89.0})

    assert result["failed"] == ["c4_sma50_above_sma150_and_sma200"]


def test_price_between_sma50_and_sma150_fails_only_c5():
    result = check_trend_template(**{**PASSING, "price": 93.0})

    assert result["failed"] == ["c5_price_above_sma50"]


@pytest.mark.parametrize("rating, expected", [(None, False), (69, False), (70, True), (99, True)])
def test_rs_rating_boundary(rating, expected):
    result = check_trend_template(**{**PASSING, "rs_rating": rating})

    assert result["criteria"]["c8_rs_rating_70_plus"] is expected
    assert result["passed"] is expected


@pytest.mark.parametrize("rating", [float("nan"), -1, 100, "85", True])
def test_invalid_rs_rating_fails_criterion_8(rating):
    result = check_trend_template(**{**PASSING, "rs_rating": rating})

    assert result["passed"] is False
    assert result["values"]["rs_rating"] is None


def test_52_week_boundaries_are_inclusive():
    # Exactly 25% above the low and exactly 25% below the high both pass.
    at_low_boundary = check_trend_template(**{**PASSING, "low_52w": 80.0})
    at_high_boundary = check_trend_template(**{**PASSING, "high_52w": 100.0 / 0.75})

    assert at_low_boundary["criteria"]["c6_price_25pct_above_52w_low"] is True
    assert at_high_boundary["criteria"]["c7_price_within_25pct_of_52w_high"] is True


def test_missing_moving_average_fails_rather_than_passes():
    result = check_trend_template(**{**PASSING, "sma_200": float("nan")})

    assert result["passed"] is False
    assert "c1_price_above_sma150_and_sma200" in result["failed"]
    assert "c2_sma150_above_sma200" in result["failed"]
    assert "c3_sma200_rising_1_month" in result["failed"]


def test_thresholds_are_configurable():
    strict = TemplateThresholds(min_rs_rating=90, min_pct_above_52w_low=30.0)

    assert check_trend_template(**PASSING, thresholds=strict)["failed"] == ["c8_rs_rating_70_plus"]
    assert check_trend_template(**{**PASSING, "rs_rating": 95, "low_52w": 78.0}, thresholds=strict)[
        "failed"
    ] == ["c6_price_25pct_above_52w_low"]


# --------------------------------------------------------------------------
# evaluate_trend_template
# --------------------------------------------------------------------------


def test_uptrend_frame_passes_with_strong_rs():
    result = evaluate_trend_template(uptrend_frame(), rs_rating=90)

    assert result["passed"] is True
    assert result["error"] is None
    assert result["history_bars"] == 320
    assert result["sma200_rising_months"] == 5


def test_uptrend_frame_fails_without_rs_rating():
    result = evaluate_trend_template(uptrend_frame(), rs_rating=None)

    assert result["passed"] is False
    assert result["failed"] == ["c8_rs_rating_70_plus"]


def test_downtrend_frame_fails():
    result = evaluate_trend_template(uptrend_frame(start=100.0, end=40.0), rs_rating=95)

    assert result["passed"] is False
    assert result["criteria_passed"] <= 2


def test_insufficient_history_fails_with_error():
    result = evaluate_trend_template(uptrend_frame(bars=MIN_BARS_FOR_TEMPLATE - 1), rs_rating=95)

    assert result["passed"] is False
    assert "Insufficient price history" in result["error"]


def test_rows_without_prices_are_ignored():
    """A multi-ticker download pads late listings with NaN rows."""
    frame = uptrend_frame()
    padded = pd.concat(
        [pd.DataFrame(np.nan, index=pd.bdate_range(end="2025-08-01", periods=30), columns=frame.columns), frame]
    )

    assert evaluate_trend_template(padded, rs_rating=90)["history_bars"] == 320


def test_sma200_rising_months_counts_consecutive_months():
    rising = pd.Series(np.linspace(50, 100, 300))
    assert count_sma200_rising_months(rising) == 5

    # Higher than a month ago, but a month ago was still lower than two months ago.
    turned = pd.Series(np.concatenate([np.linspace(100, 50, 280), np.linspace(50, 52, 21)[1:]]))
    assert count_sma200_rising_months(turned) == 1

    assert count_sma200_rising_months(pd.Series(np.linspace(100, 50, 300))) == 0


# --------------------------------------------------------------------------
# analyze_vcp
# --------------------------------------------------------------------------


def test_detects_contracting_vcp_and_its_pivot():
    frame = frame_from_closes(vcp_closes())

    vcp = analyze_vcp(frame)

    assert vcp["error"] is None
    assert vcp["valid_vcp"] is True
    assert vcp["num_contractions"] == 3
    depths = [c["depth_pct"] for c in vcp["contractions"]]
    assert depths == sorted(depths, reverse=True), "each contraction should be tighter"
    assert depths[0] == pytest.approx(18.8, abs=1.0)
    assert depths[-1] == pytest.approx(5.0, abs=1.0)
    # Pivot is the high of the final contraction; price sits just beneath it.
    assert vcp["pivot_price"] == vcp["contractions"][-1]["high_price"]
    assert vcp["pivot_price"] == pytest.approx(98.5 * 1.005, abs=0.01)
    assert vcp["trigger_hint"] == "at_trigger"
    assert -2 <= vcp["distance_from_pivot_pct"] <= 0
    assert vcp["stop_loss_price"] == pytest.approx(vcp["last_contraction_low"] * 0.99, abs=0.01)


def test_contraction_dates_point_at_the_right_bars():
    """Guards the newest-first conversion the calculators depend on."""
    frame = frame_from_closes(vcp_closes())

    vcp = analyze_vcp(frame)

    for contraction in vcp["contractions"]:
        high_bar = frame.loc[contraction["high_date"]]
        low_bar = frame.loc[contraction["low_date"]]
        assert high_bar["High"] == pytest.approx(contraction["high_price"], abs=0.01)
        assert low_bar["Low"] == pytest.approx(contraction["low_price"], abs=0.01)
        assert contraction["high_date"] < contraction["low_date"]


def test_steady_uptrend_is_not_a_vcp():
    vcp = analyze_vcp(uptrend_frame())

    assert vcp["valid_vcp"] is False


def test_short_history_reports_error():
    vcp = analyze_vcp(uptrend_frame(bars=20))

    assert vcp["valid_vcp"] is False
    assert "Insufficient data" in vcp["error"]
    assert vcp["trigger_hint"] == "no_pivot"


def test_breakout_on_volume_is_confirmed():
    closes = np.append(vcp_closes(), 101.0)  # close through the 98.99 pivot
    volume = np.full(len(closes), 1_000_000)
    volume[-1] = 3_000_000
    vcp = analyze_vcp(frame_from_closes(closes, volume=volume))

    assert vcp["distance_from_pivot_pct"] > 0
    assert vcp["trigger_hint"] == "triggered"
    assert vcp["volume"]["breakout_volume_detected"] is True
    assert vcp["trade_status"] == "BREAKOUT CONFIRMED"


def test_bars_are_newest_first_with_plain_types():
    frame = uptrend_frame(bars=40)

    bars = bars_from_frame(frame)

    assert bars[0]["date"] == "2026-12-04"
    assert bars[0]["close"] == pytest.approx(100.0)
    assert type(bars[0]["close"]) is float
    assert type(bars[0]["volume"]) is int
    assert [b["date"] for b in bars] == sorted((b["date"] for b in bars), reverse=True)


# --------------------------------------------------------------------------
# levels, trigger hints, ranking
# --------------------------------------------------------------------------


def test_levels_use_structural_stop_when_inside_risk_cap():
    levels = build_levels(pivot_price=100.0, last_contraction_low=97.0, structural_stop=96.03)

    assert levels["entry"] == 100.0
    assert levels["stop"] == 96.03
    assert levels["risk_pct"] == pytest.approx(3.97)
    assert levels["structure_wider_than_max_risk"] is False
    assert levels["target"] == 120.0
    assert levels["support"] == 97.0


def test_levels_cap_stop_at_five_percent_and_flag_it():
    levels = build_levels(pivot_price=100.0, last_contraction_low=88.0, structural_stop=87.12)

    assert levels["stop"] == 95.0
    assert levels["risk_pct"] == 5.0
    assert levels["structural_stop"] == 87.12
    assert levels["structural_risk_pct"] == pytest.approx(12.88)
    assert levels["structure_wider_than_max_risk"] is True


def test_levels_without_contraction_fall_back_to_sma50_support():
    levels = build_levels(pivot_price=50.0, last_contraction_low=None, structural_stop=None, sma_50=46.0)

    assert levels["stop"] == 47.5
    assert levels["support"] == 46.0
    assert levels["support_basis"] == "50-day SMA"


def test_levels_need_a_pivot():
    assert build_levels(None, 10.0, 9.9) is None


@pytest.mark.parametrize(
    "distance, status, expected",
    [
        (7.0, "EXTENDED - High chase risk", "extended"),
        (5.0, "EXTENDED - Moderate chase risk", "triggered"),
        (0.4, "ABOVE PIVOT (within 3%)", "triggered"),
        (0.0, "AT PIVOT (within 2%)", "at_trigger"),
        (-2.0, "AT PIVOT (within 2%)", "at_trigger"),
        (-2.1, "NEAR PIVOT (2-5% below)", "near_trigger"),
        (-5.0, "NEAR PIVOT (2-5% below)", "near_trigger"),
        (-9.0, "DEVELOPING (8-10% below)", "watching"),
        (-3.0, "BELOW STOP LEVEL", "invalidated"),
        (None, "NO PIVOT", "no_pivot"),
    ],
)
def test_trigger_hint_buckets(distance, status, expected):
    assert trigger_hint(distance, status) == expected


def test_rank_score_rewards_pivot_proximity_pattern_and_rs():
    tight = {"pivot_score": 90, "score": 90, "volume": {"score": 75}}
    loose = {"pivot_score": 30, "score": 30, "volume": {"score": 20}}

    assert rank_score(tight, 95) > rank_score(loose, 95)
    assert rank_score(tight, 95) > rank_score(tight, 70)
    assert 0 <= rank_score(loose, None) <= 100


# --------------------------------------------------------------------------
# legacy signal path
# --------------------------------------------------------------------------


def test_legacy_vcp_shape_keeps_signal_engine_keys():
    frame = frame_from_closes(vcp_closes())

    legacy = to_legacy_vcp_data(analyze_vcp(frame), frame)

    assert legacy["is_vcp"] is True
    assert legacy["contraction_count"] == 3
    assert legacy["contractions"][-1]["peak_price"] == legacy["pivot_price"]
    assert legacy["pattern_details"].startswith("3 contractions: ")
    assert {"vcp_quality", "base_length_weeks", "breakout_volume_ratio", "quality_factors"} <= set(legacy)


def _phase_two_inputs():
    frame = uptrend_frame()
    price = float(frame["Close"].iloc[-1])
    phase_info = classify_phase(frame, price)
    return frame, price, phase_info


def test_legacy_validator_requires_all_eight():
    frame, price, phase_info = _phase_two_inputs()
    sma_200 = calculate_sma(frame["Close"], 200)

    with_rs = validate_minervini_trend_template(price, phase_info, sma_200, rs_rating=88)
    without_rs = validate_minervini_trend_template(price, phase_info, sma_200)
    weak_rs = validate_minervini_trend_template(price, phase_info, sma_200, rs_rating=55)

    assert phase_info["phase"] == 2
    assert with_rs["passes_template"] is True
    assert with_rs["criteria_passed"] == 8
    # Phase 2 alone used to stand in for RS; it no longer does.
    assert without_rs["passes_template"] is False
    assert without_rs["criteria_passed"] == 7
    assert without_rs["failed_criteria"] == ["c8_rs_rating_70_plus"]
    assert weak_rs["passes_template"] is False


def test_buy_signal_needs_an_rs_rating():
    frame, price, phase_info = _phase_two_inputs()
    spy = frame_from_closes(np.linspace(400, 440, len(frame)))
    rs_series = calculate_relative_strength(frame["Close"], spy["Close"])

    unrated = score_buy_signal("TEST", frame, price, phase_info, rs_series)
    weak = score_buy_signal("TEST", frame, price, phase_info, rs_series, rs_rating=40)
    strong = score_buy_signal("TEST", frame, price, phase_info, rs_series, rs_rating=92)

    assert unrated["is_buy"] is False
    assert "7/8" in unrated["reason"]
    assert weak["is_buy"] is False
    assert "Fails Minervini Trend Template" not in strong.get("reason", "")
    assert strong["details"]["rs_rating"] == 92
