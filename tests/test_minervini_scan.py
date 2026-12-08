"""Tests for the Minervini JSON scan. Prices are synthetic; no network access."""

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from src.data.bulk_price_fetcher import drop_incomplete_session, fetch_bulk_history
from src.data.rs_ratings import RSRatings
from src.screening.minervini_scan import (
    INDEX_SYMBOLS,
    ScanConfig,
    ScanError,
    check_index,
    evaluate_ticker,
    build_summary,
    format_summary,
    market_check,
    render_report,
    run_scan,
    select_universe,
    write_report,
)
from tests.test_minervini import frame_from_closes, uptrend_frame, vcp_closes

# Sunday 6 Dec 2026, 12:00 UTC: markets shut, Friday 4 Dec is the last bar.
NOW = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)
ALL_INDEX_SYMBOLS = [s for symbols in INDEX_SYMBOLS.values() for s in symbols]


def rs_record(rating, price=100.0, volume=1_000_000, exchange="NASDAQ"):
    return {
        "rs_rating": rating,
        "rs_rating_1m_ago": rating,
        "rs_rating_3m_ago": rating,
        "rs_rating_6m_ago": rating,
        "rs_rank": 100 - rating,
        "rs_raw": 100.0,
        "exchange": exchange,
        "sector": "Technology",
        "industry": "Software",
        "price": price,
        "market_cap": 5e9,
        "float_shares": 5e7,
        "avg_volume_50d": volume,
        "revenue_growth": 0.3,
    }


def make_rs(ratings, as_of="2026-12-05", **kwargs):
    return RSRatings(
        records={t: (r if isinstance(r, dict) else rs_record(r)) for t, r in ratings.items()},
        source_url="https://example.test/rs_stocks.csv",
        fetched_at=NOW,
        as_of=as_of,
        commit_date=f"{as_of}T05:00:00Z" if as_of else None,
        **kwargs,
    )


def downtrend_frame():
    return uptrend_frame(start=100.0, end=40.0)


def fake_fetcher(frames):
    calls = []

    def fetch(tickers, **kwargs):
        calls.append(list(tickers))
        found = {t: frames[t] for t in tickers if t in frames}
        missing = {t: "No price data returned" for t in tickers if t not in frames}
        return found, missing

    fetch.calls = calls
    return fetch


def index_frames(trend="up"):
    frame = uptrend_frame() if trend == "up" else downtrend_frame()
    return {symbol: frame for symbol in ALL_INDEX_SYMBOLS}


# --------------------------------------------------------------------------
# select_universe
# --------------------------------------------------------------------------


def test_universe_prices_only_listed_stocks_at_or_above_rs_minimum():
    rs = make_rs({"LEAD": 95, "OKAY": 70, "WEAK": 69, "UNLS": 99})

    to_fetch, stats = select_universe(rs, {"LEAD", "OKAY", "WEAK", "NORS"}, ScanConfig())

    assert to_fetch == ["LEAD", "OKAY"]
    assert stats["listed"] == 4
    assert stats["with_rs_rating"] == 3
    assert stats["without_rs_rating"] == 1  # NORS is listed but unrated
    assert stats["below_rs_minimum_not_priced"] == 1
    assert stats["priced"] == 2


def test_universe_falls_back_to_rs_tickers_without_listing_directory():
    rs = make_rs({"LEAD": 95, "WEAK": 10})

    to_fetch, stats = select_universe(rs, None, ScanConfig())

    assert to_fetch == ["LEAD"]
    assert stats["source"] == "rs-log tickers only"


def test_universe_skips_clearly_illiquid_snapshots():
    rs = make_rs(
        {
            "PENNY": rs_record(90, price=1.0),
            "THIN": rs_record(90, volume=50_000),
            "EDGE": rs_record(90, price=4.5, volume=200_000),  # within the slack: still priced
        }
    )

    to_fetch, stats = select_universe(rs, None, ScanConfig())

    assert to_fetch == ["EDGE"]
    assert stats["illiquid_on_rs_snapshot_not_priced"] == 2


def test_universe_without_prefilter_prices_everything_rated():
    rs = make_rs({"LEAD": 95, "WEAK": 10})

    to_fetch, _ = select_universe(rs, None, ScanConfig(rs_prefilter=False))

    assert to_fetch == ["LEAD", "WEAK"]


def test_universe_explicit_tickers_and_cap():
    rs = make_rs({"AAA": 90, "BBB": 90, "CCC": 90})

    named, stats = select_universe(rs, None, ScanConfig(only_tickers=["bbb", "ZZZ", "BBB"]))
    capped, _ = select_universe(rs, None, ScanConfig(max_tickers=2))

    # Named stocks are always priced, rated or not, so each gets a verdict.
    assert named == ["BBB", "ZZZ"]
    assert stats["with_rs_rating"] == 1
    assert stats["without_rs_rating"] == 1
    assert stats["priced"] == 2
    assert capped == ["AAA", "BBB"]


def test_named_tickers_skip_the_rs_prefilter():
    rs = make_rs({"LEAD": 95, "WEAK": 10})

    named, _ = select_universe(rs, None, ScanConfig(only_tickers=["WEAK", "LEAD"]))

    assert named == ["WEAK", "LEAD"]


# --------------------------------------------------------------------------
# evaluate_ticker
# --------------------------------------------------------------------------


def test_candidate_carries_template_vcp_and_levels():
    result = evaluate_ticker("VCPX", frame_from_closes(vcp_closes()), rs_record(92), ScanConfig())

    assert result["outcome"] == "candidate"
    candidate = result["candidate"]
    assert candidate["trend_template"]["criteria_passed"] == 8
    assert all(candidate["trend_template"]["criteria"].values())
    assert candidate["rs"]["rating"] == 92
    assert candidate["setup"] == "vcp"
    assert candidate["trigger_hint"] == "at_trigger"
    assert candidate["levels"]["entry"] == candidate["vcp"]["pivot_price"]
    assert candidate["levels"]["risk_pct"] <= 5.0
    assert candidate["price_date"] == "2026-12-04"


@pytest.mark.parametrize(
    "frame, record, config, outcome",
    [
        (uptrend_frame(bars=150), rs_record(90), ScanConfig(), "insufficient_history"),
        (uptrend_frame(start=1.0, end=3.0), rs_record(90), ScanConfig(), "below_min_price"),
        (frame_from_closes(np.linspace(40, 100, 320), volume=10_000), rs_record(90), ScanConfig(), "below_min_volume"),
        (downtrend_frame(), rs_record(90), ScanConfig(), "failed_template"),
        (uptrend_frame(), rs_record(60), ScanConfig(), "failed_template"),
        (uptrend_frame(), None, ScanConfig(), "failed_template"),
    ],
)
def test_non_candidates_report_where_they_stopped(frame, record, config, outcome):
    assert evaluate_ticker("X", frame, record, config)["outcome"] == outcome


def test_weak_rs_is_the_only_failure_for_an_otherwise_perfect_chart():
    result = evaluate_ticker("X", uptrend_frame(), rs_record(69), ScanConfig())

    assert result["failed"] == ["c8_rs_rating_70_plus"]
    assert result["criteria_passed"] == 7


# --------------------------------------------------------------------------
# market check
# --------------------------------------------------------------------------


def test_index_in_uptrend_passes():
    result = check_index(uptrend_frame())

    assert result["pass"] is True
    assert result["price_above_sma50"] and result["sma50_above_sma150"]
    assert result["sma200_rising_1_month"] is True


def test_index_in_downtrend_fails():
    assert check_index(downtrend_frame())["pass"] is False


def test_market_passes_only_when_every_index_passes():
    frames = index_frames("up")
    assert market_check(frames)["m_criterion_pass"] is True

    frames["IWM"] = downtrend_frame()
    mixed = market_check(frames)
    assert mixed["m_criterion_pass"] is False
    assert mixed["indexes_passing"] == 2


def test_market_unknown_when_an_index_is_missing():
    frames = index_frames("up")
    del frames["QQQ"]

    result = market_check(frames)

    assert result["m_criterion_pass"] is None
    assert result["indexes"]["QQQ"] is None


def test_spx_falls_back_to_spy():
    frames = index_frames("up")
    del frames["^GSPC"]

    assert market_check(frames)["indexes"]["SPX"]["symbol"] == "SPY"


# --------------------------------------------------------------------------
# run_scan
# --------------------------------------------------------------------------


def scan_inputs():
    rs = make_rs({"VCPX": 92, "TREND": 88, "DOWN": 80, "WEAK": 40, "GONE": 85})
    frames = {
        **index_frames("up"),
        "VCPX": frame_from_closes(vcp_closes()),
        "TREND": uptrend_frame(),
        "DOWN": downtrend_frame(),
        "WEAK": uptrend_frame(),
    }
    return rs, frames


def test_scan_reports_only_stocks_passing_all_eight():
    rs, frames = scan_inputs()
    fetcher = fake_fetcher(frames)
    config = ScanConfig(max_price_failure_rate=0.9)

    report = run_scan(config, rs, {"VCPX", "TREND", "DOWN", "WEAK", "GONE"}, now=NOW, price_fetcher=fetcher)

    assert report["schema_version"] == "1.0"
    assert report["market"] == "US"
    assert report["generated_at"] == "2026-12-06T12:00:00Z"
    assert report["price_date"] == "2026-12-04"
    assert [c["ticker"] for c in report["candidates"]] == ["VCPX", "TREND"]
    assert all(c["trend_template"]["criteria_passed"] == 8 for c in report["candidates"])
    # WEAK has RS 40: never priced, never a candidate.
    assert "WEAK" not in fetcher.calls[0]
    assert report["universe"]["below_rs_minimum_not_priced"] == 1
    assert report["universe"]["price_data_missing"] == 1
    assert report["universe"]["failed_trend_template"] == 1
    assert report["universe"]["passed_trend_template"] == 2
    assert report["market_check"]["m_criterion_pass"] is True
    assert report["summary"]["valid_vcp"] == 1
    assert [row["ticker"] for row in report["summary"]["vcp_setups"]] == ["VCPX"]
    assert report["criteria"]["criteria_required"] == 8
    assert report["sources"]["rs_ratings"]["as_of"] == "2026-12-05"
    json.dumps(report, allow_nan=False)  # plain JSON types throughout


def test_scan_counts_failures_by_criterion():
    rs = make_rs({"SEVEN": 80, "DOWN": 80, "GOOD": 90})
    # RS drops to 60 only at evaluation time, so the stock is priced and then
    # fails criterion 8 alone.
    rs.records["SEVEN"]["rs_rating"] = 60
    frames = {**index_frames("up"), "SEVEN": uptrend_frame(), "DOWN": downtrend_frame(), "GOOD": uptrend_frame()}

    report = run_scan(ScanConfig(rs_prefilter=False), rs, None, now=NOW, price_fetcher=fake_fetcher(frames))

    failures = report["trend_template_failures"]
    assert failures["failed_exactly_one"]["c8_rs_rating_70_plus"] == 1
    assert failures["by_criterion"]["c5_price_above_sma50"] == 1
    assert [c["ticker"] for c in report["candidates"]] == ["GOOD"]


def test_scan_flags_failing_market_without_hiding_candidates():
    rs, frames = scan_inputs()
    frames.update(index_frames("down"))

    report = run_scan(ScanConfig(max_price_failure_rate=0.9), rs, None, now=NOW, price_fetcher=fake_fetcher(frames))

    assert report["market_check"]["m_criterion_pass"] is False
    assert len(report["candidates"]) == 2


def test_scan_is_degraded_with_stale_rs():
    rs, frames = scan_inputs()
    rs.as_of = "2026-11-30"

    report = run_scan(ScanConfig(max_price_failure_rate=0.9), rs, None, now=NOW, price_fetcher=fake_fetcher(frames))

    assert report["status"] == "degraded"
    assert any("RS ratings are 6 days old" in w for w in report["warnings"])
    assert any("Price data missing" in w for w in report["warnings"])


def test_scan_ok_when_nothing_is_wrong():
    rs = make_rs({"VCPX": 92, "TREND": 88})
    frames = {**index_frames("up"), "VCPX": frame_from_closes(vcp_closes()), "TREND": uptrend_frame()}

    report = run_scan(ScanConfig(), rs, {"VCPX", "TREND"}, now=NOW, price_fetcher=fake_fetcher(frames))

    assert report["status"] == "ok"
    assert report["warnings"] == []


def test_scan_aborts_when_most_prices_fail():
    rs = make_rs({"A": 90, "B": 90, "C": 90})
    frames = {**index_frames("up"), "A": uptrend_frame()}

    with pytest.raises(ScanError, match="Price download failed for 2/3"):
        run_scan(ScanConfig(), rs, None, now=NOW, price_fetcher=fake_fetcher(frames))


def test_scan_aborts_with_nothing_to_scan():
    with pytest.raises(ScanError, match="No tickers to scan"):
        run_scan(ScanConfig(), make_rs({"WEAK": 10}), None, now=NOW, price_fetcher=fake_fetcher({}))


def test_scan_excludes_a_session_still_in_progress():
    rs = make_rs({"TREND": 88})
    frames = {**index_frames("up"), "TREND": uptrend_frame()}
    # Friday 4 Dec 2026 at 15:00 UTC is 10:00 in New York: mid-session.
    mid_session = datetime(2026, 12, 4, 15, 0, tzinfo=timezone.utc)

    report = run_scan(ScanConfig(), rs, None, now=mid_session, price_fetcher=fake_fetcher(frames))

    assert report["price_date"] == "2026-12-03"
    assert report["sources"]["prices"]["partial_session_excluded"] is True
    assert any("partial bar was excluded" in w for w in report["warnings"])


# --------------------------------------------------------------------------
# report file
# --------------------------------------------------------------------------


def test_report_round_trips_with_one_candidate_per_line(tmp_path):
    rs, frames = scan_inputs()
    report = run_scan(ScanConfig(max_price_failure_rate=0.9), rs, None, now=NOW, price_fetcher=fake_fetcher(frames))

    path = write_report(report, str(tmp_path))
    text = path.read_text()

    assert path.name == "latest.json"
    assert json.loads(text) == report
    candidate_lines = [line for line in text.splitlines() if line.startswith('  {"ticker":')]
    assert len(candidate_lines) == len(report["candidates"]) == 2
    assert sorted(p.name for p in tmp_path.iterdir()) == ["latest.json", "summary.json"], "no temp files left behind"


def test_report_with_no_candidates_is_valid_json():
    report = {"schema_version": "1.0", "summary": {"candidates": 0}, "candidates": []}

    assert json.loads(render_report(report)) == report


def test_failed_write_leaves_previous_report_intact(tmp_path):
    good = {"schema_version": "1.0", "candidates": []}
    path = write_report(good, str(tmp_path))

    with pytest.raises(ValueError):
        write_report({"schema_version": "1.0", "bad": float("nan"), "candidates": []}, str(tmp_path))

    assert json.loads(path.read_text()) == good


def test_summary_text_mentions_the_essentials():
    rs, frames = scan_inputs()
    report = run_scan(ScanConfig(max_price_failure_rate=0.9), rs, None, now=NOW, price_fetcher=fake_fetcher(frames))

    text = format_summary(report)

    assert "Market direction: PASS" in text
    assert "2 passed 8/8" in text
    assert "VCPX" in text
    assert "published 2026-12-05 (1d old)" in text


# --------------------------------------------------------------------------
# bulk price fetcher
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "now, dropped",
    [
        (datetime(2026, 12, 4, 15, 0, tzinfo=timezone.utc), True),  # 10:00 ET, session open
        (datetime(2026, 12, 4, 21, 0, tzinfo=timezone.utc), False),  # 16:00 ET... still inside buffer
        (datetime(2026, 12, 4, 21, 30, tzinfo=timezone.utc), False),  # 16:30 ET, bar is final
        (datetime(2026, 12, 5, 13, 0, tzinfo=timezone.utc), False),  # next morning
    ],
)
def test_drop_incomplete_session(now, dropped):
    frame = uptrend_frame(bars=30)  # last bar Friday 4 Dec 2026

    result, was_dropped = drop_incomplete_session(frame, now)

    # 21:00 UTC is 16:00 ET, before the 16:15 cut-off, so that bar is dropped too.
    expected = dropped or now == datetime(2026, 12, 4, 21, 0, tzinfo=timezone.utc)
    assert was_dropped is expected
    assert len(result) == (29 if expected else 30)


def multi_ticker_download(frames):
    """Mimic yfinance's group_by='ticker' frame for the tickers it has data for."""

    def download(tickers, period, threads):
        available = {t: frames[t] for t in tickers if t in frames}
        if not available:
            return pd.DataFrame()
        return pd.concat(available, axis=1)

    return download


def test_bulk_fetch_retries_missing_tickers_then_reports_failures():
    frame = uptrend_frame(bars=30)
    attempts = []

    def flaky(tickers, period, threads):
        attempts.append((list(tickers), threads))
        # BBB only arrives on the retry; CCC never does.
        have = {"AAA": frame} if len(attempts) == 1 else {"BBB": frame}
        return multi_ticker_download(have)(tickers, period, threads)

    frames, failures = fetch_bulk_history(
        ["AAA", "BBB", "CCC", "AAA"], downloader=flaky, sleep=lambda seconds: None, max_retries=2
    )

    assert set(frames) == {"AAA", "BBB"}
    assert failures == {"CCC": "No price data returned"}
    assert attempts[0] == (["AAA", "BBB", "CCC"], True)  # de-duplicated, threaded first pass
    assert attempts[1] == (["BBB", "CCC"], False)  # retry is single-threaded
    assert attempts[2] == (["CCC"], False)
    assert list(frames["AAA"].columns) == ["Open", "High", "Low", "Close", "Volume"]


def test_bulk_fetch_survives_a_download_exception():
    def broken(tickers, period, threads):
        raise RuntimeError("rate limited")

    frames, failures = fetch_bulk_history(["AAA"], downloader=broken, sleep=lambda s: None, max_retries=1)

    assert frames == {}
    assert failures == {"AAA": "No price data returned"}


def test_summary_file_is_report_without_candidates(tmp_path):
    rs, frames = scan_inputs()
    report = run_scan(ScanConfig(max_price_failure_rate=0.9), rs, None, now=NOW, price_fetcher=fake_fetcher(frames))
    write_report(report, str(tmp_path))

    summary = json.loads((tmp_path / "summary.json").read_text())
    full = json.loads((tmp_path / "latest.json").read_text())

    assert "candidates" not in summary
    assert summary["full_report"] == "latest.json"
    assert summary["candidate_tickers"] == sorted(c["ticker"] for c in full["candidates"])
    assert len(summary["candidate_tickers"]) == 2
    for key in ("schema_version", "generated_at", "price_date", "status", "market_check", "summary", "sources"):
        assert summary[key] == full[key]


def test_summary_is_small_and_lists_every_candidate():
    candidates = [{"ticker": t} for t in ("ZZZ", "AAA", "MMM")]
    summary = build_summary({"schema_version": "1.0", "candidates": candidates})

    assert summary["candidate_tickers"] == ["AAA", "MMM", "ZZZ"]
    assert "candidates" not in summary


def test_failed_write_leaves_both_previous_files(tmp_path):
    rs, frames = scan_inputs()
    good = run_scan(ScanConfig(max_price_failure_rate=0.9), rs, None, now=NOW, price_fetcher=fake_fetcher(frames))
    write_report(good, str(tmp_path))
    before = {name: (tmp_path / name).read_text() for name in ("latest.json", "summary.json")}

    with pytest.raises(ValueError):
        write_report({"schema_version": "1.0", "bad": float("nan"), "candidates": []}, str(tmp_path))

    after = {name: (tmp_path / name).read_text() for name in ("latest.json", "summary.json")}
    assert after == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["latest.json", "summary.json"]


def test_scope_marks_full_and_partial_runs():
    assert ScanConfig().scope == "full"
    assert ScanConfig(max_tickers=50).scope == "sample"
    assert ScanConfig(only_tickers=["AAA"]).scope == "tickers"


def test_full_scan_has_scope_full_and_no_ticker_checks():
    rs, frames = scan_inputs()
    report = run_scan(ScanConfig(max_price_failure_rate=0.9), rs, None, now=NOW, price_fetcher=fake_fetcher(frames))

    assert report["scope"] == "full"
    assert "ticker_checks" not in report


def test_named_ticker_run_explains_every_stock():
    rs, frames = scan_inputs()
    config = ScanConfig(only_tickers=["VCPX", "DOWN", "WEAK", "GONE", "NORS"])
    frames = {**frames, "NORS": uptrend_frame()}

    report = run_scan(config, rs, None, now=NOW, price_fetcher=fake_fetcher(frames))
    checks = {c["ticker"]: c for c in report["ticker_checks"]}

    assert report["scope"] == "tickers"
    assert list(checks) == ["VCPX", "DOWN", "WEAK", "GONE", "NORS"]
    assert [c["ticker"] for c in report["candidates"]] == ["VCPX"]

    assert checks["VCPX"]["passed"] is True
    assert checks["VCPX"]["failed_criteria"] == []
    assert checks["VCPX"]["criteria_passed"] == 8

    assert checks["DOWN"]["passed"] is False
    assert checks["DOWN"]["outcome"] == "failed_template"
    assert "c5_price_above_sma50" in checks["DOWN"]["failed_criteria"]
    assert checks["DOWN"]["values"]["sma_50"] is not None

    # A perfect chart with a weak rating fails on criterion 8 alone.
    assert checks["WEAK"]["failed_criteria"] == ["c8_rs_rating_70_plus"]
    assert checks["WEAK"]["rs_rating"] == 40

    # No rating at all also fails criterion 8.
    assert checks["NORS"]["failed_criteria"] == ["c8_rs_rating_70_plus"]
    assert checks["NORS"]["rs_rating"] is None

    # No price data is reported, not fatal, on a named-ticker run.
    assert checks["GONE"] == {"ticker": "GONE", "outcome": "no_price_data", "passed": False}


def test_named_ticker_run_survives_every_download_failing():
    rs, _ = scan_inputs()
    config = ScanConfig(only_tickers=["GONE"])

    report = run_scan(config, rs, None, now=NOW, price_fetcher=fake_fetcher(index_frames("up")))

    assert report["candidates"] == []
    assert report["ticker_checks"][0]["outcome"] == "no_price_data"


def test_summary_carries_scope_and_ticker_checks(tmp_path):
    rs, frames = scan_inputs()
    report = run_scan(ScanConfig(only_tickers=["VCPX", "DOWN"]), rs, None, now=NOW, price_fetcher=fake_fetcher(frames))

    summary = build_summary(report)

    assert summary["scope"] == "tickers"
    assert [c["ticker"] for c in summary["ticker_checks"]] == ["VCPX", "DOWN"]
