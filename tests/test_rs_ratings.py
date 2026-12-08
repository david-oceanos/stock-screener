"""Tests for the rs-log RS ratings loader. No network access."""

import os
import time
from datetime import datetime, timezone

import pytest

from src.data import rs_ratings
from src.data.rs_ratings import RSDataError, RSRatings, load_rs_ratings, parse_rs_csv

HEADER = (
    "Rank,Ticker,Sector,Industry,Exchange,Relative Strength,Percentile,"
    "1M_RS_Percentile,3M_RS_Percentile,6M_RS_Percentile,Price,MarketCap,Float,"
    "ShortFloatPct,PctFrom52WkHigh,AvgVol10,AvgVol30,AvgVol50,RevenueGrowth"
)


def make_csv(rows=1200, extra_lines=()):
    """A rs_stocks.csv with ``rows`` synthetic tickers spread over 0-99."""
    lines = [HEADER]
    for i in range(rows):
        percentile = 99 - (i * 100 // rows)
        lines.append(
            f"{i + 1},T{i:04d},Technology,Software,NASDAQ,{200 - i * 0.1:.2f},{percentile},"
            f"{max(percentile - 3, 0)},{max(percentile - 6, 0)},{max(percentile - 9, 0)},"
            f"50.0,1000000000.0,50000000.0,0.02,-5.0,900000,950000,1000000,0.25"
        )
    lines.extend(extra_lines)
    return "\n".join(lines) + "\n"


def test_parse_reads_ratings_and_metadata():
    records, dropped = parse_rs_csv(make_csv())

    assert len(records) == 1200
    assert dropped == 0
    top = records["T0000"]
    assert top["rs_rating"] == 99
    assert top["rs_rating_1m_ago"] == 96
    assert top["rs_rating_6m_ago"] == 90
    assert top["rs_rank"] == 1
    assert top["exchange"] == "NASDAQ"
    assert top["industry"] == "Software"
    assert top["avg_volume_50d"] == 1_000_000
    assert records["T1199"]["rs_rating"] == 0


def test_parse_drops_non_us_venues():
    foreign = "9999,LSEX,Technology,Software,LSE,150.0,95,90,85,80,10,1,1,0,0,1,1,1,0.1"
    records, dropped = parse_rs_csv(make_csv(extra_lines=[foreign]))

    assert "LSEX" not in records
    assert dropped == 1


def test_parse_tolerates_blank_optional_fields():
    blank = "9999,BLNK,Healthcare,Biotechnology,NYSE,150.0,88,,,,,,,,,,,,"
    records, _ = parse_rs_csv(make_csv(extra_lines=[blank]))

    assert records["BLNK"]["rs_rating"] == 88
    assert records["BLNK"]["rs_rating_1m_ago"] is None
    assert records["BLNK"]["price"] is None


def test_parse_rejects_missing_columns():
    with pytest.raises(RSDataError, match="missing columns: Percentile"):
        parse_rs_csv("Rank,Ticker,Exchange\n1,AAA,NYSE\n")


def test_parse_rejects_partial_file():
    with pytest.raises(RSDataError, match="refusing a partial file"):
        parse_rs_csv(make_csv(rows=50))


def test_parse_rejects_out_of_range_percentile():
    bad = "9999,BADD,Technology,Software,NYSE,150.0,140,90,85,80,10,1,1,0,0,1,1,1,0.1"
    with pytest.raises(RSDataError, match="outside 0-99"):
        parse_rs_csv(make_csv(extra_lines=[bad]))


def test_ratings_lookup_and_age():
    records, _ = parse_rs_csv(make_csv())
    ratings = RSRatings(
        records=records,
        source_url="x",
        fetched_at=datetime(2026, 12, 8, tzinfo=timezone.utc),
        as_of="2026-12-05",
    )

    assert ratings.rating("T0000") == 99
    assert ratings.rating("NOPE") is None
    assert "T0000" in ratings and "NOPE" not in ratings
    assert len(ratings.tickers_at_or_above(70)) == 360  # top 30% of 1,200
    assert ratings.age_days(datetime(2026, 12, 8, 14, tzinfo=timezone.utc)) == 3
    assert ratings.provenance()["provider"] == "Fred6725/rs-log"


def test_age_unknown_without_publish_date():
    ratings = RSRatings(records={}, source_url="x", fetched_at=datetime.now(timezone.utc))

    assert ratings.age_days() is None


class FakeResponse:
    def __init__(self, text):
        self.text = text


def test_load_downloads_caches_and_records_publish_date(tmp_path, monkeypatch):
    cache = tmp_path / "rs_stocks.csv"
    monkeypatch.setattr(rs_ratings, "_http_get", lambda url, timeout, retries: FakeResponse(make_csv()))
    monkeypatch.setattr(
        rs_ratings, "fetch_publish_info", lambda: ("2026-12-08", "2026-12-08T08:27:52Z")
    )

    ratings = load_rs_ratings(cache_path=str(cache))

    assert len(ratings) == 1200
    assert ratings.as_of == "2026-12-08"
    assert ratings.from_cache is False
    assert ratings.warnings == []
    assert cache.exists()


def test_load_warns_when_publish_date_unknown(tmp_path, monkeypatch):
    monkeypatch.setattr(rs_ratings, "_http_get", lambda url, timeout, retries: FakeResponse(make_csv()))
    monkeypatch.setattr(rs_ratings, "fetch_publish_info", lambda: (None, None))

    ratings = load_rs_ratings(cache_path=str(tmp_path / "rs.csv"))

    assert ratings.as_of is None
    assert any("Publish date unknown" in w for w in ratings.warnings)


def _failing_get(url, timeout, retries):
    raise RSDataError("GET failed: network down")


def test_load_falls_back_to_recent_cache(tmp_path, monkeypatch):
    cache = tmp_path / "rs_stocks.csv"
    cache.write_text(make_csv())
    monkeypatch.setattr(rs_ratings, "_http_get", _failing_get)

    ratings = load_rs_ratings(cache_path=str(cache))

    assert ratings.from_cache is True
    assert len(ratings) == 1200
    assert any("used cached copy" in w for w in ratings.warnings)


def test_load_refuses_stale_cache(tmp_path, monkeypatch):
    cache = tmp_path / "rs_stocks.csv"
    cache.write_text(make_csv())
    ten_days_ago = time.time() - 10 * 86400
    os.utime(cache, (ten_days_ago, ten_days_ago))
    monkeypatch.setattr(rs_ratings, "_http_get", _failing_get)

    with pytest.raises(RSDataError, match="days old"):
        load_rs_ratings(cache_path=str(cache), max_cache_age_days=4)


def test_load_raises_without_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(rs_ratings, "_http_get", _failing_get)

    with pytest.raises(RSDataError, match="network down"):
        load_rs_ratings(cache_path=str(tmp_path / "missing.csv"))


def test_partial_download_does_not_overwrite_good_cache(tmp_path, monkeypatch):
    cache = tmp_path / "rs_stocks.csv"
    good = make_csv()
    cache.write_text(good)
    monkeypatch.setattr(
        rs_ratings, "_http_get", lambda url, timeout, retries: FakeResponse(make_csv(rows=10))
    )

    ratings = load_rs_ratings(cache_path=str(cache))

    assert ratings.from_cache is True
    assert cache.read_text() == good
