"""IBD-style RS ratings from Fred6725/rs-log.

rs-log publishes a daily ``rs_stocks.csv`` covering roughly 6,000 US-listed
stocks, each with a 0-99 relative strength percentile. This module downloads
that file and exposes it as a ticker lookup, replacing the old proxy for trend
template criterion 8.

The publishing time is irregular (anywhere from 04:00 to 22:00 UTC, with the
odd day skipped), so every load records how old the ratings are. Callers are
expected to surface that age rather than assume the file is current.
"""

import csv
import io
import logging
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import requests

logger = logging.getLogger(__name__)

RS_REPO = "Fred6725/rs-log"
DEFAULT_RS_URL = "https://raw.githubusercontent.com/Fred6725/rs-log/main/output/rs_stocks.csv"
DEFAULT_INDUSTRIES_URL = (
    "https://raw.githubusercontent.com/Fred6725/rs-log/main/output/rs_industries.csv"
)
COMMITS_API_URL = (
    "https://api.github.com/repos/Fred6725/rs-log/commits?path=output/rs_stocks.csv&per_page=1"
)
DEFAULT_CACHE_PATH = "./data/cache/rs_stocks.csv"

# Every venue rs-log currently lists is a US exchange. The allowlist is here so
# that a non-US venue appearing upstream is dropped instead of silently scanned.
US_EXCHANGES = frozenset(
    {"NASDAQ", "NYSE", "NYSE ARCA", "NYSE AMERICAN", "AMEX", "BATS", "TEX"}
)

REQUIRED_COLUMNS = ("Ticker", "Percentile", "Exchange")
MIN_EXPECTED_ROWS = 1000
USER_AGENT = "minervini-screener"

_DATE_IN_MESSAGE = re.compile(r"(\d{4}-\d{2}-\d{2})")


class RSDataError(RuntimeError):
    """RS ratings could not be loaded or failed validation."""


def _to_float(value: Optional[str]) -> Optional[float]:
    if value is None:
        return None
    value = value.strip()
    if not value:
        return None
    try:
        number = float(value)
    except ValueError:
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


def _to_int(value: Optional[str]) -> Optional[int]:
    number = _to_float(value)
    return None if number is None else int(round(number))


@dataclass
class RSRatings:
    """Parsed rs_stocks.csv with provenance."""

    records: Dict[str, Dict]
    source_url: str
    fetched_at: datetime
    as_of: Optional[str] = None  # YYYY-MM-DD the ratings were published for
    commit_date: Optional[str] = None  # ISO timestamp of the publishing commit
    from_cache: bool = False
    dropped_non_us: int = 0
    warnings: List[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.records)

    def __contains__(self, ticker: str) -> bool:
        return ticker in self.records

    def get(self, ticker: str) -> Optional[Dict]:
        return self.records.get(ticker)

    def rating(self, ticker: str) -> Optional[int]:
        record = self.records.get(ticker)
        return None if record is None else record["rs_rating"]

    def tickers_at_or_above(self, min_rating: int) -> List[str]:
        return sorted(t for t, r in self.records.items() if r["rs_rating"] >= min_rating)

    def age_days(self, now: Optional[datetime] = None) -> Optional[int]:
        """Whole days between the ratings' publish date and now (UTC)."""
        if not self.as_of:
            return None
        now = now or datetime.now(timezone.utc)
        published = datetime.strptime(self.as_of, "%Y-%m-%d").date()
        return (now.date() - published).days

    def provenance(self, now: Optional[datetime] = None) -> Dict:
        return {
            "provider": RS_REPO,
            "url": self.source_url,
            "as_of": self.as_of,
            "commit_date": self.commit_date,
            "age_days": self.age_days(now),
            "rows": len(self.records),
            "from_cache": self.from_cache,
            "dropped_non_us": self.dropped_non_us,
            "warnings": list(self.warnings),
        }


def parse_rs_csv(text: str) -> tuple[Dict[str, Dict], int]:
    """Parse rs_stocks.csv text into ``{ticker: record}``.

    Returns the records and the number of rows dropped for sitting on a venue
    outside ``US_EXCHANGES``. Raises ``RSDataError`` when the file does not look
    like a complete rs_stocks.csv.
    """
    reader = csv.DictReader(io.StringIO(text))
    columns = reader.fieldnames or []
    missing = [c for c in REQUIRED_COLUMNS if c not in columns]
    if missing:
        raise RSDataError(f"rs_stocks.csv is missing columns: {', '.join(missing)}")

    records: Dict[str, Dict] = {}
    dropped_non_us = 0
    for row in reader:
        ticker = (row.get("Ticker") or "").strip().upper()
        rating = _to_int(row.get("Percentile"))
        if not ticker or rating is None:
            continue
        if not 0 <= rating <= 99:
            raise RSDataError(f"{ticker}: RS percentile {rating} is outside 0-99")
        exchange = (row.get("Exchange") or "").strip().upper()
        if exchange not in US_EXCHANGES:
            dropped_non_us += 1
            continue
        records[ticker] = {
            "rs_rating": rating,
            "rs_rating_1m_ago": _to_int(row.get("1M_RS_Percentile")),
            "rs_rating_3m_ago": _to_int(row.get("3M_RS_Percentile")),
            "rs_rating_6m_ago": _to_int(row.get("6M_RS_Percentile")),
            "rs_rank": _to_int(row.get("Rank")),
            "rs_raw": _to_float(row.get("Relative Strength")),
            "exchange": exchange,
            "sector": (row.get("Sector") or "").strip() or None,
            "industry": (row.get("Industry") or "").strip() or None,
            "price": _to_float(row.get("Price")),
            "market_cap": _to_float(row.get("MarketCap")),
            "float_shares": _to_float(row.get("Float")),
            "avg_volume_50d": _to_float(row.get("AvgVol50")),
            "revenue_growth": _to_float(row.get("RevenueGrowth")),
        }

    if len(records) < MIN_EXPECTED_ROWS:
        raise RSDataError(
            f"rs_stocks.csv has only {len(records)} usable rows "
            f"(expected at least {MIN_EXPECTED_ROWS}); refusing a partial file"
        )
    return records, dropped_non_us


def _http_get(url: str, timeout: int, retries: int) -> requests.Response:
    last_error: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        try:
            response = requests.get(url, timeout=timeout, headers={"User-Agent": USER_AGENT})
            response.raise_for_status()
            return response
        except requests.RequestException as error:
            last_error = error
            if attempt < retries:
                time.sleep(2 * attempt)
    raise RSDataError(f"GET {url} failed after {retries} attempts: {last_error}")


def fetch_publish_info(timeout: int = 15) -> tuple[Optional[str], Optional[str]]:
    """Best-effort lookup of when rs_stocks.csv was last published.

    Returns ``(as_of, commit_date)``. Both are ``None`` if GitHub's API is
    unreachable or rate limited; the ratings themselves are still usable.
    """
    try:
        response = requests.get(
            COMMITS_API_URL,
            timeout=timeout,
            headers={"User-Agent": USER_AGENT, "Accept": "application/vnd.github+json"},
        )
        response.raise_for_status()
        commits = response.json()
        if not commits:
            return None, None
        commit = commits[0]["commit"]
        commit_date = commit["committer"]["date"]
        match = _DATE_IN_MESSAGE.search(commit.get("message", ""))
        as_of = match.group(1) if match else commit_date[:10]
        return as_of, commit_date
    except (requests.RequestException, KeyError, IndexError, ValueError, TypeError) as error:
        logger.warning(f"Could not read rs-log publish date: {error}")
        return None, None


def load_rs_ratings(
    url: str = DEFAULT_RS_URL,
    cache_path: Optional[str] = DEFAULT_CACHE_PATH,
    max_cache_age_days: int = 4,
    timeout: int = 30,
    retries: int = 3,
) -> RSRatings:
    """Download and parse rs_stocks.csv.

    On a download failure the last good copy in ``cache_path`` is used, provided
    it is no older than ``max_cache_age_days``. Anything older raises
    ``RSDataError`` so a scan never runs on ratings of unknown vintage.
    """
    now = datetime.now(timezone.utc)
    cache_file = Path(cache_path) if cache_path else None

    try:
        text = _http_get(url, timeout=timeout, retries=retries).text
        records, dropped = parse_rs_csv(text)
    except RSDataError as error:
        if cache_file is None or not cache_file.exists():
            raise
        cache_mtime = datetime.fromtimestamp(cache_file.stat().st_mtime, tz=timezone.utc)
        cache_age_days = (now - cache_mtime).total_seconds() / 86400
        if cache_age_days > max_cache_age_days:
            raise RSDataError(
                f"{error}; cached copy is {cache_age_days:.1f} days old "
                f"(limit {max_cache_age_days})"
            ) from error
        logger.warning(f"RS download failed ({error}); using cache from {cache_mtime:%Y-%m-%d}")
        records, dropped = parse_rs_csv(cache_file.read_text())
        return RSRatings(
            records=records,
            source_url=url,
            fetched_at=now,
            as_of=cache_mtime.strftime("%Y-%m-%d"),
            commit_date=None,
            from_cache=True,
            dropped_non_us=dropped,
            warnings=[f"Live download failed, used cached copy saved {cache_mtime:%Y-%m-%d}"],
        )

    if cache_file is not None:
        try:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(text)
        except OSError as error:
            logger.warning(f"Could not cache rs_stocks.csv: {error}")

    as_of, commit_date = fetch_publish_info()
    warnings = []
    if as_of is None:
        warnings.append("Publish date unknown (GitHub API unreachable); RS age not verified")

    ratings = RSRatings(
        records=records,
        source_url=url,
        fetched_at=now,
        as_of=as_of,
        commit_date=commit_date,
        from_cache=False,
        dropped_non_us=dropped,
        warnings=warnings,
    )
    logger.info(
        f"RS ratings loaded: {len(ratings):,} tickers, published {as_of or 'unknown'}, "
        f"{len(ratings.tickers_at_or_above(70)):,} at RS 70+"
    )
    return ratings


def load_leading_industries(
    url: str = DEFAULT_INDUSTRIES_URL, top_n: int = 10, timeout: int = 30
) -> List[Dict]:
    """Best-effort top industry groups by RS. Returns ``[]`` on any failure."""
    try:
        text = _http_get(url, timeout=timeout, retries=2).text
        industries = []
        for row in csv.DictReader(io.StringIO(text)):
            rank = _to_int(row.get("Rank"))
            name = (row.get("Industry") or "").strip()
            if rank is None or not name:
                continue
            industries.append(
                {
                    "rank": rank,
                    "industry": name,
                    "sector": (row.get("Sector") or "").strip() or None,
                    "rs_rating": _to_int(row.get("Percentile")),
                    "rs_rating_1m_ago": _to_int(row.get("1M_RS_Percentile")),
                }
            )
        industries.sort(key=lambda item: item["rank"])
        return industries[:top_n]
    except (RSDataError, csv.Error) as error:
        logger.warning(f"Could not load industry RS: {error}")
        return []
