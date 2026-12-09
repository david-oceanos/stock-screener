"""Tests for the US listing filter in the universe fetcher."""

import pandas as pd
import pytest

from src.data.universe_fetcher import USStockUniverseFetcher


@pytest.fixture
def fetcher(tmp_path):
    return USStockUniverseFetcher(cache_dir=str(tmp_path))


def listings(rows):
    return pd.DataFrame(rows, columns=["symbol", "name", "is_etf", "listing"])


def kept(fetcher, rows):
    return set(fetcher._filter_stocks(listings(rows))["symbol"])


def test_common_stocks_ending_in_w_r_or_u_are_kept(fetcher):
    """These were all dropped by the old blanket suffix rule."""
    rows = [
        ("PLTR", "Palantir Technologies Inc. - Class A Common Stock", "N", "NASDAQ"),
        ("PANW", "Palo Alto Networks, Inc. - Common Stock", "N", "NASDAQ"),
        ("UBER", "Uber Technologies, Inc. Common Stock", "N", "OTHER"),
        ("NOW", "ServiceNow, Inc. Common Stock", "N", "OTHER"),
        ("PWR", "Quanta Services, Inc. Common Stock", "N", "OTHER"),
        ("NU", "Nu Holdings Ltd. Class A Ordinary Shares", "N", "OTHER"),
    ]

    assert kept(fetcher, rows) == {"PLTR", "PANW", "UBER", "NOW", "PWR", "NU"}


def test_adrs_and_reits_are_kept(fetcher):
    rows = [
        ("TSM", "Taiwan Semiconductor Manufacturing Company Ltd. American Depositary Shares", "N", "OTHER"),
        ("O", "Realty Income Corporation Common Stock", "N", "OTHER"),
        ("NTRS", "Northern Trust Corporation - Common Stock", "N", "NASDAQ"),
        ("KOF", "Coca Cola Femsa S.A.B. de C.V. American Depositary Shares, each representing 10 Units", "N", "OTHER"),
        ("PAA", "Plains All American Pipeline, L.P. - Common Units representing Limited Partner Interests", "N", "NASDAQ"),
    ]

    assert kept(fetcher, rows) == {"TSM", "O", "NTRS", "KOF", "PAA"}


def test_nasdaq_warrants_rights_and_units_are_dropped(fetcher):
    rows = [
        ("ABCDW", "ABCD Acquisition Corp. - Warrant", "N", "NASDAQ"),
        ("ABCDR", "ABCD Acquisition Corp. - Right", "N", "NASDAQ"),
        ("ABCDU", "ABCD Acquisition Corp. - Unit", "N", "NASDAQ"),
        # Fifth-letter convention catches these even with an uninformative name.
        ("WXYZW", "WXYZ Holdings", "N", "NASDAQ"),
        ("ABCD", "ABCD Acquisition Corp. - Class A Ordinary Shares", "N", "NASDAQ"),
    ]

    assert kept(fetcher, rows) == {"ABCD"}


def test_etfs_funds_preferreds_and_notes_are_dropped(fetcher):
    rows = [
        ("QQQ", "Invesco QQQ Trust, Series 1", "Y", "NASDAQ"),
        ("SPY", "SPDR S&P 500", "Y", "OTHER"),
        ("XFND", "Example Municipal Income Fund", "N", "OTHER"),
        ("XPRF", "Example Corp 6.5% Series A Preferred Stock", "N", "OTHER"),
        ("XNTS", "Example Corp 5.75% Senior Notes due 2060", "N", "OTHER"),
        ("AAPL", "Apple Inc. - Common Stock", "N", "NASDAQ"),
    ]

    assert kept(fetcher, rows) == {"AAPL"}


def test_symbols_with_punctuation_are_dropped(fetcher):
    rows = [
        ("BRK.B", "Berkshire Hathaway Inc. Class B", "N", "OTHER"),
        ("ABC$A", "Example Corp Preferred", "N", "OTHER"),
        ("ABC.U", "Example Acquisition Units", "N", "OTHER"),
        ("MSFT", "Microsoft Corporation - Common Stock", "N", "NASDAQ"),
    ]

    assert kept(fetcher, rows) == {"MSFT"}


def test_filter_works_without_the_optional_columns(fetcher):
    frame = pd.DataFrame(
        [("PLTR", "Palantir Technologies Inc."), ("ABCDW", "ABCD Corp")], columns=["symbol", "name"]
    )

    # With no listing column the five-letter rule applies to every symbol.
    assert set(fetcher._filter_stocks(frame)["symbol"]) == {"PLTR"}
