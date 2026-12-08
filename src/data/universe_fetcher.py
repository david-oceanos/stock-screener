"""Fetch and maintain the universe of all publicly traded US stocks.

This module fetches the complete list of US-listed stocks from multiple sources
and maintains a daily-updated universe for screening.
"""

import logging
import pickle
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Set

import pandas as pd
import requests

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class USStockUniverseFetcher:
    """Fetches and maintains the universe of all US-listed stocks."""

    def __init__(self, cache_dir: str = "./data/cache"):
        """Initialize the universe fetcher.

        Args:
            cache_dir: Directory for caching universe data
        """
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_file = self.cache_dir / "us_stock_universe.pkl"
        logger.info("USStockUniverseFetcher initialized")

    def _fetch_from_fmp(self) -> List[Dict]:
        """Fetch stock list from Financial Modeling Prep (free tier).

        Note: This requires a free API key from financialmodelingprep.com
        Falls back to other sources if not available.
        """
        # This is a fallback - will use other sources
        return []

    def _fetch_nasdaq_listed(self) -> pd.DataFrame:
        """Fetch NASDAQ-listed stocks from NASDAQ FTP.

        Returns:
            DataFrame with NASDAQ stocks
        """
        try:
            url = "ftp://ftp.nasdaqtrader.com/symboldirectory/nasdaqlisted.txt"
            df = pd.read_csv(url, sep='|')
            df = df[df['Symbol'].notna()]
            df = df[df['Test Issue'] == 'N']  # Exclude test issues
            etf_flag = df['ETF'] if 'ETF' in df.columns else 'N'
            df = df[['Symbol', 'Security Name']].copy()
            df.columns = ['symbol', 'name']
            df['is_etf'] = etf_flag
            df['listing'] = 'NASDAQ'
            logger.info(f"Fetched {len(df)} NASDAQ stocks")
            return df
        except Exception as e:
            logger.error(f"Error fetching NASDAQ stocks: {e}")
            return pd.DataFrame()

    def _fetch_other_listed(self) -> pd.DataFrame:
        """Fetch non-NASDAQ listed stocks (NYSE, AMEX, etc).

        Returns:
            DataFrame with other exchange stocks
        """
        try:
            url = "ftp://ftp.nasdaqtrader.com/symboldirectory/otherlisted.txt"
            df = pd.read_csv(url, sep='|')
            df = df[df['ACT Symbol'].notna()]
            df = df[df['Test Issue'] == 'N']  # Exclude test issues
            etf_flag = df['ETF'] if 'ETF' in df.columns else 'N'
            df = df[['ACT Symbol', 'Security Name']].copy()
            df.columns = ['symbol', 'name']
            df['is_etf'] = etf_flag
            df['listing'] = 'OTHER'
            logger.info(f"Fetched {len(df)} NYSE/AMEX stocks")
            return df
        except Exception as e:
            logger.error(f"Error fetching NYSE/AMEX stocks: {e}")
            return pd.DataFrame()

    def _filter_stocks(self, df: pd.DataFrame) -> pd.DataFrame:
        """Filter out everything that is not a common stock or ADR.

        Removes:
        - Symbols with special characters ($, ^, ., -), which covers NYSE
          preferreds, units and warrants (ABC.PR.A, ABC.U, ABC.WS)
        - ETFs, using the exchange's own ETF flag where the file carries one
        - NASDAQ warrants, rights and units, identified by the exchange's
          fifth-letter convention (a five-letter symbol ending W, R or U)
        - Anything whose security name says it is a warrant, right, unit,
          preferred, note, bond, fund or index product

        Earlier versions dropped every symbol ending in W, R or U and every name
        containing "SHARES" or "TRUST". That removed ordinary companies such as
        PLTR, UBER, NOW, PANW and PWR, most ADRs ("American Depositary Shares")
        and every REIT, so the rules are now tied to what each field means.

        Args:
            df: DataFrame with ``symbol`` and ``name`` columns, and optionally
                ``is_etf`` ('Y'/'N') and ``listing`` ('NASDAQ'/'OTHER')

        Returns:
            Filtered DataFrame
        """
        if df.empty:
            return df

        initial_count = len(df)
        symbol = df['symbol'].astype(str)
        name_upper = df['name'].fillna('').astype(str).str.upper()

        # Plain 1-5 letter symbols only.
        keep = symbol.str.match(r'^[A-Z]{1,5}$', na=False)

        # Exchange-flagged ETFs.
        if 'is_etf' in df.columns:
            keep &= df['is_etf'].astype(str).str.upper() != 'Y'

        # NASDAQ fifth-letter identifiers: W = warrant, R = right, U = unit.
        five_letter_suffix = (symbol.str.len() == 5) & symbol.str[-1].isin(['W', 'R', 'U'])
        if 'listing' in df.columns:
            five_letter_suffix &= df['listing'] == 'NASDAQ'
        keep &= ~five_letter_suffix

        # Security names that identify non-common-stock instruments.
        non_stock_pattern = (
            r'\b(?:WARRANTS?|RIGHTS?|PREFERRED|DEBENTURES?|NOTES?|BONDS?|'
            r'TREASURY|ETF|ETN|FUND|INDEX|PORTFOLIO)\b'
        )
        keep &= ~name_upper.str.contains(non_stock_pattern, regex=True, na=False)

        # "Units" marks a SPAC unit, except where it is the equity itself
        # (partnership common units, or an ADR representing units).
        is_unit = name_upper.str.contains(r'\bUNITS?\b', regex=True, na=False)
        unit_is_equity = name_upper.str.contains(
            r'COMMON UNITS?|LIMITED PARTNER|DEPOSITARY', regex=True, na=False
        )
        keep &= ~(is_unit & ~unit_is_equity)

        df = df[keep]

        filtered_count = len(df)
        logger.info(f"Filtered {initial_count - filtered_count} stocks, kept {filtered_count}")

        return df

    def fetch_universe(self, force_refresh: bool = False) -> List[str]:
        """Fetch the complete universe of US-listed stocks.

        Args:
            force_refresh: Force refresh even if cached data is recent

        Returns:
            List of stock ticker symbols
        """
        # Check cache
        if not force_refresh and self.cache_file.exists():
            cache_age = datetime.now() - datetime.fromtimestamp(
                self.cache_file.stat().st_mtime
            )

            if cache_age < timedelta(days=1):
                logger.info("Loading universe from cache")
                with open(self.cache_file, 'rb') as f:
                    cached_data = pickle.load(f)
                logger.info(f"Loaded {len(cached_data['symbols'])} symbols from cache")
                return cached_data['symbols']

        logger.info("Fetching fresh universe from exchanges...")

        # Fetch from multiple sources
        nasdaq_df = self._fetch_nasdaq_listed()
        other_df = self._fetch_other_listed()

        # Combine
        all_stocks = pd.concat([nasdaq_df, other_df], ignore_index=True)

        if all_stocks.empty:
            logger.error("Failed to fetch any stocks")
            return []

        # Remove duplicates
        all_stocks = all_stocks.drop_duplicates(subset=['symbol'])

        # Filter unwanted symbols
        all_stocks = self._filter_stocks(all_stocks)

        # Sort by symbol
        all_stocks = all_stocks.sort_values('symbol').reset_index(drop=True)

        symbols = all_stocks['symbol'].tolist()

        # Cache the results
        cache_data = {
            'symbols': symbols,
            'fetch_date': datetime.now().isoformat(),
            'count': len(symbols),
            'metadata': {
                'nasdaq_count': len(nasdaq_df),
                'other_count': len(other_df),
                'filtered_count': len(symbols)
            }
        }

        with open(self.cache_file, 'wb') as f:
            pickle.dump(cache_data, f)

        logger.info(f"Cached {len(symbols)} symbols")
        logger.info(f"Universe composition: {cache_data['metadata']}")

        return symbols

    def get_universe_info(self) -> Dict:
        """Get information about the cached universe.

        Returns:
            Dict with universe metadata
        """
        if not self.cache_file.exists():
            return {
                'cached': False,
                'count': 0
            }

        with open(self.cache_file, 'rb') as f:
            cached_data = pickle.load(f)

        cache_age = datetime.now() - datetime.fromtimestamp(
            self.cache_file.stat().st_mtime
        )

        return {
            'cached': True,
            'count': cached_data['count'],
            'fetch_date': cached_data['fetch_date'],
            'cache_age_hours': cache_age.total_seconds() / 3600,
            'metadata': cached_data.get('metadata', {})
        }
