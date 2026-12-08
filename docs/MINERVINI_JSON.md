# Minervini JSON screen

`run_minervini_scan.py` screens US-listed stocks against Mark Minervini's Trend
Template and writes the result to `data/minervini/latest.json`. A stock is a
candidate only if it passes all eight criteria. Each candidate then gets VCP
contraction and pivot analysis.

It uses free data only and needs no API keys.

| Input | Source |
|---|---|
| Listings | NASDAQ Trader symbol directories (NASDAQ, NYSE, NYSE American) |
| Prices | yfinance, two years of daily bars, split-adjusted |
| RS rating | [Fred6725/rs-log](https://github.com/Fred6725/rs-log) `rs_stocks.csv`, 0-99 percentile |
| VCP and pivot | Calculators vendored from [tradermonty/claude-trading-skills](https://github.com/tradermonty/claude-trading-skills) (`src/screening/vcp_calculators/`) |

## Running it

```bash
pip install -r requirements-minervini.txt
python run_minervini_scan.py                      # full scan, about a minute on a home connection
python run_minervini_scan.py --max-tickers 150    # smoke run
python run_minervini_scan.py --tickers AAPL,NVDA  # named stocks, with the reason each passed or failed
```

A full scan writes to `data/minervini/`. A `--tickers` or `--max-tickers` run
writes to `data/minervini/adhoc/` (git-ignored) unless `--out-dir` says
otherwise, so a partial run never replaces the full screen. Every report says
which it is in `scope`: `full`, `tickers` or `sample`.

`.github/workflows/minervini_scan.yml` runs it at 11:17 UTC on weekdays and
commits `latest.json` and `summary.json`. On a fork, scheduled workflows stay off until Actions
are enabled for the repository.

## The eight criteria

| # | Criterion | Flag to change it |
|---|---|---|
| 1 | Price above the 150-day and 200-day SMA | |
| 2 | 150-day SMA above the 200-day SMA | |
| 3 | 200-day SMA higher than 21 sessions ago | |
| 4 | 50-day SMA above the 150-day and 200-day SMA | |
| 5 | Price above the 50-day SMA | |
| 6 | Price at least 25% above the 52-week low | `--min-above-low` |
| 7 | Price within 25% of the 52-week high | `--max-below-high` |
| 8 | RS rating of 70 or higher | `--min-rs` |

A criterion whose input is missing fails. In particular a stock with no RS
rating fails criterion 8, so it can never be a candidate.

Minervini's first book puts criterion 6 at 30%; use `--min-above-low 30` for
that version.

Because criterion 8 is mandatory, the scan by default prices only stocks whose
RS rating already meets the minimum. That cuts the download to roughly a
quarter of the universe and cannot change which stocks pass.
`--no-rs-prefilter` prices everything; it only affects the failure statistics.

Liquidity floors apply before the template: price at least $5 and 50-day
average volume at least 250,000 shares (`--min-price`, `--min-avg-volume`).

## What the file contains

```jsonc
{
  "schema_version": "1.0",
  "generated_at": "2026-12-08T22:43:31Z",   // UTC
  "market": "US",
  "scope": "full",                           // "tickers" or "sample" for a partial run
  "price_date": "2026-12-08",               // last completed session used
  "status": "ok",                            // "degraded" when warnings is non-empty
  "warnings": [],
  "sources": {
    "prices": { "provider": "yfinance", "partial_session_excluded": false },
    "rs_ratings": { "as_of": "2026-12-08", "age_days": 0, "rows": 5996, "from_cache": false },
    "vcp_calculators": { "provider": "tradermonty/claude-trading-skills", "commit": "5a74671..." }
  },
  "criteria": { "min_rs_rating": 70, "criteria_required": 8 },
  "market_check": {
    "m_criterion_pass": false,               // true, false, or null if an index is missing
    "indexes": { "SPX": { "pass": false }, "QQQ": {}, "IWM": {} }
  },
  "universe": { "listed": 5559, "with_rs_rating": 5350, "priced": 1371, "passed_trend_template": 476 },
  "trend_template_failures": { "by_criterion": {}, "failed_exactly_one": {} },
  "summary": {
    "candidates": 476,
    "valid_vcp": 11,
    "by_trigger_hint": { "at_trigger": 71 },
    "vcp_setups": [],                        // valid VCPs at or near the pivot
    "developing": []                         // 8/8 template, no confirmed VCP
  },
  "leading_industries": [],
  "candidates": []                           // every 8/8 stock, one per line
}
```

### `market_check`

Each of SPX, QQQ and IWM passes when price is above its 50-day SMA, the 50-day
is above the 150-day, and the 200-day has risen over the past month.
`m_criterion_pass` is true only when all three pass. The scan still lists
candidates when the market fails; acting on that is the reader's decision.

### A candidate

| Field | Meaning |
|---|---|
| `rs.rating` | Current RS rating. `rating_1m_ago`, `rating_3m_ago`, `rating_6m_ago` show its direction |
| `trend_template.values` | The moving averages, 52-week range and distances each criterion was judged on |
| `trend_template.sma200_rising_months` | Consecutive months the 200-day SMA has risen, capped at 5 |
| `setup` | `vcp` if the contraction pattern is valid, otherwise `trend_template_only` |
| `vcp.contractions` | Each contraction's high, low, depth and duration |
| `vcp.issues` | Why a pattern was not valid (for example a contraction that did not tighten) |
| `vcp.pivot_price` | High of the last contraction; without a valid pattern, the last swing high |
| `vcp.volume.dry_up_ratio` | Recent volume against the 50-day average. Lower is quieter |
| `trigger_hint` | Where price sits against the pivot (table below) |
| `levels` | Mechanical entry, stop, target and support derived from the pivot |
| `rank_score` | 0-100 ordering score. Not a buy signal |

`trigger_hint` values:

| Value | Price against the pivot |
|---|---|
| `triggered` | 0 to 5% above |
| `at_trigger` | within 2% below |
| `near_trigger` | 2 to 5% below |
| `watching` | more than 5% below |
| `extended` | more than 5% above. Do not chase |
| `invalidated` | below the stop level |
| `no_pivot` | no pivot could be established |

### `levels`

`entry` is the pivot. `structural_stop` is 1% under the last contraction low.
If that is more than 5% from the pivot, `stop` is capped at 5% and
`structure_wider_than_max_risk` is true: the pattern wants a wider stop than
the risk limit allows, which argues for a smaller position, not a wider stop.
`target` is a flat 20% above the pivot. These are starting points for chart
review.

## Checking named stocks

`--tickers` prices every stock named, whatever its RS rating, and adds a
`ticker_checks` array with one row per stock:

```jsonc
{ "ticker": "NVDA", "outcome": "failed_template", "passed": false, "rs_rating": 22,
  "criteria_passed": 1,
  "failed_criteria": ["c1_price_above_sma150_and_sma200", "c5_price_above_sma50", "..."],
  "values": { "price": 0, "sma_50": 0, "sma_150": 0, "sma_200": 0, "pct_below_52w_high": 0 } }
```

`outcome` is `candidate`, `failed_template`, `insufficient_history`,
`below_min_price`, `below_min_volume` or `no_price_data`. A stock with no RS
rating fails criterion 8. This is the way to find out why a stock on a
watchlist has dropped out of the full screen.

## `summary.json`

Written beside `latest.json` on every run, about 25 KB. It is `latest.json`
without the `candidates` array, plus:

- `full_report`: `"latest.json"`
- `candidate_tickers`: every ticker that passed all eight criteria, sorted.

It carries the market check, the `vcp_setups` and `developing` shortlists with
their entry, stop, target and support, and the data provenance. Read this one
when the question is "what does today's screen say"; open `latest.json` for the
detail on a single stock. Both files share one `generated_at`.

## Reading it safely

- Check `generated_at`. A failed run leaves the previous file in place, so an
  old timestamp means the scan did not run.
- Check `sources.rs_ratings.age_days`. rs-log publishes at irregular hours and
  occasionally skips a day.
- Treat `status: "degraded"` as a prompt to read `warnings`.
- `developing` names have no confirmed base. Their pivot is only a swing high.

## Limits

- Daily bars only. A scan run while the US market is open drops the unfinished
  bar unless `--include-partial-session` is given.
- Prices are split-adjusted but not dividend-adjusted, to match a standard chart.
- The VCP calculators look back 120 sessions. Longer bases are not recognised.
- No fundamentals. Earnings and sales checks are outside this screen.
- Nothing here has been backtested.
