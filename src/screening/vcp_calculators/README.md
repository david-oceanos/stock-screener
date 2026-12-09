# Vendored VCP calculators

These files are copied from
[tradermonty/claude-trading-skills](https://github.com/tradermonty/claude-trading-skills),
`skills/vcp-screener/scripts/`, at commit
`5a746713a0bafe80e39e40a1523585fe8d13c605` (2026-12-08). They are MIT licensed;
the upstream licence is kept alongside them in `LICENSE`.

| File here | Upstream path |
|---|---|
| `vcp_pattern_calculator.py` | `calculators/vcp_pattern_calculator.py` |
| `pivot_proximity_calculator.py` | `calculators/pivot_proximity_calculator.py` |
| `volume_pattern_calculator.py` | `calculators/volume_pattern_calculator.py` |
| `price_bar_utils.py` | `price_bar_utils.py` |
| `_price_bars.py` | `_price_bars.py` |

## Changes from upstream

Imports only. Upstream runs these as loose scripts with `scripts/` on
`sys.path`; here they are a package, so six bare imports became relative ones
(`from _price_bars import ...` to `from ._price_bars import ...`, and so on).
No detection, scoring or threshold logic was touched.

To update, re-copy the five files and re-apply the same import rewrite. The
adapter that feeds them pandas data and reshapes their output lives in
`src/screening/minervini.py`, so nothing in this directory needs hand edits.

## What is not vendored

The upstream skill also ships its own trend template, relative strength
estimate, scorer, report generator and an FMP API client. This fork does not
use them: the trend template lives in `src/screening/minervini.py`, RS ratings
come from Fred6725/rs-log, and prices come from yfinance.
