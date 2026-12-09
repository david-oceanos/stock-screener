"""VCP calculators vendored from tradermonty/claude-trading-skills (MIT).

Source: skills/vcp-screener/scripts at commit 5a746713a0bafe80e39e40a1523585fe8d13c605.
See README.md in this directory for provenance and the exact changes made.
"""

from .pivot_proximity_calculator import calculate_pivot_proximity
from .vcp_pattern_calculator import calculate_vcp_pattern
from .volume_pattern_calculator import calculate_volume_pattern

VENDORED_FROM = "tradermonty/claude-trading-skills"
VENDORED_COMMIT = "5a746713a0bafe80e39e40a1523585fe8d13c605"

__all__ = [
    "calculate_pivot_proximity",
    "calculate_vcp_pattern",
    "calculate_volume_pattern",
    "VENDORED_FROM",
    "VENDORED_COMMIT",
]
