"""Portable locations and font selection for paper figure reproduction."""
from pathlib import Path

REPRO_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = REPRO_ROOT.parent
DATA_ROOT = REPRO_ROOT / "data" / "figures"
OUTPUT_ROOT = REPO_ROOT / "outputs" / "reproduction" / "figures"


def preferred_font():
    """Use the manuscript font when installed, otherwise a portable serif font."""
    from matplotlib import font_manager
    for family in ("Times New Roman", "Liberation Serif", "DejaVu Serif"):
        try:
            font_manager.findfont(family, fallback_to_default=False)
            return family
        except ValueError:
            pass
    return "serif"
