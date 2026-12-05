"""Shared matplotlib / seaborn styling so every chart has the same professional look."""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")  # headless backend: works on servers and in tests
import matplotlib.pyplot as plt
import seaborn as sns

import config

CHURN_PALETTE = {"No": config.COLOR_RETAINED, "Yes": config.COLOR_CHURN}


def apply_theme() -> None:
    """Apply the project's light, blue/cyan chart theme globally."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": 130, "savefig.bbox": "tight",
        "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlecolor": config.COLOR_NAVY,
        "axes.labelcolor": config.COLOR_NAVY, "axes.edgecolor": "#C9D3E0",
        "axes.spines.top": False, "axes.spines.right": False,
        "grid.color": "#E3EAF3", "xtick.color": "#3A4A63", "ytick.color": "#3A4A63",
        "font.family": "DejaVu Sans", "legend.frameon": False,
    })


def save_fig(fig, name: str, directory: Path | str | None = None) -> Path:
    """Save ``fig`` as PNG into the figures directory and close it."""
    directory = Path(directory) if directory else config.FIGURES_DIR
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path
