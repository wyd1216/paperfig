"""Publication-quality matplotlib style helpers.

The classification task owns its plotting style. This module turns the
declarative ``style/paper.yaml`` config into concrete matplotlib rcParams
plus a small set of helpers used across plot modules.

The default categorical palette comes from
:mod:`paperfig.classification.colors`. YAML may override the palette via
``style.palette.categorical`` for special-purpose figures.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING

import matplotlib as mpl
import matplotlib.pyplot as plt

from paperfig.classification.colors import default_curve_palette

if TYPE_CHECKING:
    from omegaconf import DictConfig

# Journal column widths (mm)
_MM_PER_INCH = 25.4
_WIDTH_MM = {"single": 85.0, "1_5": 115.0, "double": 174.0}


def figsize_inches(style: "DictConfig", width: str | None = None) -> tuple[float, float]:
    """Figure size in inches for the requested journal column width."""
    width_key = str(width) if width is not None else str(style.figure.get("default_width", "single"))
    width_mm = float(_WIDTH_MM.get(width_key, _WIDTH_MM["single"]))
    aspect = float(style.figure.get("aspect_ratio", 0.75))
    w = width_mm / _MM_PER_INCH
    return (w, w * aspect)


def categorical_palette(style: "DictConfig", n: int | None = None) -> list[str]:
    """Return the categorical palette (YAML override > Python default)."""
    yaml_palette = style.palette.get("categorical") if "palette" in style else None
    palette: list[str] = list(yaml_palette) if yaml_palette else default_curve_palette()
    if n is None:
        return palette
    if n <= len(palette):
        return palette[:n]
    extra = n - len(palette)
    return palette + [palette[i % len(palette)] for i in range(extra)]


def rc_params_from_style(style: "DictConfig") -> dict:
    """Translate the YAML style config into matplotlib rcParams."""
    sans = list(style.font.get("family_sans", ["Arial", "Helvetica"]))
    cjk = list(style.font.get("family_cjk", []))
    family = sans + cjk + ["DejaVu Sans"]

    return {
        # fonts
        "font.family": "sans-serif",
        "font.sans-serif": family,
        "font.size": float(style.font.size_base),
        "axes.labelsize": float(style.font.size_base),
        "axes.titlesize": float(style.font.size_title),
        "xtick.labelsize": float(style.font.size_tick),
        "ytick.labelsize": float(style.font.size_tick),
        "legend.fontsize": float(style.font.size_tick),
        # PDF/PS: embed TrueType (avoid Type 3)
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        # axes / spines
        "axes.linewidth": float(style.axes.linewidth),
        "axes.spines.top": "top" in list(style.axes.spines),
        "axes.spines.right": "right" in list(style.axes.spines),
        "axes.spines.left": "left" in list(style.axes.spines),
        "axes.spines.bottom": "bottom" in list(style.axes.spines),
        "axes.grid": bool(style.axes.get("grid", False)),
        "grid.linewidth": 0.4,
        "grid.alpha": 0.4,
        # ticks
        "xtick.direction": str(style.axes.tick_direction),
        "ytick.direction": str(style.axes.tick_direction),
        "xtick.major.size": float(style.axes.tick_length),
        "ytick.major.size": float(style.axes.tick_length),
        "xtick.major.width": float(style.axes.tick_width),
        "ytick.major.width": float(style.axes.tick_width),
        # figure
        "figure.dpi": 150,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
        # legend
        "legend.frameon": False,
        # lines
        "lines.linewidth": 1.4,
        # color cycle
        "axes.prop_cycle": mpl.cycler(color=categorical_palette(style)),
    }


@contextmanager
def use_style(style: "DictConfig"):
    """Context manager applying the paperfig style locally."""
    with mpl.rc_context(rc_params_from_style(style)):
        yield


def new_figure(style: "DictConfig", width: str | None = None) -> tuple[plt.Figure, plt.Axes]:
    """Create a new ``(fig, ax)`` pair sized for publication."""
    fig, ax = plt.subplots(figsize=figsize_inches(style, width=width))
    return fig, ax


__all__ = [
    "categorical_palette",
    "figsize_inches",
    "new_figure",
    "rc_params_from_style",
    "use_style",
]
