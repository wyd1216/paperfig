"""Centralized color palette for classification visualization.

Default colors live here, in Python code. YAML style files only carry
optional overrides. Plot modules must consume colors via this module to keep
group→color mapping stable across figures (ROC, PR, calibration, threshold,
score distribution, training curves, …).

Design rules:

- One global default curve palette of 10 colorblind-safe colors.
- ``assign_group_colors(...)`` produces a deterministic group→color mapping
  driven by stable group names, **not** DataFrame row order.
- The primary/highlight group always receives ``HIGHLIGHT_COLOR`` and a
  slightly thicker line.
- Reference lines (chance, perfect calibration, overall reference) use fixed
  gray colors and the same linestyle across the project.
- Even though 10 colors are exposed, publication figures should normally
  show only 3–5 curves and avoid overcrowding.
"""

from __future__ import annotations

from typing import Iterable, Mapping

# ---------------------------------------------------------------------------
# Default curve palette (10 colorblind-safe colors)
# ---------------------------------------------------------------------------
DEFAULT_CURVE_PALETTE: tuple[str, ...] = (
    "#0072B2",  # blue (highlight)
    "#D55E00",  # vermillion
    "#009E73",  # bluish green
    "#CC79A7",  # reddish purple
    "#E69F00",  # orange
    "#56B4E9",  # sky blue
    "#332288",  # indigo
    "#AA4499",  # purple
    "#44AA99",  # teal
    "#999999",  # neutral gray (reserved as last resort)
)

# Primary / highlight color used for the "Proposed" model and primary lines.
HIGHLIGHT_COLOR: str = "#0072B2"

# Default linewidth for normal curves and the highlight curve.
DEFAULT_LINEWIDTH: float = 1.4
HIGHLIGHT_LINEWIDTH: float = 1.8

# Reference-line specs. Use these everywhere to keep the visual language
# consistent across figures.
CHANCE_LINE: dict[str, object] = {
    "color": "#999999",
    "linestyle": "--",
    "linewidth": 0.8,
}
PERFECT_CALIBRATION_LINE: dict[str, object] = {
    "color": "#999999",
    "linestyle": "--",
    "linewidth": 0.8,
}
OVERALL_REFERENCE_LINE: dict[str, object] = {
    "color": "#666666",
    "linestyle": ":",
    "linewidth": 0.8,
}


def default_curve_palette() -> list[str]:
    """Return a fresh list copy of the default curve palette."""
    return list(DEFAULT_CURVE_PALETTE)


def chance_line_kwargs(**overrides) -> dict[str, object]:
    """matplotlib kwargs for a chance / diagonal reference line."""
    return {**CHANCE_LINE, **overrides}


def perfect_calibration_kwargs(**overrides) -> dict[str, object]:
    """matplotlib kwargs for the perfect-calibration diagonal."""
    return {**PERFECT_CALIBRATION_LINE, **overrides}


def overall_reference_kwargs(**overrides) -> dict[str, object]:
    """matplotlib kwargs for an "overall" / "all data" reference line."""
    return {**OVERALL_REFERENCE_LINE, **overrides}


def is_highlight_group(name: str | None, highlight_group: str | None) -> bool:
    """Return ``True`` when *name* equals the configured highlight group."""
    if not name or not highlight_group:
        return False
    return str(name) == str(highlight_group)


def assign_group_colors(
    group_names: Iterable[str],
    *,
    palette: Iterable[str] | None = None,
    overrides: Mapping[str, str] | None = None,
    highlight_group: str | None = None,
) -> dict[str, str]:
    """Assign a stable color to each group name.

    Rules
    -----
    1. ``overrides`` (e.g. from YAML) take absolute precedence.
    2. If ``highlight_group`` matches a group name, it is forced to
       :data:`HIGHLIGHT_COLOR`.
    3. Remaining groups receive palette colors **in alphabetical order of
       group name**, so the same group always gets the same color across
       figures (ROC and calibration of "ModelA" share one color), regardless
       of how the DataFrame is ordered.
    """
    palette_list = list(palette) if palette is not None else default_curve_palette()
    overrides = dict(overrides or {})
    names_sorted = sorted({str(n) for n in group_names if n is not None})

    assignment: dict[str, str] = {}

    # 1) explicit overrides win
    for name, color in overrides.items():
        assignment[str(name)] = str(color)

    # 2) highlight group always uses HIGHLIGHT_COLOR (unless an override said otherwise)
    if highlight_group is not None and str(highlight_group) in names_sorted:
        assignment.setdefault(str(highlight_group), HIGHLIGHT_COLOR)

    # 3) remaining groups walk the palette, skipping any color already
    #    consumed by overrides / highlight to avoid duplicates.
    used = set(assignment.values())
    palette_iter = iter(c for c in palette_list if c not in used)
    extra_iter = iter(palette_list)  # fallback when palette is exhausted

    for name in names_sorted:
        if name in assignment:
            continue
        try:
            color = next(palette_iter)
        except StopIteration:
            color = next(extra_iter)
        assignment[name] = color

    return assignment


def linewidth_for(name: str | None, highlight_group: str | None) -> float:
    """Pick the right linewidth: thicker for the highlight group."""
    return HIGHLIGHT_LINEWIDTH if is_highlight_group(name, highlight_group) else DEFAULT_LINEWIDTH


__all__ = [
    "CHANCE_LINE",
    "DEFAULT_CURVE_PALETTE",
    "DEFAULT_LINEWIDTH",
    "HIGHLIGHT_COLOR",
    "HIGHLIGHT_LINEWIDTH",
    "OVERALL_REFERENCE_LINE",
    "PERFECT_CALIBRATION_LINE",
    "assign_group_colors",
    "chance_line_kwargs",
    "default_curve_palette",
    "is_highlight_group",
    "linewidth_for",
    "overall_reference_kwargs",
    "perfect_calibration_kwargs",
]
