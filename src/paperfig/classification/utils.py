"""Pipeline utilities: filtering, saving, and result containers.

Plot functions consume a normalized ``pandas.DataFrame`` plus a plot-config
dict and return a :class:`PlotResult`. They never read files, never load
YAML, and never save figures themselves.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import matplotlib.pyplot as plt
    import pandas as pd


@dataclass
class PlotResult:
    """Standard return value for every plot function in the registry."""

    fig: "plt.Figure"
    ax: "plt.Axes"
    metrics: dict[str, Any] = field(default_factory=dict)


def filter_dataframe(df: "pd.DataFrame", filters: dict | None) -> "pd.DataFrame":
    """Apply equality / membership filters expressed in the figure YAML.

    Supported value forms per column:
    - scalar: exact match
    - list/tuple/set: ``column.isin(values)``
    """
    if not filters:
        return df
    mask = None
    for col, value in filters.items():
        if col not in df.columns:
            raise KeyError(
                f"Filter references unknown column {col!r}; "
                f"available columns: {list(df.columns)}"
            )
        if isinstance(value, (list, tuple, set)):
            sub = df[col].isin(list(value))
        else:
            sub = df[col] == value
        mask = sub if mask is None else mask & sub
    return df.loc[mask].copy() if mask is not None else df


def save_figure(
    fig: "plt.Figure",
    out_dir: str | Path,
    name: str,
    *,
    formats: list[str],
    dpi: int = 600,
) -> dict[str, str]:
    """Save *fig* under *out_dir* / ``<name>.<fmt>`` for each requested format.

    Returns
    -------
    dict
        Mapping of format → relative path (string) for inclusion in the manifest.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}
    for fmt in formats:
        fmt = fmt.lower().lstrip(".")
        target = out_dir / f"{name}.{fmt}"
        if fmt == "png":
            fig.savefig(target, format="png", dpi=dpi, bbox_inches="tight")
        elif fmt == "pdf":
            fig.savefig(target, format="pdf", bbox_inches="tight")
        elif fmt == "svg":
            fig.savefig(target, format="svg", bbox_inches="tight")
        else:
            raise ValueError(f"Unsupported figure format: {fmt!r}")
        paths[fmt] = str(target)
    return paths


__all__ = ["PlotResult", "filter_dataframe", "save_figure"]
