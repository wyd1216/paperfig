"""Publication-quality confusion matrix plot.

Defaults:
- ``show_colorbar=False`` (cell annotations carry the exact information;
    color is only a visual aid).
- annotations ON.
- row normalization by true class for binary manuscript figures.
- normalized cells display percentage + numerator/denominator.
- no in-figure title; clean heatmap; compact figure for manuscript use.

Enable colorbar only when:
- explicitly requested, OR
- annotations are disabled, OR
- the matrix is large (>= 6 classes — exploratory mode).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from sklearn.metrics import confusion_matrix

from paperfig.classification.plots._common import class_label_names, n_prob_cols
from paperfig.classification.registry import register
from paperfig.classification.style import figsize_inches
from paperfig.classification.utils import PlotResult

if TYPE_CHECKING:
    import matplotlib.pyplot as plt
    import pandas as pd
    from omegaconf import DictConfig

    from paperfig.classification.metadata import ClassificationMetadata


_LARGE_MATRIX_CLASSES = 6

_NORMALIZATION_NOTES = {
    "true": "Row-normalized by true class",
    "pred": "Column-normalized by predicted class",
    "all": "Normalized by all samples",
}


def _resolve_show_colorbar(plot_cfg: dict, n_classes: int, annot: bool) -> bool:
    cfg_value = plot_cfg.get("show_colorbar")
    if cfg_value is not None:
        return bool(cfg_value)
    if not annot:
        return True
    if n_classes >= _LARGE_MATRIX_CLASSES:
        return True
    return False


def _display_class_names(names: list[str], case: str | None) -> list[str]:
    mode = (case or "none").lower()
    if mode == "title":
        return [str(name).replace("_", " ").title() for name in names]
    if mode == "upper":
        return [str(name).upper() for name in names]
    if mode == "lower":
        return [str(name).lower() for name in names]
    return [str(name) for name in names]


def _normalized_matrix(cm_raw: np.ndarray, normalize: str | None) -> tuple[np.ndarray, np.ndarray]:
    cm_raw = np.asarray(cm_raw, dtype=float)
    if normalize is None:
        denominators = np.ones_like(cm_raw, dtype=float)
        return cm_raw, denominators
    if normalize == "true":
        denominators = cm_raw.sum(axis=1, keepdims=True)
    elif normalize == "pred":
        denominators = cm_raw.sum(axis=0, keepdims=True)
    elif normalize == "all":
        denominators = np.full_like(cm_raw, cm_raw.sum(), dtype=float)
    else:
        raise ValueError(f"normalize must be one of None,'true','pred','all'; got {normalize!r}")
    cm = np.divide(cm_raw, denominators, out=np.zeros_like(cm_raw, dtype=float), where=denominators != 0)
    return cm, np.broadcast_to(denominators, cm_raw.shape).copy()


def _format_cell(
    value_norm: float,
    raw_count: int,
    *,
    normalize: str | None,
    show_counts: bool,
    denominator: int,
    percent_decimals: int,
) -> str:
    if normalize is None:
        return f"{int(raw_count)}"
    pct = f"{value_norm * 100:.{percent_decimals}f}%"
    return f"{pct}\n{int(raw_count)}/{int(denominator)}" if show_counts else pct


def _annotation_color(cmap, norm, value: float, *, dark: str, light: str) -> str:
    rgba = cmap(norm(value))
    luminance = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
    return light if luminance < 0.48 else dark


def _draw_confusion_matrix_from_counts(
    cm_raw: np.ndarray,
    names: list[str],
    *,
    normalize: str | None,
    ax: "plt.Axes",
    cmap: str,
    annot: bool,
    show_counts: bool,
    show_colorbar: bool,
    xlabel: str,
    ylabel: str,
    normalization_note: bool,
    note_text: str | None,
    cell_fontsize: float | None,
    tick_fontsize: float | None,
    separator_linewidth: float,
    vmin: float,
    vmax: float,
    percent_decimals: int,
) -> tuple[np.ndarray, np.ndarray]:
    import matplotlib.pyplot as plt
    from matplotlib import colors as mcolors

    cm, denominators = _normalized_matrix(cm_raw, normalize)
    fig = ax.figure
    n_classes = len(names)
    cmap_obj = plt.get_cmap(cmap)
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax) if normalize else None
    im = ax.imshow(
        cm,
        cmap=cmap_obj,
        aspect="equal",
        vmin=vmin if normalize else None,
        vmax=vmax if normalize else None,
    )
    if show_colorbar:
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.outline.set_visible(False)
        cbar.ax.tick_params(width=0.6, length=2.5)

    ax.set_xticks(range(n_classes))
    ax.set_yticks(range(n_classes))
    ax.set_xticklabels(names, rotation=0)
    ax.set_yticklabels(names)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if tick_fontsize is not None:
        ax.tick_params(axis="both", labelsize=tick_fontsize)

    if separator_linewidth > 0:
        ax.set_xticks(np.arange(-0.5, n_classes, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, n_classes, 1), minor=True)
        ax.grid(which="minor", color="white", linestyle="-", linewidth=separator_linewidth)
        ax.tick_params(which="minor", bottom=False, left=False)
    for spine in ax.spines.values():
        spine.set_visible(False)

    if normalization_note and normalize is not None:
        ax.text(
            0.0,
            1.04,
            note_text or _NORMALIZATION_NOTES.get(normalize, "Normalized confusion matrix"),
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=plt.rcParams.get("xtick.labelsize", 7),
            color="#444444",
            clip_on=False,
        )

    if annot:
        fontsize = cell_fontsize or plt.rcParams.get("xtick.labelsize", 7)
        for i in range(n_classes):
            for j in range(n_classes):
                value = float(cm[i, j])
                denominator = int(denominators[i, j])
                text = _format_cell(
                    value,
                    int(cm_raw[i, j]),
                    normalize=normalize,
                    show_counts=show_counts,
                    denominator=denominator,
                    percent_decimals=percent_decimals,
                )
                color = (
                    _annotation_color(cmap_obj, norm, value, dark="#111111", light="white")
                    if norm is not None
                    else "#111111"
                )
                ax.text(
                    j,
                    i,
                    text,
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=fontsize,
                    linespacing=1.15,
                )
    return cm, denominators


def plot_row_normalized_confusion_matrix(
    cm_raw: np.ndarray,
    class_names: list[str],
    *,
    ax: "plt.Axes | None" = None,
    cmap: str = "Blues",
    xlabel: str = "Predicted label",
    ylabel: str = "True label",
    class_name_case: str | None = "title",
    show_colorbar: bool = False,
    cell_fontsize: float | None = None,
    tick_fontsize: float | None = None,
    separator_linewidth: float = 0.0,
) -> tuple["plt.Figure", "plt.Axes", np.ndarray]:
    """Draw a manuscript-style row-normalized confusion matrix from counts."""
    import matplotlib.pyplot as plt

    if ax is None:
        fig, ax = plt.subplots(figsize=(3.2, 3.2))
    else:
        fig = ax.figure
    display_names = _display_class_names(class_names, class_name_case)
    cm, _ = _draw_confusion_matrix_from_counts(
        np.asarray(cm_raw, dtype=int),
        display_names,
        normalize="true",
        ax=ax,
        cmap=cmap,
        annot=True,
        show_counts=True,
        show_colorbar=show_colorbar,
        xlabel=xlabel,
        ylabel=ylabel,
        normalization_note=True,
        note_text=_NORMALIZATION_NOTES["true"],
        cell_fontsize=cell_fontsize,
        tick_fontsize=tick_fontsize,
        separator_linewidth=separator_linewidth,
        vmin=0.0,
        vmax=1.0,
        percent_decimals=1,
    )
    return fig, ax, cm


@register("confusion_matrix")
def plot_confusion_matrix(
    df: "pd.DataFrame",
    plot_cfg: dict,
    *,
    style: "DictConfig",
    metadata: "ClassificationMetadata | None" = None,
    ax: "plt.Axes | None" = None,
) -> PlotResult:
    import matplotlib.pyplot as plt

    n_classes = n_prob_cols(df)
    labels = list(range(n_classes))
    names = class_label_names(metadata, n_classes)

    normalize = plot_cfg.get("normalize")
    if normalize not in (None, "true", "pred", "all"):
        raise ValueError(f"normalize must be one of None,'true','pred','all'; got {normalize!r}")
    cmap = str(plot_cfg.get("cmap", "Blues"))
    annot = bool(plot_cfg.get("annot", True))
    show_counts = bool(plot_cfg.get("show_raw_counts", normalize is not None))
    show_colorbar = _resolve_show_colorbar(plot_cfg, n_classes, annot)
    class_name_case = plot_cfg.get("class_name_case", "title" if n_classes == 2 else None)
    normalization_note = bool(plot_cfg.get("normalization_note", normalize is not None))
    note_text = plot_cfg.get("normalization_note_text")
    cell_fontsize = plot_cfg.get("cell_fontsize")
    tick_fontsize = plot_cfg.get("tick_fontsize")
    separator_linewidth = float(plot_cfg.get("separator_linewidth", 1.0))
    vmin = float(plot_cfg.get("vmin", 0.0))
    vmax = float(plot_cfg.get("vmax", 1.0))
    percent_decimals = int(plot_cfg.get("percent_decimals", 1))

    cm_raw = confusion_matrix(
        df["y_true"].to_numpy(dtype=int),
        df["y_pred"].to_numpy(dtype=int),
        labels=labels,
        normalize=None,
    )
    if ax is None:
        w, h = figsize_inches(style)
        side = min(w, h) * 1.05
        fig, ax = plt.subplots(figsize=(side, side))
    else:
        fig = ax.figure

    display_names = _display_class_names(names, class_name_case)
    cm, denominators = _draw_confusion_matrix_from_counts(
        cm_raw,
        display_names,
        normalize=normalize,
        ax=ax,
        cmap=cmap,
        annot=annot,
        show_counts=show_counts,
        show_colorbar=show_colorbar,
        xlabel=str(plot_cfg.get("xlabel", "Predicted label")),
        ylabel=str(plot_cfg.get("ylabel", "True label")),
        normalization_note=normalization_note,
        note_text=str(note_text) if note_text is not None else None,
        cell_fontsize=float(cell_fontsize) if cell_fontsize is not None else None,
        tick_fontsize=float(tick_fontsize) if tick_fontsize is not None else None,
        separator_linewidth=separator_linewidth,
        vmin=vmin,
        vmax=vmax,
        percent_decimals=percent_decimals,
    )

    metrics = {
        "n_classes": n_classes,
        "support": int(len(df)),
        "matrix": cm.tolist(),
        "matrix_counts": cm_raw.tolist(),
        "matrix_denominators": denominators.astype(int).tolist(),
        "normalize": normalize,
        "class_names": display_names,
    }
    return PlotResult(fig=fig, ax=ax, metrics=metrics)


__all__ = ["plot_confusion_matrix", "plot_row_normalized_confusion_matrix"]
