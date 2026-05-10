"""Grouped confusion matrices for side-by-side classification ablations."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from sklearn.metrics import confusion_matrix

from paperfig.classification.plots._common import class_label_names, n_prob_cols
from paperfig.classification.plots.confusion_matrix import (
    _display_class_names,
    _draw_confusion_matrix_from_counts,
)
from paperfig.classification.registry import register
from paperfig.classification.style import figsize_inches
from paperfig.classification.utils import PlotResult

if TYPE_CHECKING:
    import matplotlib.pyplot as plt
    import pandas as pd
    from omegaconf import DictConfig

    from paperfig.classification.metadata import ClassificationMetadata


def _short_condition(label: str) -> str:
    parts = str(label).split()
    if parts and parts[0].startswith("P") and parts[0][1:].isdigit():
        return parts[0]
    return str(label)


def _condition_title(label: str, title_map: dict[str, str]) -> str:
    label = str(label)
    return str(title_map.get(label, _short_condition(label)))


def _ordered_groups(df: "pd.DataFrame", group_col: str, group_order: list[str] | None) -> list[str]:
    present = [str(v) for v in df[group_col].dropna().astype(str).unique()]
    if not group_order:
        return sorted(present)
    ordered = [str(g) for g in group_order if str(g) in present]
    remaining = sorted(g for g in present if g not in ordered)
    return ordered + remaining


@register("grouped_confusion_matrices")
def plot_grouped_confusion_matrices(
    df: "pd.DataFrame",
    plot_cfg: dict,
    *,
    style: "DictConfig",
    metadata: "ClassificationMetadata | None" = None,
    ax: "plt.Axes | None" = None,
) -> PlotResult:
    import matplotlib.pyplot as plt

    if ax is not None:
        raise ValueError("grouped_confusion_matrices creates multiple axes; pass ax=None")

    group_col = str(plot_cfg.get("group_col", "model_name"))
    if group_col not in df.columns:
        raise KeyError(f"Missing group column {group_col!r}")
    group_order_cfg = plot_cfg.get("group_order")
    group_order = list(group_order_cfg) if group_order_cfg else None
    groups = _ordered_groups(df, group_col, group_order)
    if not groups:
        raise ValueError("No groups available for grouped confusion matrices.")

    n_classes = n_prob_cols(df)
    labels = list(range(n_classes))
    names = _display_class_names(
        class_label_names(metadata, n_classes),
        plot_cfg.get("class_name_case", "title" if n_classes == 2 else None),
    )
    normalize = plot_cfg.get("normalize", "true")
    n_cols = int(plot_cfg.get("n_cols", min(4, len(groups))))
    n_cols = max(1, min(n_cols, len(groups)))
    n_rows = int(np.ceil(len(groups) / n_cols))
    figure_width = plot_cfg.get("figure_width", "double")
    figure_height = plot_cfg.get("figure_height")
    w, h = figsize_inches(style, width=figure_width)
    if figure_height is not None:
        h = float(figure_height)
    else:
        h = max(1.8, 1.75 * n_rows)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(w, h), squeeze=False)
    metrics: dict[str, object] = {
        "group_col": group_col,
        "normalize": normalize,
        "groups": [],
    }
    label_fontsize = float(plot_cfg.get("label_fontsize", 6.0))
    global_label_fontsize = float(plot_cfg.get("global_label_fontsize", label_fontsize))
    title_fontsize = float(plot_cfg.get("title_fontsize", 7.0))
    percent_decimals = int(plot_cfg.get("percent_decimals", 1))
    title_map = dict(plot_cfg.get("group_title_map") or {})
    global_xlabel = str(plot_cfg.get("global_xlabel", ""))
    global_ylabel = str(plot_cfg.get("global_ylabel", ""))
    global_xlabel_y = float(plot_cfg.get("global_xlabel_y", 0.06))
    global_ylabel_x = float(plot_cfg.get("global_ylabel_x", 0.02))
    layout_bottom = float(plot_cfg.get("layout_bottom", 0.12 if global_xlabel else 0.05))
    layout_left = float(plot_cfg.get("layout_left", 0.055 if global_ylabel else 0.02))

    for idx, group in enumerate(groups):
        r = idx // n_cols
        c = idx % n_cols
        panel_ax = axes[r, c]
        sub = df[df[group_col].astype(str) == str(group)]
        cm_raw = confusion_matrix(
            sub["y_true"].to_numpy(dtype=int),
            sub["y_pred"].to_numpy(dtype=int),
            labels=labels,
            normalize=None,
        )
        cm, denominators = _draw_confusion_matrix_from_counts(
            cm_raw,
            names,
            normalize=normalize,
            ax=panel_ax,
            cmap=str(plot_cfg.get("cmap", "Blues")),
            annot=bool(plot_cfg.get("annot", True)),
            show_counts=bool(plot_cfg.get("show_raw_counts", True)),
            show_colorbar=bool(plot_cfg.get("show_colorbar", False)),
            xlabel=str(plot_cfg.get("xlabel", "Predicted label")),
            ylabel=str(plot_cfg.get("ylabel", "True label")),
            normalization_note=False,
            note_text=None,
            cell_fontsize=float(plot_cfg.get("cell_fontsize", 6.0)),
            tick_fontsize=float(plot_cfg.get("tick_fontsize", 6.0)),
            separator_linewidth=float(plot_cfg.get("separator_linewidth", 0.8)),
            vmin=float(plot_cfg.get("vmin", 0.0)),
            vmax=float(plot_cfg.get("vmax", 1.0)),
            percent_decimals=percent_decimals,
        )
        panel_ax.set_title(_condition_title(group, title_map), pad=3, fontsize=title_fontsize)
        panel_ax.xaxis.label.set_size(label_fontsize)
        panel_ax.yaxis.label.set_size(label_fontsize)
        if c != 0:
            panel_ax.set_ylabel("")
            panel_ax.set_yticklabels([])
        if r != n_rows - 1:
            panel_ax.set_xlabel("")
            panel_ax.set_xticklabels([])
        metrics["groups"].append(
            {
                "label": group,
                "short_label": _short_condition(group),
                "support": int(len(sub)),
                "matrix_counts": cm_raw.tolist(),
                "matrix": cm.tolist(),
                "matrix_denominators": denominators.astype(int).tolist(),
            }
        )

    for idx in range(len(groups), n_rows * n_cols):
        axes[idx // n_cols, idx % n_cols].axis("off")

    if global_xlabel:
        fig.supxlabel(global_xlabel, fontsize=global_label_fontsize, y=global_xlabel_y)
    if global_ylabel:
        fig.supylabel(global_ylabel, fontsize=global_label_fontsize, x=global_ylabel_x)

    fig.tight_layout(rect=(layout_left, layout_bottom, 1.0, 1.0), pad=0.25, w_pad=0.5, h_pad=0.5)
    return PlotResult(fig=fig, ax=axes.flat[0], metrics=metrics)


__all__ = ["plot_grouped_confusion_matrices"]
