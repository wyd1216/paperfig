"""Precision\u2013Recall curve plot."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve

from paperfig.classification.colors import (
    assign_group_colors,
    linewidth_for,
    overall_reference_kwargs,
)
from paperfig.classification.plots._common import (
    iter_groups,
    n_prob_cols,
    positive_class_index,
    positive_score,
)
from paperfig.classification.registry import register
from paperfig.classification.style import new_figure
from paperfig.classification.utils import PlotResult

if TYPE_CHECKING:
    import matplotlib.pyplot as plt
    import pandas as pd
    from omegaconf import DictConfig

    from paperfig.classification.metadata import ClassificationMetadata


@register("pr_curve")
def plot_pr_curve(
    df: "pd.DataFrame",
    plot_cfg: dict,
    *,
    style: "DictConfig",
    metadata: "ClassificationMetadata | None" = None,
    ax: "plt.Axes | None" = None,
) -> PlotResult:
    pos_idx = positive_class_index(metadata, plot_cfg, n_prob_cols=n_prob_cols(df))
    group_col = plot_cfg.get("group_col")
    show_baseline = bool(plot_cfg.get("show_baseline", True))
    max_curves = int(plot_cfg.get("max_curves", 5))
    legend_loc = str(plot_cfg.get("legend_loc", "lower left"))
    xlabel = str(plot_cfg.get("xlabel", "Recall"))
    ylabel = str(plot_cfg.get("ylabel", "Precision"))
    highlight_group = plot_cfg.get("highlight_group")
    color_overrides = plot_cfg.get("color_overrides") or {}

    if ax is None:
        fig, ax = new_figure(style)
    else:
        fig = ax.figure

    curves = []
    overall_prevalence = float(((df["y_true"] == pos_idx).mean()) if len(df) else 0.0)

    for label, sub in iter_groups(df, group_col):
        if sub.empty:
            continue
        y_true = (sub["y_true"].to_numpy(dtype=int) == pos_idx).astype(int)
        if len(np.unique(y_true)) < 2:
            continue
        y_score = positive_score(sub, pos_idx)
        precision, recall, _ = precision_recall_curve(y_true, y_score)
        ap = float(average_precision_score(y_true, y_score))
        curves.append({"label": label, "precision": precision, "recall": recall, "ap": ap})

    curves.sort(key=lambda c: c["ap"], reverse=True)
    if max_curves and len(curves) > max_curves:
        curves = curves[:max_curves]

    color_map = assign_group_colors(
        [c["label"] for c in curves],
        overrides=color_overrides,
        highlight_group=highlight_group,
    )
    for c in curves:
        color = color_map.get(c["label"]) or color_map.get("")
        lw = linewidth_for(c["label"], highlight_group)
        legend = f"{c['label']}: AP {c['ap']:.3f}" if c["label"] else f"AP {c['ap']:.3f}"
        ax.plot(c["recall"], c["precision"], color=color, linewidth=lw, label=legend)

    if show_baseline:
        ax.axhline(overall_prevalence, **overall_reference_kwargs())

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.005)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_aspect("equal", adjustable="box")
    if curves:
        ax.legend(loc=legend_loc)

    metrics = {
        "positive_class": pos_idx,
        "prevalence": overall_prevalence,
        "n_curves": len(curves),
        "curves": [{"label": c["label"], "ap": c["ap"]} for c in curves],
    }
    return PlotResult(fig=fig, ax=ax, metrics=metrics)
