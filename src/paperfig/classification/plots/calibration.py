"""Calibration (reliability) curve plot."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss

from paperfig.classification.colors import (
    assign_group_colors,
    linewidth_for,
    perfect_calibration_kwargs,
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


@register("calibration")
def plot_calibration(
    df: "pd.DataFrame",
    plot_cfg: dict,
    *,
    style: "DictConfig",
    metadata: "ClassificationMetadata | None" = None,
    ax: "plt.Axes | None" = None,
) -> PlotResult:
    pos_idx = positive_class_index(metadata, plot_cfg, n_prob_cols=n_prob_cols(df))
    group_col = plot_cfg.get("group_col")
    n_bins = int(plot_cfg.get("n_bins", 10))
    strategy = str(plot_cfg.get("strategy", "quantile"))
    show_brier = bool(plot_cfg.get("show_brier", True))
    legend_loc = str(plot_cfg.get("legend_loc", "upper left"))
    highlight_group = plot_cfg.get("highlight_group")
    color_overrides = plot_cfg.get("color_overrides") or {}

    if ax is None:
        fig, ax = new_figure(style)
    else:
        fig = ax.figure

    curves = []
    for label, sub in iter_groups(df, group_col):
        if sub.empty:
            continue
        y_true = (sub["y_true"].to_numpy(dtype=int) == pos_idx).astype(int)
        if len(np.unique(y_true)) < 2:
            continue
        y_score = positive_score(sub, pos_idx)
        try:
            frac_pos, mean_pred = calibration_curve(
                y_true, y_score, n_bins=n_bins, strategy=strategy,
            )
        except ValueError:
            continue
        brier = float(brier_score_loss(y_true, y_score))
        curves.append({"label": label, "x": mean_pred, "y": frac_pos, "brier": brier})

    color_map = assign_group_colors(
        [c["label"] for c in curves],
        overrides=color_overrides,
        highlight_group=highlight_group,
    )
    for c in curves:
        color = color_map.get(c["label"]) or color_map.get("")
        lw = linewidth_for(c["label"], highlight_group)
        legend = (
            f"{c['label']}: Brier {c['brier']:.3f}"
            if show_brier and c["label"]
            else (f"Brier {c['brier']:.3f}" if show_brier else c["label"])
        )
        ax.plot(c["x"], c["y"], "o-", color=color, linewidth=lw, markersize=3.5, label=legend)

    ax.plot([0, 1], [0, 1], **perfect_calibration_kwargs())
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.005)
    ax.set_xlabel(str(plot_cfg.get("xlabel", "Mean predicted probability")))
    ax.set_ylabel(str(plot_cfg.get("ylabel", "Fraction of positives")))
    ax.set_aspect("equal", adjustable="box")
    if curves:
        ax.legend(loc=legend_loc)

    metrics = {
        "positive_class": pos_idx,
        "n_bins": n_bins,
        "strategy": strategy,
        "curves": [{"label": c["label"], "brier": c["brier"]} for c in curves],
    }
    return PlotResult(fig=fig, ax=ax, metrics=metrics)
