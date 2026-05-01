"""Score distribution: histogram of positive-class probability split by true label."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from paperfig.classification.colors import (
    HIGHLIGHT_COLOR,
    assign_group_colors,
)
from paperfig.classification.plots._common import (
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


@register("score_distribution")
def plot_score_distribution(
    df: "pd.DataFrame",
    plot_cfg: dict,
    *,
    style: "DictConfig",
    metadata: "ClassificationMetadata | None" = None,
    ax: "plt.Axes | None" = None,
) -> PlotResult:
    pos_idx = positive_class_index(metadata, plot_cfg, n_prob_cols=n_prob_cols(df))
    n_bins = int(plot_cfg.get("n_bins", 30))
    show_threshold = bool(plot_cfg.get("show_threshold", True))
    threshold = float(plot_cfg.get("threshold", 0.5))
    pos_label = str(plot_cfg.get("positive_label", "Positive"))
    neg_label = str(plot_cfg.get("negative_label", "Negative"))

    if ax is None:
        fig, ax = new_figure(style)
    else:
        fig = ax.figure

    y_true = df["y_true"].to_numpy(dtype=int)
    y_score = positive_score(df, pos_idx)
    pos_scores = y_score[y_true == pos_idx]
    neg_scores = y_score[y_true != pos_idx]

    color_map = assign_group_colors([neg_label, pos_label], highlight_group=pos_label)
    pos_color = HIGHLIGHT_COLOR
    neg_color = color_map.get(neg_label, "#D55E00")

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ax.hist(neg_scores, bins=bins, alpha=0.55, color=neg_color, label=f"{neg_label} (n={len(neg_scores)})", edgecolor="white", linewidth=0.3)
    ax.hist(pos_scores, bins=bins, alpha=0.55, color=pos_color, label=f"{pos_label} (n={len(pos_scores)})", edgecolor="white", linewidth=0.3)

    if show_threshold and 0.0 < threshold < 1.0:
        ax.axvline(threshold, color="#666666", linestyle=":", linewidth=0.9, label=f"threshold={threshold:.2f}")

    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel(str(plot_cfg.get("xlabel", "Predicted probability (positive class)")))
    ax.set_ylabel(str(plot_cfg.get("ylabel", "Count")))
    ax.legend(loc="upper center", frameon=False)

    metrics = {
        "positive_class": pos_idx,
        "n_positive": int(len(pos_scores)),
        "n_negative": int(len(neg_scores)),
        "threshold": threshold,
        "mean_score_positive": float(np.mean(pos_scores)) if len(pos_scores) else None,
        "mean_score_negative": float(np.mean(neg_scores)) if len(neg_scores) else None,
    }
    return PlotResult(fig=fig, ax=ax, metrics=metrics)
