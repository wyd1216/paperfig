"""Bar plot of headline classification metrics across groups."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from paperfig.classification.colors import assign_group_colors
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


_METRIC_LABELS = {
    "accuracy": "Accuracy",
    "balanced_accuracy": "Balanced acc.",
    "f1": "F1",
    "precision": "Precision",
    "recall": "Recall",
    "roc_auc": "ROC AUC",
}


def _compute_metric(name: str, y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray, pos_idx: int) -> float:
    if name == "accuracy":
        return float(accuracy_score(y_true, y_pred))
    if name == "balanced_accuracy":
        return float(balanced_accuracy_score(y_true, y_pred))
    if name == "f1":
        if len(np.unique(y_true)) <= 2:
            return float(f1_score(y_true, y_pred, pos_label=pos_idx, zero_division=0))
        return float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    if name == "precision":
        return float(precision_score(y_true, y_pred, pos_label=pos_idx, zero_division=0))
    if name == "recall":
        return float(recall_score(y_true, y_pred, pos_label=pos_idx, zero_division=0))
    if name == "roc_auc":
        if len(np.unique(y_true)) < 2:
            return float("nan")
        bin_y = (y_true == pos_idx).astype(int)
        return float(roc_auc_score(bin_y, y_score))
    raise ValueError(f"Unknown metric {name!r}")


@register("metric_barplot")
def plot_metric_barplot(
    df: "pd.DataFrame",
    plot_cfg: dict,
    *,
    style: "DictConfig",
    metadata: "ClassificationMetadata | None" = None,
    ax: "plt.Axes | None" = None,
) -> PlotResult:
    pos_idx = positive_class_index(metadata, plot_cfg, n_prob_cols=n_prob_cols(df))
    group_col = plot_cfg.get("group_col", "split")
    metrics_list: list[str] = list(plot_cfg.get("metrics", ["accuracy", "balanced_accuracy", "f1", "roc_auc"]))
    show_values = bool(plot_cfg.get("show_values", True))
    ylabel = str(plot_cfg.get("ylabel", "Score"))
    ylim = list(plot_cfg.get("ylim", [0.0, 1.05]))
    highlight_group = plot_cfg.get("highlight_group")
    color_overrides = plot_cfg.get("color_overrides") or {}

    groups: list[tuple[str, "pd.DataFrame"]] = list(iter_groups(df, group_col))
    if not groups:
        raise ValueError("No groups to plot for metric_barplot")

    matrix = np.zeros((len(metrics_list), len(groups)))
    for j, (_, sub) in enumerate(groups):
        y_true = sub["y_true"].to_numpy(dtype=int)
        y_pred = sub["y_pred"].to_numpy(dtype=int)
        y_score = positive_score(sub, pos_idx)
        for i, m in enumerate(metrics_list):
            matrix[i, j] = _compute_metric(m, y_true, y_pred, y_score, pos_idx)

    if ax is None:
        fig, ax = new_figure(style, width="1_5")
    else:
        fig = ax.figure

    group_labels = [str(g[0]) for g in groups]
    color_map = assign_group_colors(
        group_labels,
        overrides=color_overrides,
        highlight_group=highlight_group,
    )
    n_groups = len(groups)
    n_metrics = len(metrics_list)
    bar_width = 0.8 / max(n_groups, 1)
    x = np.arange(n_metrics)

    for j, label in enumerate(group_labels):
        offset = (j - (n_groups - 1) / 2) * bar_width
        bars = ax.bar(
            x + offset, matrix[:, j],
            width=bar_width, color=color_map[label], label=label, edgecolor="white", linewidth=0.4,
        )
        if show_values:
            for rect, value in zip(bars, matrix[:, j]):
                if np.isnan(value):
                    continue
                ax.text(
                    rect.get_x() + rect.get_width() / 2.0,
                    rect.get_height() + 0.01,
                    f"{value:.2f}",
                    ha="center", va="bottom", fontsize=6,
                )

    ax.set_xticks(x)
    ax.set_xticklabels([_METRIC_LABELS.get(m, m) for m in metrics_list])
    ax.set_ylabel(ylabel)
    ax.set_ylim(*ylim)
    ax.legend(
        title=group_col,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=min(n_groups, 6),
        frameon=False,
        borderaxespad=0.0,
    )
    fig.tight_layout()

    metrics_dict = {
        "group_col": group_col,
        "groups": [g[0] for g in groups],
        "values": {m: matrix[i, :].tolist() for i, m in enumerate(metrics_list)},
    }
    return PlotResult(fig=fig, ax=ax, metrics=metrics_dict)
