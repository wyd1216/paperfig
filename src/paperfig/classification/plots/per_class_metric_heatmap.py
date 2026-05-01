"""Per-class metric heatmap (multiclass diagnostic for a single model).

Rows = classes (one-vs-rest), columns = metrics. Useful when the user has
``class_name`` available or when ``n_classes >= 3``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from paperfig.classification.plots._common import (
    class_label_names,
    n_prob_cols,
)
from paperfig.classification.registry import register
from paperfig.classification.style import figsize_inches
from paperfig.classification.utils import PlotResult

if TYPE_CHECKING:
    import matplotlib.pyplot as plt
    import pandas as pd
    from omegaconf import DictConfig

    from paperfig.classification.metadata import ClassificationMetadata


_METRIC_LABELS = {
    "auc": "AUC",
    "ap": "AP",
    "sensitivity": "Sensitivity",
    "specificity": "Specificity",
    "precision": "Precision",
    "f1": "F1",
}


def _per_class_value(metric: str, y_true_bin: np.ndarray, y_pred_bin: np.ndarray, y_score: np.ndarray) -> float:
    if metric == "auc":
        if len(np.unique(y_true_bin)) < 2:
            return float("nan")
        return float(roc_auc_score(y_true_bin, y_score))
    if metric == "ap":
        if len(np.unique(y_true_bin)) < 2:
            return float("nan")
        return float(average_precision_score(y_true_bin, y_score))
    if metric == "sensitivity":
        return float(recall_score(y_true_bin, y_pred_bin, pos_label=1, zero_division=0))
    if metric == "specificity":
        return float(recall_score(1 - y_true_bin, 1 - y_pred_bin, pos_label=1, zero_division=0))
    if metric == "precision":
        return float(precision_score(y_true_bin, y_pred_bin, pos_label=1, zero_division=0))
    if metric == "f1":
        return float(f1_score(y_true_bin, y_pred_bin, pos_label=1, zero_division=0))
    raise ValueError(f"Unknown metric {metric!r}")


@register("per_class_metric_heatmap")
def plot_per_class_metric_heatmap(
    df: "pd.DataFrame",
    plot_cfg: dict,
    *,
    style: "DictConfig",
    metadata: "ClassificationMetadata | None" = None,
    ax: "plt.Axes | None" = None,
) -> PlotResult:
    import matplotlib.pyplot as plt

    n_classes = n_prob_cols(df)
    names = class_label_names(metadata, n_classes)
    requested = list(plot_cfg.get("metrics", ["auc", "ap", "sensitivity", "specificity", "f1"]))
    metrics_list = [m for m in requested if m in _METRIC_LABELS]
    if not metrics_list:
        raise ValueError(f"No supported per-class metrics in {requested!r}")
    cmap = str(plot_cfg.get("cmap", "Blues"))
    annot = bool(plot_cfg.get("annot", True))
    annot_fmt = str(plot_cfg.get("annot_fmt", ".2f"))

    y_true = df["y_true"].to_numpy(dtype=int)
    y_pred = df["y_pred"].to_numpy(dtype=int)

    matrix = np.zeros((n_classes, len(metrics_list)))
    for i in range(n_classes):
        y_true_bin = (y_true == i).astype(int)
        y_pred_bin = (y_pred == i).astype(int)
        score_col = f"prob_{i}"
        if score_col not in df.columns:
            raise KeyError(f"Missing probability column {score_col!r} for class {i}")
        y_score = df[score_col].to_numpy(dtype=float)
        for j, m in enumerate(metrics_list):
            matrix[i, j] = _per_class_value(m, y_true_bin, y_pred_bin, y_score)

    if ax is None:
        w, h = figsize_inches(style, width="1_5")
        fig, ax = plt.subplots(figsize=(w, max(h, 0.4 * n_classes + 1.0)))
    else:
        fig = ax.figure

    im = ax.imshow(matrix, cmap=cmap, aspect="auto", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(len(metrics_list)))
    ax.set_xticklabels([_METRIC_LABELS[m] for m in metrics_list])
    ax.set_yticks(range(n_classes))
    ax.set_yticklabels(names)
    ax.set_xlabel(str(plot_cfg.get("xlabel", "Metric")))
    ax.set_ylabel(str(plot_cfg.get("ylabel", "Class")))

    if annot:
        for i in range(n_classes):
            for j in range(len(metrics_list)):
                v = matrix[i, j]
                if np.isnan(v):
                    text = "—"
                else:
                    text = format(v, annot_fmt)
                ax.text(
                    j, i, text,
                    ha="center", va="center",
                    color="white" if v > 0.5 else "black",
                    fontsize=plt.rcParams.get("xtick.labelsize", 7),
                )

    metrics_out = {
        "n_classes": n_classes,
        "class_names": names,
        "metrics": metrics_list,
        "values": {names[i]: {m: float(matrix[i, j]) if not np.isnan(matrix[i, j]) else None
                              for j, m in enumerate(metrics_list)}
                   for i in range(n_classes)},
    }
    return PlotResult(fig=fig, ax=ax, metrics=metrics_out)
