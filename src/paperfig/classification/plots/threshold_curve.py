"""Threshold-performance curve: metrics vs decision threshold (single model)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from paperfig.classification.colors import default_curve_palette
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


_AVAILABLE = ("sensitivity", "specificity", "precision", "f1", "accuracy", "youden")
_LABELS = {
    "sensitivity": "Sensitivity",
    "specificity": "Specificity",
    "precision": "Precision",
    "f1": "F1",
    "accuracy": "Accuracy",
    "youden": "Youden J",
}


def _compute(metric: str, y_true: np.ndarray, y_score: np.ndarray, t: float) -> float:
    pred = (y_score >= t).astype(int)
    tp = int(np.sum((pred == 1) & (y_true == 1)))
    tn = int(np.sum((pred == 0) & (y_true == 0)))
    fp = int(np.sum((pred == 1) & (y_true == 0)))
    fn = int(np.sum((pred == 0) & (y_true == 1)))
    sens = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    n = tp + tn + fp + fn
    if metric == "sensitivity":
        return sens
    if metric == "specificity":
        return spec
    if metric == "precision":
        return prec
    if metric == "accuracy":
        return (tp + tn) / n if n else 0.0
    if metric == "f1":
        return (2 * prec * sens / (prec + sens)) if (prec + sens) else 0.0
    if metric == "youden":
        return sens + spec - 1.0
    raise ValueError(f"Unknown metric {metric!r}")


@register("threshold_curve")
def plot_threshold_curve(
    df: "pd.DataFrame",
    plot_cfg: dict,
    *,
    style: "DictConfig",
    metadata: "ClassificationMetadata | None" = None,
    ax: "plt.Axes | None" = None,
) -> PlotResult:
    pos_idx = positive_class_index(metadata, plot_cfg, n_prob_cols=n_prob_cols(df))
    requested = list(plot_cfg.get("metrics", ["sensitivity", "specificity", "f1", "youden"]))
    metrics_list = [m for m in requested if m in _AVAILABLE]
    if not metrics_list:
        raise ValueError(f"No supported threshold metrics in {requested!r}")
    n_steps = int(plot_cfg.get("n_steps", 101))
    show_default_threshold = bool(plot_cfg.get("show_default_threshold", True))
    default_threshold = float(plot_cfg.get("default_threshold", 0.5))

    thresholds = np.linspace(0.0, 1.0, n_steps)
    y_true = (df["y_true"].to_numpy(dtype=int) == pos_idx).astype(int)
    y_score = positive_score(df, pos_idx)

    if ax is None:
        fig, ax = new_figure(style)
    else:
        fig = ax.figure

    palette = default_curve_palette()
    series: dict[str, list[float]] = {}
    for i, m in enumerate(metrics_list):
        values = [_compute(m, y_true, y_score, float(t)) for t in thresholds]
        series[m] = values
        ax.plot(thresholds, values, color=palette[i % len(palette)], linewidth=1.4, label=_LABELS[m])

    if show_default_threshold and 0.0 < default_threshold < 1.0:
        ax.axvline(default_threshold, color="#666666", linestyle=":", linewidth=0.8, label=f"t={default_threshold:.2f}")

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.005)
    ax.set_xlabel(str(plot_cfg.get("xlabel", "Decision threshold")))
    ax.set_ylabel(str(plot_cfg.get("ylabel", "Score")))
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=min(len(metrics_list) + 1, 4),
              frameon=False, borderaxespad=0.0)
    fig.tight_layout()

    # Best threshold by Youden's J
    j_values = np.array([_compute("youden", y_true, y_score, float(t)) for t in thresholds])
    best_idx = int(np.argmax(j_values))
    best_t = float(thresholds[best_idx])

    metrics_dict = {
        "positive_class": pos_idx,
        "thresholds": thresholds.tolist(),
        "metrics": {m: series[m] for m in metrics_list},
        "default_threshold": default_threshold,
        "best_threshold_youden": best_t,
        "best_youden_value": float(j_values[best_idx]),
    }
    return PlotResult(fig=fig, ax=ax, metrics=metrics_dict)
