"""Decision curve analysis (net benefit vs threshold).

Computes net benefit at thresholds in [0, 1):
    NB(t) = TP/N - FP/N * t/(1 - t)

Reference baselines:
- "treat all": NB = prevalence - (1 - prevalence) * t/(1-t)
- "treat none": NB = 0
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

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


def _net_benefit(y_true: np.ndarray, y_score: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    n = len(y_true)
    out = np.zeros_like(thresholds, dtype=float)
    for i, t in enumerate(thresholds):
        pred = y_score >= t
        tp = int(np.sum(pred & (y_true == 1)))
        fp = int(np.sum(pred & (y_true == 0)))
        if t >= 0.999:
            out[i] = float("nan")
            continue
        out[i] = (tp / n) - (fp / n) * (t / (1.0 - t))
    return out


def _treat_all(prevalence: float, thresholds: np.ndarray) -> np.ndarray:
    out = np.empty_like(thresholds, dtype=float)
    for i, t in enumerate(thresholds):
        if t >= 0.999:
            out[i] = float("nan")
        else:
            out[i] = prevalence - (1.0 - prevalence) * (t / (1.0 - t))
    return out


@register("decision_curve")
def plot_decision_curve(
    df: "pd.DataFrame",
    plot_cfg: dict,
    *,
    style: "DictConfig",
    metadata: "ClassificationMetadata | None" = None,
    ax: "plt.Axes | None" = None,
) -> PlotResult:
    pos_idx = positive_class_index(metadata, plot_cfg, n_prob_cols=n_prob_cols(df))
    group_col = plot_cfg.get("group_col")
    t_min = float(plot_cfg.get("threshold_min", 0.0))
    t_max = float(plot_cfg.get("threshold_max", 0.95))
    n_steps = int(plot_cfg.get("n_steps", 96))
    show_baselines = bool(plot_cfg.get("show_baselines", True))
    legend_loc = str(plot_cfg.get("legend_loc", "upper right"))
    highlight_group = plot_cfg.get("highlight_group")
    color_overrides = plot_cfg.get("color_overrides") or {}

    thresholds = np.linspace(t_min, t_max, n_steps)
    if ax is None:
        fig, ax = new_figure(style)
    else:
        fig = ax.figure

    curves = []
    overall_prev = float((df["y_true"] == pos_idx).mean()) if len(df) else 0.0

    for label, sub in iter_groups(df, group_col):
        if sub.empty or len(np.unique(sub["y_true"])) < 2:
            continue
        y_true = (sub["y_true"].to_numpy(dtype=int) == pos_idx).astype(int)
        y_score = positive_score(sub, pos_idx)
        nb = _net_benefit(y_true, y_score, thresholds)
        curves.append({"label": label, "thresholds": thresholds, "nb": nb})

    color_map = assign_group_colors(
        [c["label"] for c in curves],
        overrides=color_overrides,
        highlight_group=highlight_group,
    )
    for c in curves:
        color = color_map.get(c["label"]) or color_map.get("")
        lw = linewidth_for(c["label"], highlight_group)
        ax.plot(c["thresholds"], c["nb"], color=color, linewidth=lw, label=c["label"] or "Model")

    if show_baselines:
        ax.plot(thresholds, _treat_all(overall_prev, thresholds), label="Treat all",
                **overall_reference_kwargs())
        ax.axhline(0.0, color="#999999", linestyle=":", linewidth=0.8, label="Treat none")

    ax.set_xlim(t_min, t_max)
    ax.set_xlabel(str(plot_cfg.get("xlabel", "Threshold probability")))
    ax.set_ylabel(str(plot_cfg.get("ylabel", "Net benefit")))
    if curves:
        ax.legend(loc=legend_loc, frameon=False)

    metrics = {
        "positive_class": pos_idx,
        "prevalence": overall_prev,
        "n_curves": len(curves),
        "thresholds": thresholds.tolist(),
        "curves": [
            {"label": c["label"], "net_benefit": c["nb"].tolist()}
            for c in curves
        ],
    }
    return PlotResult(fig=fig, ax=ax, metrics=metrics)
