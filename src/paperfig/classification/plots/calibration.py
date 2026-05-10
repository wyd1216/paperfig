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


def _short_condition(label: str) -> str:
    parts = str(label).split()
    if parts and parts[0].startswith("P") and parts[0][1:].isdigit():
        return parts[0]
    return str(label)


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
    legend_mode = str(plot_cfg.get("legend_mode", "inside"))
    legend_ncol = int(plot_cfg.get("legend_ncol", 1))
    legend_fontsize = plot_cfg.get("legend_fontsize")
    legend_label_form = str(plot_cfg.get("legend_label_form", "full"))
    legend_frame = plot_cfg.get("legend_frame")
    legend_frame_alpha = float(plot_cfg.get("legend_frame_alpha", 0.9))
    legend_handlelength = float(plot_cfg.get("legend_handlelength", 1.5))
    legend_borderpad = float(plot_cfg.get("legend_borderpad", 0.35))
    legend_labelspacing = float(plot_cfg.get("legend_labelspacing", 0.35))
    legend_markerscale = float(plot_cfg.get("legend_markerscale", 1.0))
    highlight_group = plot_cfg.get("highlight_group")
    color_overrides = plot_cfg.get("color_overrides") or {}
    figure_width = plot_cfg.get("figure_width")
    figure_height = plot_cfg.get("figure_height")
    markersize = float(plot_cfg.get("markersize", 3.5))
    markeredgewidth = float(plot_cfg.get("markeredgewidth", 0.0))

    if ax is None:
        fig, ax = new_figure(style, width=figure_width)
    else:
        fig = ax.figure
    if figure_height is not None:
        w, _ = fig.get_size_inches()
        fig.set_size_inches(w, float(figure_height), forward=True)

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
        display_label = (
            _short_condition(c["label"]) if legend_label_form == "short" else c["label"]
        )
        if show_brier and display_label:
            legend = f"{display_label}: Brier {c['brier']:.3f}"
        elif show_brier:
            legend = f"Brier {c['brier']:.3f}"
        else:
            legend = display_label
        ax.plot(
            c["x"],
            c["y"],
            "o-",
            color=color,
            linewidth=lw,
            markersize=markersize,
            markeredgewidth=markeredgewidth,
            label=legend,
        )

    ax.plot([0, 1], [0, 1], **perfect_calibration_kwargs())
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.005)
    ax.set_xlabel(str(plot_cfg.get("xlabel", "Mean predicted probability")))
    ax.set_ylabel(str(plot_cfg.get("ylabel", "Fraction of positives")))
    ax.set_aspect("equal", adjustable="box")
    if curves:
        if legend_frame is None:
            frameon = legend_mode not in ("outside_right", "outside_top", "none")
        else:
            frameon = bool(legend_frame)
        legend_kwargs = {
            "loc": legend_loc,
            "ncol": legend_ncol,
            "fontsize": float(legend_fontsize) if legend_fontsize is not None else None,
            "frameon": frameon,
            "handlelength": legend_handlelength,
            "borderpad": legend_borderpad,
            "labelspacing": legend_labelspacing,
            "markerscale": legend_markerscale,
        }
        legend_kwargs = {k: v for k, v in legend_kwargs.items() if v is not None}
        if legend_mode == "outside_right":
            legend = ax.legend(
                bbox_to_anchor=(1.02, 0.5),
                loc="center left",
                **{k: v for k, v in legend_kwargs.items() if k != "loc"},
            )
        elif legend_mode == "outside_top":
            legend = ax.legend(
                bbox_to_anchor=(0.5, 1.18),
                loc="lower center",
                **{k: v for k, v in legend_kwargs.items() if k != "loc"},
            )
        elif legend_mode != "none":
            legend = ax.legend(**legend_kwargs)
        else:
            legend = None
        if legend is not None and frameon:
            legend.get_frame().set_facecolor("white")
            legend.get_frame().set_alpha(legend_frame_alpha)
            legend.get_frame().set_edgecolor("#DDDDDD")
            legend.get_frame().set_linewidth(0.4)

    metrics = {
        "positive_class": pos_idx,
        "n_bins": n_bins,
        "strategy": strategy,
        "curves": [{"label": c["label"], "brier": c["brier"]} for c in curves],
    }
    return PlotResult(fig=fig, ax=ax, metrics=metrics)
