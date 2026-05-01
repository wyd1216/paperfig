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


def _dynamic_pr_ylim(
    curves: list[dict],
    prevalence: float,
    *,
    y_min: float | None,
    y_max: float | None,
    margin_fraction: float,
    y_min_floor: float,
    y_min_ceiling: float,
) -> tuple[float, float]:
    values: list[float] = [float(prevalence)]
    for curve in curves:
        precision = np.asarray(curve["precision"], dtype=float)
        values.extend(float(v) for v in precision[np.isfinite(precision)])
    if not values:
        return (0.0 if y_min is None else y_min, 1.02 if y_max is None else y_max)

    data_min = min(values)
    data_max = max(values)
    span = max(data_max - data_min, 0.05)
    lower = max(y_min_floor, data_min - span * margin_fraction)
    lower = min(lower, y_min_ceiling)
    upper = min(1.02, max(1.0, data_max + span * margin_fraction))
    if y_min is not None:
        lower = float(y_min)
    if y_max is not None:
        upper = float(y_max)
    if lower >= upper:
        lower = max(0.0, upper - 0.05)
    return lower, upper


def _draw_pr_curves(
    ax: "plt.Axes",
    curves: list[dict],
    *,
    color_map: dict[str, str],
    highlight_group: str | None,
    step_where: str,
) -> None:
    for curve in curves:
        color = color_map.get(curve["label"]) or color_map.get("")
        lw = linewidth_for(curve["label"], highlight_group)
        legend = (
            f"{curve['label']}: AP {curve['ap']:.3f}"
            if curve["label"]
            else f"AP {curve['ap']:.3f}"
        )
        recall = np.asarray(curve["recall"], dtype=float)[::-1]
        precision = np.asarray(curve["precision"], dtype=float)[::-1]
        ax.step(recall, precision, where=step_where, color=color, linewidth=lw, label=legend)


def _legend_bbox(value) -> tuple[float, ...] | None:
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped or stripped.lower() == "null":
            return None
    return tuple(float(v) for v in value)


def _add_pr_inset(
    ax: "plt.Axes",
    curves: list[dict],
    *,
    color_map: dict[str, str],
    highlight_group: str | None,
    prevalence: float,
    step_where: str,
    plot_cfg: dict,
) -> None:
    if not curves:
        return
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes

    inset = inset_axes(
        ax,
        width=str(plot_cfg.get("inset_width", "42%")),
        height=str(plot_cfg.get("inset_height", "42%")),
        loc=str(plot_cfg.get("inset_loc", "lower left")),
        borderpad=float(plot_cfg.get("inset_borderpad", 1.0)),
    )
    _draw_pr_curves(
        inset,
        curves,
        color_map=color_map,
        highlight_group=highlight_group,
        step_where=step_where,
    )
    inset.axhline(
        prevalence,
        **overall_reference_kwargs(color="#777777", alpha=0.65, label="_nolegend_"),
    )
    inset.set_xlim(float(plot_cfg.get("inset_xlim_min", 0.7)), 1.0)
    y0, y1 = _dynamic_pr_ylim(
        curves,
        prevalence,
        y_min=plot_cfg.get("inset_y_min"),
        y_max=plot_cfg.get("inset_y_max"),
        margin_fraction=float(plot_cfg.get("y_margin_fraction", 0.08)),
        y_min_floor=float(plot_cfg.get("y_min_floor", 0.0)),
        y_min_ceiling=float(plot_cfg.get("y_min_ceiling", 0.95)),
    )
    inset.set_ylim(y0, y1)
    inset.tick_params(labelsize=float(plot_cfg.get("inset_tick_fontsize", 5.5)))
    inset.set_xlabel("")
    inset.set_ylabel("")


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
    legend_fontsize = plot_cfg.get("legend_fontsize")
    legend_bbox_to_anchor = _legend_bbox(plot_cfg.get("legend_bbox_to_anchor"))
    legend_ncol = plot_cfg.get("legend_ncol")
    xlabel = str(plot_cfg.get("xlabel", "Recall"))
    ylabel = str(plot_cfg.get("ylabel", "Precision"))
    highlight_group = plot_cfg.get("highlight_group")
    color_overrides = plot_cfg.get("color_overrides") or {}
    step_where = str(plot_cfg.get("step_where", "post"))
    y_min = plot_cfg.get("y_min")
    y_max = plot_cfg.get("y_max")
    y_margin_fraction = float(plot_cfg.get("y_margin_fraction", 0.08))
    y_min_floor = float(plot_cfg.get("y_min_floor", 0.0))
    y_min_ceiling = float(plot_cfg.get("y_min_ceiling", 0.95))
    show_inset = bool(plot_cfg.get("show_inset", False))
    equal_aspect = bool(plot_cfg.get("equal_aspect", False))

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
    _draw_pr_curves(
        ax,
        curves,
        color_map=color_map,
        highlight_group=highlight_group,
        step_where=step_where,
    )

    if show_baseline:
        ax.axhline(
            overall_prevalence,
            label=f"Positive prevalence ({overall_prevalence:.3f})",
            **overall_reference_kwargs(color="#777777", alpha=0.75),
        )

    y_lim = _dynamic_pr_ylim(
        curves,
        overall_prevalence,
        y_min=float(y_min) if y_min is not None else None,
        y_max=float(y_max) if y_max is not None else None,
        margin_fraction=y_margin_fraction,
        y_min_floor=y_min_floor,
        y_min_ceiling=y_min_ceiling,
    )

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(*y_lim)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if equal_aspect:
        ax.set_aspect("equal", adjustable="box")
    if curves:
        legend_kwargs: dict = {"frameon": False}
        if legend_fontsize is not None:
            legend_kwargs["fontsize"] = legend_fontsize
        if legend_bbox_to_anchor is not None:
            legend_kwargs["bbox_to_anchor"] = legend_bbox_to_anchor
            legend_kwargs["borderaxespad"] = 0.0
        if legend_ncol is not None:
            legend_kwargs["ncol"] = int(legend_ncol)
        ax.legend(loc=legend_loc, **legend_kwargs)
        if legend_bbox_to_anchor is not None:
            fig.tight_layout()
    if show_inset:
        _add_pr_inset(
            ax,
            curves,
            color_map=color_map,
            highlight_group=highlight_group,
            prevalence=overall_prevalence,
            step_where=step_where,
            plot_cfg=plot_cfg,
        )

    metrics = {
        "positive_class": pos_idx,
        "prevalence": overall_prevalence,
        "n_curves": len(curves),
        "step_where": step_where,
        "y_lim": list(y_lim),
        "equal_aspect": equal_aspect,
        "curves": [{"label": c["label"], "ap": c["ap"]} for c in curves],
    }
    return PlotResult(fig=fig, ax=ax, metrics=metrics)
