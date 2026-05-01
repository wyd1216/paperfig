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


def _bootstrap_net_benefit_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    thresholds: np.ndarray,
    *,
    n_bootstrap: int,
    level: float,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    if len(y_true) < 5 or n_bootstrap <= 0:
        return None
    rng = np.random.default_rng(random_state)
    draws: list[np.ndarray] = []
    n = len(y_true)
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        nb = _net_benefit(y_true[idx], y_score[idx], thresholds)
        if np.isfinite(nb).any():
            draws.append(nb)
    if not draws:
        return None
    values = np.asarray(draws, dtype=float)
    alpha = (1.0 - level) / 2.0
    lower = np.nanquantile(values, alpha, axis=0)
    upper = np.nanquantile(values, 1.0 - alpha, axis=0)
    return lower, upper


def _treat_all(prevalence: float, thresholds: np.ndarray) -> np.ndarray:
    out = np.empty_like(thresholds, dtype=float)
    for i, t in enumerate(thresholds):
        if t >= 0.999:
            out[i] = float("nan")
        else:
            out[i] = prevalence - (1.0 - prevalence) * (t / (1.0 - t))
    return out


def _finite_values(*arrays: np.ndarray) -> list[float]:
    values: list[float] = []
    for array in arrays:
        arr = np.asarray(array, dtype=float)
        values.extend(float(v) for v in arr[np.isfinite(arr)])
    return values


def _crossing_values(y_a: np.ndarray, y_b: np.ndarray) -> list[float]:
    diff = np.asarray(y_a, dtype=float) - np.asarray(y_b, dtype=float)
    finite = np.isfinite(diff) & np.isfinite(y_a) & np.isfinite(y_b)
    if finite.sum() < 2:
        return []
    values: list[float] = []
    valid_idx = np.where(finite)[0]
    for left, right in zip(valid_idx[:-1], valid_idx[1:]):
        d0 = diff[left]
        d1 = diff[right]
        if d0 == 0 or d1 == 0 or np.sign(d0) != np.sign(d1):
            values.extend([float(y_a[left]), float(y_a[right]), float(y_b[left]), float(y_b[right])])
    return values


def _dynamic_dca_ylim(
    curves: list[dict],
    treat_all: np.ndarray,
    *,
    include_ci: bool,
    y_min: float | None,
    y_max: float | None,
    margin_fraction: float,
    min_span: float,
    baseline_floor: float,
) -> tuple[float, float]:
    treat_none = np.zeros_like(treat_all, dtype=float)
    values: list[float] = [0.0]
    relevant_treat_all = np.where(treat_all >= baseline_floor, treat_all, np.nan)
    values.extend(_finite_values(relevant_treat_all))
    for curve in curves:
        nb = np.asarray(curve["nb"], dtype=float)
        values.extend(_finite_values(nb))
        values.extend(_crossing_values(nb, treat_none))
        values.extend(_crossing_values(nb, treat_all))
        if include_ci and curve.get("ci") is not None:
            low, high = curve["ci"]
            values.extend(_finite_values(low, high))
    if not values:
        lower, upper = -0.02, 0.10
    else:
        data_min = min(values)
        data_max = max(values)
        span = max(data_max - data_min, min_span)
        lower = data_min - span * margin_fraction
        upper = data_max + span * margin_fraction
    if y_min is not None:
        lower = float(y_min)
    if y_max is not None:
        upper = float(y_max)
    if lower >= upper:
        upper = lower + min_span
    return lower, upper


def _count_true_segments(mask: np.ndarray) -> int:
    if mask.size == 0:
        return 0
    padded = np.concatenate([[False], mask.astype(bool), [False]])
    return int(np.sum((~padded[:-1]) & padded[1:]))


def _should_shade_curve(
    label: str,
    *,
    n_curves: int,
    highlight_group: str | None,
    benefit_group: str | None,
) -> bool:
    if benefit_group is not None:
        return str(label) == str(benefit_group)
    if n_curves == 1:
        return True
    return highlight_group is not None and str(label) == str(highlight_group)


def _draw_benefit_region(
    ax: "plt.Axes",
    thresholds: np.ndarray,
    nb: np.ndarray,
    baseline: np.ndarray,
    *,
    color: str,
    alpha: float,
    threshold_min: float | None,
    threshold_max: float | None,
    max_segments: int,
) -> bool:
    mask = np.isfinite(nb) & np.isfinite(baseline) & (nb > baseline)
    if threshold_min is not None:
        mask &= thresholds >= float(threshold_min)
    if threshold_max is not None:
        mask &= thresholds <= float(threshold_max)
    if _count_true_segments(mask) == 0 or _count_true_segments(mask) > max_segments:
        return False
    ax.fill_between(
        thresholds,
        baseline,
        nb,
        where=mask,
        interpolate=True,
        color=color,
        alpha=alpha,
        linewidth=0,
        zorder=1.4,
    )
    return True


def _legend_bbox(value) -> tuple[float, ...] | None:
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped or stripped.lower() == "null":
            return None
    return tuple(float(v) for v in value)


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
    legend_fontsize = plot_cfg.get("legend_fontsize")
    legend_bbox_to_anchor = _legend_bbox(plot_cfg.get("legend_bbox_to_anchor"))
    legend_ncol = plot_cfg.get("legend_ncol")
    highlight_group = plot_cfg.get("highlight_group")
    color_overrides = plot_cfg.get("color_overrides") or {}
    show_ci = bool(plot_cfg.get("show_ci", True))
    ci_n_bootstrap = int(plot_cfg.get("ci_n_bootstrap", 500))
    ci_level = float(plot_cfg.get("ci_level", 0.95))
    ci_random_state = int(plot_cfg.get("ci_random_state", 0))
    ci_alpha = float(plot_cfg.get("ci_alpha", 0.16))
    baseline_alpha = float(plot_cfg.get("baseline_alpha", 0.55))
    y_margin_fraction = float(plot_cfg.get("y_margin_fraction", 0.10))
    y_min = plot_cfg.get("y_min")
    y_max = plot_cfg.get("y_max")
    y_min_baseline_floor = float(plot_cfg.get("y_min_baseline_floor", -0.02))
    y_min_span = float(plot_cfg.get("y_min_span", 0.06))
    show_benefit_shading = bool(plot_cfg.get("show_benefit_shading", False))
    benefit_shading_alpha = float(plot_cfg.get("benefit_shading_alpha", 0.10))
    benefit_shading_group = plot_cfg.get("benefit_shading_group")
    benefit_shading_with_ci = bool(plot_cfg.get("benefit_shading_with_ci", False))
    benefit_shading_threshold_min = plot_cfg.get("benefit_shading_threshold_min", t_min)
    benefit_shading_threshold_max = plot_cfg.get("benefit_shading_threshold_max", t_max)
    benefit_shading_max_segments = int(plot_cfg.get("benefit_shading_max_segments", 2))

    if not 0.0 <= t_min < t_max < 0.999:
        raise ValueError(
            "decision_curve thresholds must satisfy 0 <= threshold_min < threshold_max < 0.999"
        )

    thresholds = np.linspace(t_min, t_max, n_steps)
    if ax is None:
        fig, ax = new_figure(style)
    else:
        fig = ax.figure

    curves = []
    overall_prev = float((df["y_true"] == pos_idx).mean()) if len(df) else 0.0

    for label, sub in iter_groups(df, group_col):
        if sub.empty:
            continue
        y_true = (sub["y_true"].to_numpy(dtype=int) == pos_idx).astype(int)
        if len(np.unique(y_true)) < 2:
            continue
        y_score = positive_score(sub, pos_idx)
        nb = _net_benefit(y_true, y_score, thresholds)
        ci = (
            _bootstrap_net_benefit_ci(
                y_true,
                y_score,
                thresholds,
                n_bootstrap=ci_n_bootstrap,
                level=ci_level,
                random_state=ci_random_state,
            )
            if show_ci
            else None
        )
        curves.append({"label": label, "thresholds": thresholds, "nb": nb, "ci": ci})

    treat_all_curve = _treat_all(overall_prev, thresholds)
    treat_none_curve = np.zeros_like(thresholds, dtype=float)
    benefit_baseline = np.maximum(treat_all_curve, treat_none_curve)
    y_lim = _dynamic_dca_ylim(
        curves,
        treat_all_curve,
        include_ci=show_ci,
        y_min=float(y_min) if y_min is not None else None,
        y_max=float(y_max) if y_max is not None else None,
        margin_fraction=y_margin_fraction,
        min_span=y_min_span,
        baseline_floor=y_min_baseline_floor,
    )

    color_map = assign_group_colors(
        [c["label"] for c in curves],
        overrides=color_overrides,
        highlight_group=highlight_group,
    )

    if show_baselines:
        ax.plot(
            thresholds,
            treat_all_curve,
            label="Treat all",
            **overall_reference_kwargs(color="#777777", alpha=baseline_alpha, linewidth=0.8),
            zorder=1.0,
        )
        ax.axhline(
            0.0,
            color="#999999",
            linestyle=":",
            linewidth=0.8,
            alpha=baseline_alpha,
            label="Treat none",
            zorder=1.0,
        )

    shaded_curves: list[str] = []
    for c in curves:
        color = color_map.get(c["label"]) or color_map.get("")
        if (
            show_benefit_shading
            and (benefit_shading_with_ci or c.get("ci") is None)
            and _should_shade_curve(
                c["label"],
                n_curves=len(curves),
                highlight_group=highlight_group,
                benefit_group=benefit_shading_group,
            )
        ):
            shaded = _draw_benefit_region(
                ax,
                thresholds,
                c["nb"],
                benefit_baseline,
                color=color,
                alpha=benefit_shading_alpha,
                threshold_min=float(benefit_shading_threshold_min)
                if benefit_shading_threshold_min is not None
                else None,
                threshold_max=float(benefit_shading_threshold_max)
                if benefit_shading_threshold_max is not None
                else None,
                max_segments=benefit_shading_max_segments,
            )
            if shaded:
                shaded_curves.append(c["label"])

    for c in curves:
        color = color_map.get(c["label"]) or color_map.get("")
        lw = linewidth_for(c["label"], highlight_group)
        if c.get("ci") is not None:
            lower, upper = c["ci"]
            ax.fill_between(
                c["thresholds"],
                lower,
                upper,
                color=color,
                alpha=ci_alpha,
                linewidth=0,
                zorder=1.8,
            )
        ax.plot(
            c["thresholds"],
            c["nb"],
            color=color,
            linewidth=lw,
            label=c["label"] or "Model",
            zorder=2.5,
        )

    ax.set_xlim(t_min, t_max)
    ax.set_ylim(*y_lim)
    ax.set_xlabel(str(plot_cfg.get("xlabel", "Threshold probability")))
    ax.set_ylabel(str(plot_cfg.get("ylabel", "Net benefit")))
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

    metrics = {
        "positive_class": pos_idx,
        "prevalence": overall_prev,
        "n_curves": len(curves),
        "thresholds": thresholds.tolist(),
        "threshold_range": [float(t_min), float(t_max)],
        "y_lim": list(y_lim),
        "ci_level": ci_level if show_ci else None,
        "benefit_shading": {
            "requested": show_benefit_shading,
            "shaded_curves": shaded_curves,
            "threshold_range": [
                float(benefit_shading_threshold_min)
                if benefit_shading_threshold_min is not None
                else None,
                float(benefit_shading_threshold_max)
                if benefit_shading_threshold_max is not None
                else None,
            ],
        },
        "curves": [
            {
                "label": c["label"],
                "net_benefit": c["nb"].tolist(),
                "ci_lower": c["ci"][0].tolist() if c.get("ci") is not None else None,
                "ci_upper": c["ci"][1].tolist() if c.get("ci") is not None else None,
            }
            for c in curves
        ],
    }
    return PlotResult(fig=fig, ax=ax, metrics=metrics)
