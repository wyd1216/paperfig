"""Publication-quality ROC curve plot.

Supports binary classification ROC by group (e.g. by model, dataset, or split).
Implements smart legend handling so figures stay readable even with many
curves: short labels go inside the figure, full AUC + 95% CI metrics always
land in ``manifest.json`` so :file:`report.md` can render a complete table.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
from sklearn.metrics import auc, roc_curve

from paperfig.classification.colors import (
    assign_group_colors,
    chance_line_kwargs,
    linewidth_for,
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

logger = logging.getLogger(__name__)


def _bootstrap_auc_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    n_bootstrap: int,
    level: float,
    random_state: int,
) -> tuple[float, float] | None:
    rng = np.random.default_rng(random_state)
    n = len(y_true)
    if n < 5 or len(np.unique(y_true)) < 2:
        return None
    aucs: list[float] = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        ys = y_score[idx]
        if len(np.unique(yt)) < 2:
            continue
        fpr, tpr, _ = roc_curve(yt, ys)
        aucs.append(auc(fpr, tpr))
    if not aucs:
        return None
    alpha = (1.0 - level) / 2.0
    return float(np.quantile(aucs, alpha)), float(np.quantile(aucs, 1.0 - alpha))


def _short_label(name: str) -> str:
    return name if name else "ROC"


def _full_label(name: str, auc_value: float, ci: tuple[float, float] | None) -> str:
    base = f"{name}: AUC {auc_value:.3f}" if name else f"AUC {auc_value:.3f}"
    if ci is not None:
        return f"{base} (95% CI {ci[0]:.3f}\u2013{ci[1]:.3f})"
    return base


def _auc_label(
    name: str,
    auc_value: float,
    ci: tuple[float, float] | None,
    *,
    include_ci: bool = False,
) -> str:
    """Compact legend label for multi-curve publication ROC panels."""
    base = f"{name}, AUC {auc_value:.3f}" if name else f"AUC {auc_value:.3f}"
    if include_ci and ci is not None:
        return f"{base} [95% CI {ci[0]:.3f}\u2013{ci[1]:.3f}]"
    return base


def _resolve_legend_mode(
    mode: str,
    n_curves: int,
    *,
    full_labels: list[str] | None = None,
    max_inside_chars: int = 38,
) -> tuple[str, str]:
    """Return ``(placement, label_form)``.

    placement ∈ {"inside", "outside", "none"};
    label_form ∈ {"full", "short", "auc", "auc_ci"}.
    Auto rules:
      - 1 curve         : full inside
      - 2–3 curves      : full inside
      - 4–5 curves      : compact AUC labels inside
      - 6+ curves       : short inside (rely on report.md for full metrics)
    """
    mode = (mode or "auto").lower()
    if mode == "none" or n_curves == 0:
        return ("none", "short")
    if mode == "short":
        return ("inside", "short")
    if mode == "outside":
        return ("outside", "full")
    if mode == "inside":
        return ("inside", "full")
    longest_label = max((len(label) for label in (full_labels or [])), default=0)
    has_long_label = longest_label > max_inside_chars
    if n_curves <= 3:
        if has_long_label:
            return ("outside", "full")
        return ("inside", "full")
    if n_curves <= 5:
        return ("inside", "auc")
    return ("inside", "short")


def _legend_bbox(value) -> tuple[float, ...] | None:
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped or stripped.lower() == "null":
            return None
    return tuple(float(v) for v in value)


def _sort_curves(
    curves: list[dict],
    *,
    curve_order,
    sort_by_auc: bool,
) -> list[dict]:
    if curve_order:
        order = {str(name): i for i, name in enumerate(curve_order)}
        return sorted(
            curves,
            key=lambda c: (order.get(str(c["label"]), len(order)), str(c["label"])),
        )
    if sort_by_auc:
        return sorted(curves, key=lambda c: c["auc"], reverse=True)
    return curves


@register("roc")
def plot_roc(
    df: "pd.DataFrame",
    plot_cfg: dict,
    *,
    style: "DictConfig",
    metadata: "ClassificationMetadata | None" = None,
    ax: "plt.Axes | None" = None,
) -> PlotResult:
    pos_idx = positive_class_index(metadata, plot_cfg, n_prob_cols=n_prob_cols(df))
    group_col: str | None = plot_cfg.get("group_col")
    show_ci: bool = bool(plot_cfg.get("show_ci", False))
    n_boot: int = int(plot_cfg.get("ci_n_bootstrap", 1000))
    ci_level: float = float(plot_cfg.get("ci_level", 0.95))
    random_state: int = int(plot_cfg.get("ci_random_state", 0))
    max_curves: int = int(plot_cfg.get("max_curves", 5))
    sort_by_auc: bool = bool(plot_cfg.get("sort_by_auc", True))
    show_chance_line: bool = bool(plot_cfg.get("show_chance_line", True))
    legend_mode: str = str(plot_cfg.get("legend_mode", "auto"))
    legend_loc: str = str(plot_cfg.get("legend_loc", "lower right"))
    legend_fontsize = plot_cfg.get("legend_fontsize")
    legend_label_max_chars: int = int(plot_cfg.get("legend_label_max_chars", 38))
    legend_label_form_override = plot_cfg.get("legend_label_form")
    legend_outside_position: str = str(plot_cfg.get("legend_outside_position", "top"))
    legend_bbox_to_anchor = _legend_bbox(plot_cfg.get("legend_bbox_to_anchor"))
    legend_ncol = plot_cfg.get("legend_ncol")
    xlabel: str = str(plot_cfg.get("xlabel", "1 \u2212 Specificity"))
    ylabel: str = str(plot_cfg.get("ylabel", "Sensitivity"))
    highlight_group = plot_cfg.get("highlight_group")
    color_overrides = plot_cfg.get("color_overrides") or {}
    curve_order = plot_cfg.get("curve_order")
    legend_title = plot_cfg.get("legend_title")
    legend_frame = plot_cfg.get("legend_frame")
    legend_frame_alpha: float = float(plot_cfg.get("legend_frame_alpha", 0.9))
    legend_handlelength: float = float(plot_cfg.get("legend_handlelength", 1.5))
    legend_borderpad: float = float(plot_cfg.get("legend_borderpad", 0.35))
    legend_labelspacing: float = float(plot_cfg.get("legend_labelspacing", 0.35))
    figure_width = plot_cfg.get("figure_width")
    tight_layout: bool = bool(plot_cfg.get("tight_layout", True))

    if ax is None:
        fig, ax = new_figure(style, width=figure_width)
    else:
        fig = ax.figure

    # 1) compute curves per group
    curves: list[dict] = []
    for label, sub in iter_groups(df, group_col):
        if sub.empty:
            continue
        y_true = (sub["y_true"].to_numpy(dtype=int) == pos_idx).astype(int)
        if len(np.unique(y_true)) < 2:
            curves.append({"label": label, "auc": float("nan"), "ci": None, "skipped": True})
            continue
        y_score = positive_score(sub, pos_idx)
        fpr, tpr, _ = roc_curve(y_true, y_score)
        auc_val = float(auc(fpr, tpr))
        ci = (
            _bootstrap_auc_ci(
                y_true, y_score,
                n_bootstrap=n_boot, level=ci_level, random_state=random_state,
            )
            if show_ci
            else None
        )
        curves.append(
            {"label": label, "fpr": fpr, "tpr": tpr, "auc": auc_val, "ci": ci, "skipped": False}
        )

    # 2) sort & cap
    plotted = [c for c in curves if not c["skipped"]]
    plotted = _sort_curves(plotted, curve_order=curve_order, sort_by_auc=sort_by_auc)
    if max_curves and len(plotted) > max_curves:
        plotted = plotted[:max_curves]
    if len(plotted) > 6:
        logger.warning(
            "ROC has %d curves; consider splitting into panels for readability.",
            len(plotted),
        )

    for c in plotted:
        c["short_label"] = _short_label(c["label"])
        c["full_label"] = _full_label(c["label"], c["auc"], c["ci"])
        c["auc_label"] = _auc_label(c["label"], c["auc"], c["ci"], include_ci=False)
        c["auc_ci_label"] = _auc_label(c["label"], c["auc"], c["ci"], include_ci=True)

    # 3) decide legend handling. Long AUC/CI labels are moved outside so they
    # do not spill beyond the plotting axes.
    placement, label_form = _resolve_legend_mode(
        legend_mode,
        len(plotted),
        full_labels=[c["full_label"] for c in plotted],
        max_inside_chars=legend_label_max_chars,
    )
    if legend_label_form_override in ("full", "short", "auc", "auc_ci"):
        label_form = str(legend_label_form_override)

    # 4) colors
    color_map = assign_group_colors(
        [c["label"] for c in plotted],
        overrides=color_overrides,
        highlight_group=highlight_group,
    )

    # 5) draw
    for c in plotted:
        color = color_map.get(c["label"]) or color_map.get("")
        lw = linewidth_for(c["label"], highlight_group)
        if label_form == "full":
            legend_text = c["full_label"]
        elif label_form == "auc":
            legend_text = c["auc_label"]
        elif label_form == "auc_ci":
            legend_text = c["auc_ci_label"]
        else:
            legend_text = c["short_label"]
        ax.plot(c["fpr"], c["tpr"], color=color, linewidth=lw, label=legend_text)

    if show_chance_line:
        ax.plot([0, 1], [0, 1], **chance_line_kwargs())

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.005)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks(np.linspace(0.0, 1.0, 6))
    ax.set_yticks(np.linspace(0.0, 1.0, 6))

    if plotted and placement != "none":
        if legend_frame is None:
            frameon = placement == "inside"
        else:
            frameon = bool(legend_frame)
        legend_kwargs: dict = {
            "frameon": frameon,
            "handlelength": legend_handlelength,
            "borderpad": legend_borderpad,
            "labelspacing": legend_labelspacing,
        }
        if legend_title:
            legend_kwargs["title"] = str(legend_title)
        if legend_fontsize is not None:
            legend_kwargs["fontsize"] = legend_fontsize
            legend_kwargs["title_fontsize"] = legend_fontsize
        if placement == "outside":
            position = legend_outside_position.lower()
            if legend_bbox_to_anchor is not None:
                loc = legend_loc
                bbox = legend_bbox_to_anchor
            elif position == "bottom":
                loc = "upper center"
                bbox = (0.5, -0.16)
            elif position == "right":
                loc = "center left"
                bbox = (1.02, 0.5)
            else:
                loc = "lower center"
                bbox = (0.5, 1.02)
            if legend_ncol is not None:
                legend_kwargs["ncol"] = int(legend_ncol)
            legend = ax.legend(loc=loc, bbox_to_anchor=bbox, borderaxespad=0.0, **legend_kwargs)
        else:
            legend = ax.legend(loc=legend_loc, **legend_kwargs)
        if frameon:
            legend.get_frame().set_facecolor("white")
            legend.get_frame().set_alpha(legend_frame_alpha)
            legend.get_frame().set_edgecolor("#DDDDDD")
            legend.get_frame().set_linewidth(0.4)

    if tight_layout:
        fig.tight_layout(pad=0.2)

    metrics = {
        "positive_class": pos_idx,
        "n_curves": len(plotted),
        "legend_mode": legend_mode,
        "legend_placement": placement,
        "legend_label_form": label_form,
        "legend_outside_position": legend_outside_position if placement == "outside" else None,
        "curves": [
            {
                "label": c["label"],
                "short_label": c["short_label"],
                "full_label": c["full_label"],
                "auc_label": c["auc_label"],
                "auc_ci_label": c["auc_ci_label"],
                "auc": c["auc"],
                "ci": list(c["ci"]) if c["ci"] else None,
            }
            for c in plotted
        ],
        "skipped": [c["label"] for c in curves if c["skipped"]],
    }
    return PlotResult(fig=fig, ax=ax, metrics=metrics)
