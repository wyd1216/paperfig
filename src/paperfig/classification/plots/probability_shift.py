"""Paired positive-class probability shifts across classification groups."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from paperfig.classification.colors import HIGHLIGHT_COLOR, overall_reference_kwargs
from paperfig.classification.plots._common import (
    class_label_names,
    n_prob_cols,
    positive_class_index,
)
from paperfig.classification.registry import register
from paperfig.classification.style import figsize_inches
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


def _ordered_groups(df: "pd.DataFrame", group_col: str, group_order: list[str] | None) -> list[str]:
    present = [str(v) for v in df[group_col].dropna().astype(str).unique()]
    if not group_order:
        return sorted(present)
    ordered = [str(g) for g in group_order if str(g) in present]
    remaining = sorted(g for g in present if g not in ordered)
    return ordered + remaining


def _paired_score_table(
    df: "pd.DataFrame",
    *,
    group_col: str,
    pair_id_col: str,
    groups: list[str],
    score_col: str,
) -> tuple[dict[str, np.ndarray], np.ndarray, list[str]]:
    tables = {}
    labels = {}
    id_sets = []
    for group in groups:
        sub = df[df[group_col].astype(str) == str(group)].drop_duplicates(pair_id_col).set_index(pair_id_col)
        sub.index = sub.index.astype(str)
        tables[group] = sub
        id_sets.append(set(sub.index))
    ids = sorted(set.intersection(*id_sets)) if id_sets else []
    if not ids:
        raise ValueError("No paired IDs shared across probability-shift groups.")

    y_true = []
    scores_by_group = {group: [] for group in groups}
    for sid in ids:
        label_values = [int(tables[group].loc[sid, "y_true"]) for group in groups]
        if len(set(label_values)) != 1:
            raise ValueError(f"Mismatched y_true for paired ID {sid!r}: {label_values}")
        y_true.append(label_values[0])
        for group in groups:
            scores_by_group[group].append(float(tables[group].loc[sid, score_col]))
    labels["y_true"] = np.asarray(y_true, dtype=int)
    return {k: np.asarray(v, dtype=float) for k, v in scores_by_group.items()}, labels["y_true"], ids


@register("probability_shift")
def plot_probability_shift(
    df: "pd.DataFrame",
    plot_cfg: dict,
    *,
    style: "DictConfig",
    metadata: "ClassificationMetadata | None" = None,
    ax: "plt.Axes | None" = None,
) -> PlotResult:
    import matplotlib.pyplot as plt

    if ax is not None:
        raise ValueError("probability_shift creates multiple axes; pass ax=None")

    pos_idx = positive_class_index(metadata, plot_cfg, n_prob_cols=n_prob_cols(df))
    score_col = f"prob_{pos_idx}"
    group_col = str(plot_cfg.get("group_col", "model_name"))
    pair_id_cfg = plot_cfg.get("pair_id_col")
    pair_id_col = str(pair_id_cfg or ("image_id" if "image_id" in df.columns else "sample_id"))
    if group_col not in df.columns:
        raise KeyError(f"Missing group column {group_col!r}")
    if pair_id_col not in df.columns:
        raise KeyError(f"Missing pair ID column {pair_id_col!r}")

    group_order_cfg = plot_cfg.get("group_order")
    group_order = list(group_order_cfg) if group_order_cfg else None
    groups = _ordered_groups(df, group_col, group_order)
    scores_by_group, y_true, ids = _paired_score_table(
        df,
        group_col=group_col,
        pair_id_col=pair_id_col,
        groups=groups,
        score_col=score_col,
    )
    score_matrix = np.column_stack([scores_by_group[group] for group in groups])
    classes = list(plot_cfg.get("classes", sorted(np.unique(y_true).tolist())))
    names = class_label_names(metadata, n_prob_cols(df))

    figure_width = plot_cfg.get("figure_width", "double")
    figure_height = plot_cfg.get("figure_height")
    w, h = figsize_inches(style, width=figure_width)
    if figure_height is not None:
        h = float(figure_height)
    else:
        h = 2.35
    fig, axes = plt.subplots(1, len(classes), figsize=(w, h), squeeze=False, sharey=True)

    x = np.arange(len(groups))
    threshold = float(plot_cfg.get("threshold", 0.5))
    show_threshold = bool(plot_cfg.get("show_threshold", True))
    line_alpha = float(plot_cfg.get("line_alpha", 0.14))
    label_fontsize = float(plot_cfg.get("label_fontsize", 7.0))
    title_fontsize = float(plot_cfg.get("title_fontsize", 7.5))
    max_lines = plot_cfg.get("max_lines_per_class")
    max_lines_int = int(max_lines) if max_lines is not None else None
    rng = np.random.default_rng(int(plot_cfg.get("line_sample_random_state", 0)))
    metrics: dict[str, object] = {
        "positive_class": pos_idx,
        "group_col": group_col,
        "pair_id_col": pair_id_col,
        "n_paired": int(len(ids)),
        "classes": [],
    }

    for ax_idx, cls in enumerate(classes):
        panel_ax = axes[0, ax_idx]
        cls = int(cls)
        mask = y_true == cls
        data = score_matrix[mask]
        if data.size == 0:
            panel_ax.axis("off")
            continue
        line_data = data
        if max_lines_int is not None and len(data) > max_lines_int:
            selected = rng.choice(np.arange(len(data)), size=max_lines_int, replace=False)
            line_data = data[selected]
        for row in line_data:
            panel_ax.plot(x, row, color="#8C8C8C", alpha=line_alpha, linewidth=0.45, zorder=1)

        box = panel_ax.boxplot(
            [data[:, i] for i in range(data.shape[1])],
            positions=x,
            widths=0.42,
            showfliers=False,
            patch_artist=True,
            boxprops={"facecolor": "#E8F1F8", "edgecolor": HIGHLIGHT_COLOR, "linewidth": 0.7, "alpha": 0.75},
            whiskerprops={"color": HIGHLIGHT_COLOR, "linewidth": 0.7},
            capprops={"color": HIGHLIGHT_COLOR, "linewidth": 0.7},
            medianprops={"color": "#111111", "linewidth": 0.9},
            zorder=2,
        )
        for patch in box["boxes"]:
            patch.set_zorder(2)

        mean_scores = data.mean(axis=0)
        panel_ax.plot(x, mean_scores, color="#D55E00", marker="o", markersize=3.0, linewidth=1.2, zorder=3)
        if show_threshold and 0.0 < threshold < 1.0:
            panel_ax.axhline(threshold, **overall_reference_kwargs(linewidth=0.8))
        panel_ax.set_xticks(x)
        panel_ax.set_xticklabels([_short_condition(g) for g in groups])
        class_name = names[cls] if cls < len(names) else str(cls)
        panel_ax.set_title(f"True {class_name} (n={int(mask.sum())})", pad=3, fontsize=title_fontsize)
        panel_ax.set_ylim(-0.02, 1.02)
        panel_ax.set_xlabel(str(plot_cfg.get("xlabel", "Condition")), fontsize=label_fontsize)
        if ax_idx == 0:
            panel_ax.set_ylabel(str(plot_cfg.get("ylabel", "Unstable probability")), fontsize=label_fontsize)
        else:
            panel_ax.set_ylabel("")
        panel_ax.spines["top"].set_visible(False)
        panel_ax.spines["right"].set_visible(False)

        metrics["classes"].append(
            {
                "class": cls,
                "class_name": class_name,
                "n": int(mask.sum()),
                "groups": [
                    {
                        "label": group,
                        "mean": float(data[:, i].mean()),
                        "median": float(np.median(data[:, i])),
                        "q1": float(np.quantile(data[:, i], 0.25)),
                        "q3": float(np.quantile(data[:, i], 0.75)),
                    }
                    for i, group in enumerate(groups)
                ],
                "delta_last_vs_first_mean": float(mean_scores[-1] - mean_scores[0]),
            }
        )

    fig.tight_layout(pad=0.25, w_pad=1.0)
    return PlotResult(fig=fig, ax=axes.flat[0], metrics=metrics)


__all__ = ["plot_probability_shift"]
