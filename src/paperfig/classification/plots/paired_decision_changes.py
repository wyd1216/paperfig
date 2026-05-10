"""Paired decision-change matrices for classification ablations."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from paperfig.classification.colors import overall_reference_kwargs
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


def _build_comparisons(groups: list[str], plot_cfg: dict) -> list[dict]:
    explicit = plot_cfg.get("comparisons")
    if explicit:
        return [dict(c) for c in explicit]
    comparisons: list[dict] = []
    if bool(plot_cfg.get("include_consecutive", True)):
        for before, after in zip(groups, groups[1:]):
            comparisons.append(
                {
                    "baseline": before,
                    "candidate": after,
                    "label": f"{_short_condition(after)} - {_short_condition(before)}",
                }
            )
    if bool(plot_cfg.get("include_last_vs_first", True)) and len(groups) >= 2:
        first = groups[0]
        last = groups[-1]
        comparisons.append(
            {
                "baseline": first,
                "candidate": last,
                "label": f"{_short_condition(last)} - {_short_condition(first)}",
            }
        )
    return comparisons


def _paired_decisions(
    df: "pd.DataFrame",
    *,
    group_col: str,
    pair_id_col: str,
    baseline: str,
    candidate: str,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    needed = [group_col, pair_id_col, "y_true", "y_pred"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns for paired decision changes: {missing}")

    a = df[df[group_col].astype(str) == str(baseline)].drop_duplicates(pair_id_col).set_index(pair_id_col)
    b = df[df[group_col].astype(str) == str(candidate)].drop_duplicates(pair_id_col).set_index(pair_id_col)
    a.index = a.index.astype(str)
    b.index = b.index.astype(str)
    ids = sorted(set(a.index) & set(b.index))
    if not ids:
        raise ValueError(f"No paired IDs shared by {baseline!r} and {candidate!r}")

    baseline_correct = []
    candidate_correct = []
    for sid in ids:
        ya = int(a.loc[sid, "y_true"])
        yb = int(b.loc[sid, "y_true"])
        if ya != yb:
            raise ValueError(f"Mismatched y_true for paired ID {sid!r}: {ya} vs {yb}")
        baseline_correct.append(int(a.loc[sid, "y_pred"]) == ya)
        candidate_correct.append(int(b.loc[sid, "y_pred"]) == yb)
    return np.asarray(baseline_correct, dtype=bool), np.asarray(candidate_correct, dtype=bool), ids


@register("paired_decision_changes")
def plot_paired_decision_changes(
    df: "pd.DataFrame",
    plot_cfg: dict,
    *,
    style: "DictConfig",
    metadata: "ClassificationMetadata | None" = None,
    ax: "plt.Axes | None" = None,
) -> PlotResult:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    if ax is not None:
        raise ValueError("paired_decision_changes creates multiple axes; pass ax=None")

    group_col = str(plot_cfg.get("group_col", "model_name"))
    pair_id_cfg = plot_cfg.get("pair_id_col")
    pair_id_col = str(pair_id_cfg or ("image_id" if "image_id" in df.columns else "sample_id"))
    group_order_cfg = plot_cfg.get("group_order")
    group_order = list(group_order_cfg) if group_order_cfg else None
    groups = _ordered_groups(df, group_col, group_order)
    comparisons = _build_comparisons(groups, plot_cfg)
    if not comparisons:
        raise ValueError("No paired decision-change comparisons configured or inferred.")

    n_cols = int(plot_cfg.get("n_cols", min(4, len(comparisons))))
    n_cols = max(1, min(n_cols, len(comparisons)))
    n_rows = int(np.ceil(len(comparisons) / n_cols))
    figure_width = plot_cfg.get("figure_width", "double")
    figure_height = plot_cfg.get("figure_height")
    w, h = figsize_inches(style, width=figure_width)
    if figure_height is not None:
        h = float(figure_height)
    else:
        h = max(1.7, 1.7 * n_rows)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(w, h), squeeze=False)

    metrics: dict[str, object] = {
        "group_col": group_col,
        "pair_id_col": pair_id_col,
        "comparisons": [],
    }
    cmap = str(plot_cfg.get("cmap", "Greys"))
    cell_fontsize = float(plot_cfg.get("cell_fontsize", 6.5))
    tick_fontsize = float(plot_cfg.get("tick_fontsize", 6.0))
    label_fontsize = float(plot_cfg.get("label_fontsize", tick_fontsize))
    title_fontsize = float(plot_cfg.get("title_fontsize", 7.0))
    x_axis_label = str(plot_cfg.get("x_axis_label", "Candidate"))
    y_axis_label = str(plot_cfg.get("y_axis_label", "Baseline"))

    for idx, comp in enumerate(comparisons):
        panel_ax = axes[idx // n_cols, idx % n_cols]
        baseline = str(comp["baseline"])
        candidate = str(comp["candidate"])
        label = str(comp.get("label") or f"{candidate} - {baseline}")
        baseline_correct, candidate_correct, ids = _paired_decisions(
            df,
            group_col=group_col,
            pair_id_col=pair_id_col,
            baseline=baseline,
            candidate=candidate,
        )
        both_wrong = int((~baseline_correct & ~candidate_correct).sum())
        rescued = int((~baseline_correct & candidate_correct).sum())
        worsened = int((baseline_correct & ~candidate_correct).sum())
        both_correct = int((baseline_correct & candidate_correct).sum())
        counts = np.asarray([[both_wrong, rescued], [worsened, both_correct]], dtype=int)
        n = int(len(ids))
        panel_ax.imshow(counts, cmap=cmap, vmin=0, vmax=max(1, int(counts.max())))
        max_count = max(1, int(counts.max()))
        for y in range(2):
            for x in range(2):
                pct = counts[y, x] / n * 100.0 if n else 0.0
                text_color = "white" if counts[y, x] >= 0.55 * max_count else "#111111"
                panel_ax.text(
                    x,
                    y,
                    f"{counts[y, x]}\n{pct:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=cell_fontsize,
                    color=text_color,
                    linespacing=1.15,
                )
        panel_ax.add_patch(Rectangle((0.5, -0.5), 1, 1, fill=False, edgecolor="#009E73", linewidth=1.2))
        panel_ax.add_patch(Rectangle((-0.5, 0.5), 1, 1, fill=False, edgecolor="#D55E00", linewidth=1.2))
        panel_ax.set_xticks([0, 1])
        panel_ax.set_yticks([0, 1])
        panel_ax.set_xticklabels(["Wrong", "Correct"], fontsize=tick_fontsize)
        panel_ax.set_yticklabels(["Wrong", "Correct"], fontsize=tick_fontsize)
        if idx // n_cols == n_rows - 1:
            panel_ax.set_xlabel(x_axis_label, fontsize=label_fontsize)
        else:
            panel_ax.set_xticklabels([])
        if idx % n_cols == 0:
            panel_ax.set_ylabel(y_axis_label, fontsize=label_fontsize)
        else:
            panel_ax.set_yticklabels([])
        net = rescued - worsened
        panel_ax.set_title(f"{label}\nnet {net:+d}", pad=3, fontsize=title_fontsize)
        panel_ax.set_xticks(np.arange(-0.5, 2, 1), minor=True)
        panel_ax.set_yticks(np.arange(-0.5, 2, 1), minor=True)
        panel_ax.grid(which="minor", **overall_reference_kwargs(color="white", linestyle="-", linewidth=0.8))
        panel_ax.tick_params(which="minor", bottom=False, left=False)
        for spine in panel_ax.spines.values():
            spine.set_visible(False)
        metrics["comparisons"].append(
            {
                "label": label,
                "baseline": baseline,
                "candidate": candidate,
                "n": n,
                "both_wrong": both_wrong,
                "incorrect_to_correct": rescued,
                "correct_to_incorrect": worsened,
                "both_correct": both_correct,
                "net_correct": net,
            }
        )

    for idx in range(len(comparisons), n_rows * n_cols):
        axes[idx // n_cols, idx % n_cols].axis("off")

    fig.tight_layout(pad=0.25, w_pad=0.6, h_pad=0.4)
    return PlotResult(fig=fig, ax=axes.flat[0], metrics=metrics)


__all__ = ["plot_paired_decision_changes"]
