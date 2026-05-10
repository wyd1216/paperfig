"""Paired AUC-delta forest plot for classification ablations.

The plot compares ROC AUC between paired prediction groups, such as
preprocessing ablation stages evaluated on the same test samples. Confidence
intervals are estimated with stratified paired bootstrap over sample IDs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from matplotlib.ticker import FormatStrFormatter, MultipleLocator
from sklearn.metrics import roc_auc_score

from paperfig.classification.colors import HIGHLIGHT_COLOR, overall_reference_kwargs
from paperfig.classification.plots._common import n_prob_cols, positive_class_index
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


def _auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def _paired_arrays(
    df: "pd.DataFrame",
    *,
    group_col: str,
    pair_id_col: str,
    group_a: str,
    group_b: str,
    pos_idx: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    score_col = f"prob_{pos_idx}"
    needed = [group_col, pair_id_col, "y_true", score_col]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns for paired AUC delta: {missing}")

    a = df[df[group_col].astype(str) == str(group_a)].copy()
    b = df[df[group_col].astype(str) == str(group_b)].copy()
    if a.empty or b.empty:
        raise ValueError(f"Comparison groups not found: {group_a!r}, {group_b!r}")

    a = a.drop_duplicates(pair_id_col).set_index(pair_id_col)
    b = b.drop_duplicates(pair_id_col).set_index(pair_id_col)
    a.index = a.index.astype(str)
    b.index = b.index.astype(str)
    common_ids = sorted(set(a.index.astype(str)) & set(b.index.astype(str)))
    if not common_ids:
        raise ValueError(f"No paired IDs shared by {group_a!r} and {group_b!r}")

    y_true = []
    score_a = []
    score_b = []
    kept_ids = []
    for sid in common_ids:
        ya = int(a.loc[sid, "y_true"])
        yb = int(b.loc[sid, "y_true"])
        if ya != yb:
            raise ValueError(f"Mismatched y_true for paired ID {sid!r}: {ya} vs {yb}")
        y_true.append(1 if ya == pos_idx else 0)
        score_a.append(float(a.loc[sid, score_col]))
        score_b.append(float(b.loc[sid, score_col]))
        kept_ids.append(sid)

    return np.asarray(y_true), np.asarray(score_a), np.asarray(score_b), kept_ids


def _stratified_paired_bootstrap_delta_ci(
    y_true: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
    *,
    n_bootstrap: int,
    level: float,
    random_state: int,
) -> tuple[float, float] | None:
    if len(np.unique(y_true)) < 2:
        return None

    rng = np.random.default_rng(random_state)
    pos_idx = np.flatnonzero(y_true == 1)
    neg_idx = np.flatnonzero(y_true == 0)
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        return None

    deltas: list[float] = []
    for _ in range(n_bootstrap):
        boot_idx = np.concatenate(
            [
                rng.choice(pos_idx, size=len(pos_idx), replace=True),
                rng.choice(neg_idx, size=len(neg_idx), replace=True),
            ]
        )
        yt = y_true[boot_idx]
        if len(np.unique(yt)) < 2:
            continue
        delta = _auc(yt, score_a[boot_idx]) - _auc(yt, score_b[boot_idx])
        if np.isfinite(delta):
            deltas.append(delta)

    if not deltas:
        return None
    alpha = (1.0 - level) / 2.0
    return (
        float(np.quantile(deltas, alpha)),
        float(np.quantile(deltas, 1.0 - alpha)),
    )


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


@register("paired_auc_delta_forest")
def plot_paired_auc_delta_forest(
    df: "pd.DataFrame",
    plot_cfg: dict,
    *,
    style: "DictConfig",
    metadata: "ClassificationMetadata | None" = None,
    ax: "plt.Axes | None" = None,
) -> PlotResult:
    group_col: str = str(plot_cfg.get("group_col", "model_name"))
    pair_id_cfg = plot_cfg.get("pair_id_col")
    pair_id_col = str(pair_id_cfg or ("image_id" if "image_id" in df.columns else "sample_id"))
    pos_idx = positive_class_index(metadata, plot_cfg, n_prob_cols=n_prob_cols(df))
    n_boot = int(plot_cfg.get("ci_n_bootstrap", 10000))
    ci_level = float(plot_cfg.get("ci_level", 0.95))
    random_state = int(plot_cfg.get("ci_random_state", 0))
    figure_width = plot_cfg.get("figure_width")
    figure_height = plot_cfg.get("figure_height")
    point_color_cfg = plot_cfg.get("point_color")
    point_color = HIGHLIGHT_COLOR if point_color_cfg is None else str(point_color_cfg)
    ci_color_cfg = plot_cfg.get("ci_color")
    ci_color = point_color if ci_color_cfg is None else str(ci_color_cfg)
    xlabel = str(plot_cfg.get("xlabel", "Change in AUC"))
    show_values = bool(plot_cfg.get("show_values", True))
    value_fmt = str(plot_cfg.get("value_fmt", "{delta:+.3f} [{lo:+.3f}, {hi:+.3f}]"))
    value_axis_extension = float(plot_cfg.get("value_axis_extension", 0.04))
    tick_step = float(plot_cfg.get("tick_step", 0.05))

    groups = sorted(df[group_col].dropna().astype(str).unique())
    comparisons = _build_comparisons(groups, plot_cfg)
    if not comparisons:
        raise ValueError("No paired AUC delta comparisons configured or inferred.")

    rows: list[dict] = []
    for comp in comparisons:
        baseline = str(comp["baseline"])
        candidate = str(comp["candidate"])
        label = str(comp.get("label") or f"{candidate} - {baseline}")
        y_true, score_candidate, score_baseline, ids = _paired_arrays(
            df,
            group_col=group_col,
            pair_id_col=pair_id_col,
            group_a=candidate,
            group_b=baseline,
            pos_idx=pos_idx,
        )
        auc_candidate = _auc(y_true, score_candidate)
        auc_baseline = _auc(y_true, score_baseline)
        delta = auc_candidate - auc_baseline
        ci = _stratified_paired_bootstrap_delta_ci(
            y_true,
            score_candidate,
            score_baseline,
            n_bootstrap=n_boot,
            level=ci_level,
            random_state=random_state,
        )
        rows.append(
            {
                "label": label,
                "baseline": baseline,
                "candidate": candidate,
                "auc_baseline": auc_baseline,
                "auc_candidate": auc_candidate,
                "delta": delta,
                "ci": ci,
                "n": int(len(ids)),
                "n_positive": int(np.sum(y_true == 1)),
                "n_negative": int(np.sum(y_true == 0)),
            }
        )

    if ax is None:
        fig, ax = new_figure(style, width=figure_width)
    else:
        fig = ax.figure
    if figure_height is not None:
        w, _ = fig.get_size_inches()
        fig.set_size_inches(w, float(figure_height), forward=True)

    y = np.arange(len(rows))[::-1]
    deltas = np.asarray([r["delta"] for r in rows], dtype=float)
    lo = np.asarray([r["ci"][0] if r["ci"] else np.nan for r in rows], dtype=float)
    hi = np.asarray([r["ci"][1] if r["ci"] else np.nan for r in rows], dtype=float)

    for yi, row, x, xlo, xhi in zip(y, rows, deltas, lo, hi):
        if np.isfinite(xlo) and np.isfinite(xhi):
            ax.hlines(yi, xlo, xhi, color=ci_color, linewidth=1.5)
            ax.plot([xlo, xhi], [yi, yi], "|", color=ci_color, markersize=5, markeredgewidth=1.0)
        ax.plot(x, yi, "o", color=point_color, markersize=4.0)
        if show_values and np.isfinite(xlo) and np.isfinite(xhi):
            ax.text(
                xhi + 0.004,
                yi,
                value_fmt.format(delta=x, lo=xlo, hi=xhi),
                va="center",
                ha="left",
                fontsize=6.5,
            )

    ax.axvline(0.0, **overall_reference_kwargs(linewidth=0.8))
    ax.set_yticks(y)
    ax.set_yticklabels([r["label"] for r in rows])
    ax.set_xlabel(xlabel)
    ax.set_ylim(-0.6, len(rows) - 0.4)

    finite_bounds = [v for v in [*lo, *hi, *deltas] if np.isfinite(v)]
    if finite_bounds:
        min_x = min(finite_bounds)
        max_x = max(finite_bounds)
        pad = max(0.015, 0.15 * (max_x - min_x))
        if show_values:
            max_x += value_axis_extension
        if tick_step > 0:
            left = tick_step * np.floor((min_x - pad) / tick_step)
            right = tick_step * np.ceil((max_x + pad) / tick_step)
        else:
            left = min_x - pad
            right = max_x + pad
        ax.set_xlim(left, right)

    if tick_step > 0:
        ax.xaxis.set_major_locator(MultipleLocator(tick_step))
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout(pad=0.2)

    metrics = {
        "positive_class": pos_idx,
        "group_col": group_col,
        "pair_id_col": pair_id_col,
        "ci_n_bootstrap": n_boot,
        "ci_level": ci_level,
        "comparisons": [
            {
                **{k: v for k, v in row.items() if k != "ci"},
                "ci": list(row["ci"]) if row["ci"] else None,
            }
            for row in rows
        ],
    }
    return PlotResult(fig=fig, ax=ax, metrics=metrics)
