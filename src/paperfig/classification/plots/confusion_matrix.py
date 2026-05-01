"""Publication-quality confusion matrix plot.

Defaults:
- ``show_colorbar=False`` (cell annotations carry the exact information;
  color is only a visual aid).
- annotations ON.
- if ``normalize`` is non-null, cells display percentage + raw count.
- no in-figure title; clean heatmap; compact figure for manuscript use.

Enable colorbar only when:
- explicitly requested, OR
- annotations are disabled, OR
- the matrix is large (>= 6 classes — exploratory mode).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from sklearn.metrics import confusion_matrix

from paperfig.classification.plots._common import class_label_names, n_prob_cols
from paperfig.classification.registry import register
from paperfig.classification.style import figsize_inches
from paperfig.classification.utils import PlotResult

if TYPE_CHECKING:
    import matplotlib.pyplot as plt
    import pandas as pd
    from omegaconf import DictConfig

    from paperfig.classification.metadata import ClassificationMetadata


_LARGE_MATRIX_CLASSES = 6


def _resolve_show_colorbar(plot_cfg: dict, n_classes: int, annot: bool) -> bool:
    cfg_value = plot_cfg.get("show_colorbar")
    if cfg_value is not None:
        return bool(cfg_value)
    if not annot:
        return True
    if n_classes >= _LARGE_MATRIX_CLASSES:
        return True
    return False


def _format_cell(
    value_norm: float,
    raw_count: int,
    *,
    normalize: str | None,
    show_counts: bool,
) -> str:
    if normalize is None:
        return f"{int(raw_count)}"
    pct = f"{value_norm * 100:.1f}%"
    return f"{pct}\n({int(raw_count)})" if show_counts else pct


@register("confusion_matrix")
def plot_confusion_matrix(
    df: "pd.DataFrame",
    plot_cfg: dict,
    *,
    style: "DictConfig",
    metadata: "ClassificationMetadata | None" = None,
    ax: "plt.Axes | None" = None,
) -> PlotResult:
    import matplotlib.pyplot as plt

    n_classes = n_prob_cols(df)
    labels = list(range(n_classes))
    names = class_label_names(metadata, n_classes)

    normalize = plot_cfg.get("normalize")
    if normalize not in (None, "true", "pred", "all"):
        raise ValueError(f"normalize must be one of None,'true','pred','all'; got {normalize!r}")
    cmap = str(plot_cfg.get("cmap", "Blues"))
    annot = bool(plot_cfg.get("annot", True))
    show_counts = bool(plot_cfg.get("show_raw_counts", normalize is not None))
    show_colorbar = _resolve_show_colorbar(plot_cfg, n_classes, annot)

    cm_raw = confusion_matrix(
        df["y_true"].to_numpy(dtype=int),
        df["y_pred"].to_numpy(dtype=int),
        labels=labels,
        normalize=None,
    )
    if normalize:
        cm = confusion_matrix(
            df["y_true"].to_numpy(dtype=int),
            df["y_pred"].to_numpy(dtype=int),
            labels=labels,
            normalize=normalize,
        )
    else:
        cm = cm_raw.astype(float)

    if ax is None:
        w, h = figsize_inches(style)
        side = min(w, h) * 1.05
        fig, ax = plt.subplots(figsize=(side, side))
    else:
        fig = ax.figure

    im = ax.imshow(cm, cmap=cmap, aspect="equal", vmin=0, vmax=1.0 if normalize else None)
    if show_colorbar:
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.outline.set_visible(False)
        cbar.ax.tick_params(width=0.6, length=2.5)

    ax.set_xticks(range(n_classes))
    ax.set_yticks(range(n_classes))
    ax.set_xticklabels(names, rotation=0)
    ax.set_yticklabels(names)
    ax.set_xlabel(str(plot_cfg.get("xlabel", "Predicted label")))
    ax.set_ylabel(str(plot_cfg.get("ylabel", "True label")))

    if annot:
        thresh = float(np.nanmax(cm)) / 2.0 if cm.size else 0.5
        for i in range(n_classes):
            for j in range(n_classes):
                v = cm[i, j]
                text = _format_cell(
                    float(v), int(cm_raw[i, j]),
                    normalize=normalize, show_counts=show_counts,
                )
                ax.text(
                    j, i, text,
                    ha="center", va="center",
                    color="white" if v > thresh else "black",
                    fontsize=plt.rcParams.get("xtick.labelsize", 7),
                )

    metrics = {
        "n_classes": n_classes,
        "support": int(len(df)),
        "matrix": cm.tolist(),
        "matrix_counts": cm_raw.tolist(),
        "normalize": normalize,
        "class_names": names,
    }
    return PlotResult(fig=fig, ax=ax, metrics=metrics)
