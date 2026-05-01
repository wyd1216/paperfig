"""Shared plot helpers (positive-class score extraction, group iteration)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Iterator

import numpy as np

if TYPE_CHECKING:
    import pandas as pd

    from paperfig.classification.metadata import ClassificationMetadata


def positive_class_index(
    metadata: "ClassificationMetadata | None",
    plot_cfg: dict,
    *,
    n_prob_cols: int,
) -> int:
    """Resolve the positive-class index (binary tasks)."""
    explicit = plot_cfg.get("positive_class")
    if explicit is not None:
        idx = int(explicit)
    elif metadata is not None and metadata.positive_class is not None:
        idx = int(metadata.positive_class)
    else:
        idx = 1  # binary convention
    if not 0 <= idx < n_prob_cols:
        raise ValueError(
            f"positive_class={idx} out of range for {n_prob_cols} probability columns"
        )
    return idx


def positive_score(df: "pd.DataFrame", pos_idx: int) -> np.ndarray:
    col = f"prob_{pos_idx}"
    if col not in df.columns:
        raise KeyError(f"Required probability column {col!r} not found in DataFrame")
    return df[col].to_numpy(dtype=float)


def class_label_names(
    metadata: "ClassificationMetadata | None",
    n_classes: int,
) -> list[str]:
    if metadata is not None and metadata.class_names:
        return list(metadata.class_names)
    return [str(i) for i in range(n_classes)]


def iter_groups(
    df: "pd.DataFrame",
    group_col: str | None,
) -> Iterator[tuple[str, "pd.DataFrame"]]:
    """Yield ``(label, sub_df)`` pairs."""
    if not group_col or group_col not in df.columns:
        yield ("", df)
        return
    for key, sub in df.groupby(group_col, sort=True, dropna=False):
        yield (str(key), sub)


def n_prob_cols(df: "pd.DataFrame") -> int:
    return sum(1 for c in df.columns if c.startswith("prob_") and c[5:].isdigit())


__all__ = [
    "class_label_names",
    "iter_groups",
    "n_prob_cols",
    "positive_class_index",
    "positive_score",
]
