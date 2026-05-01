"""Schema definition and validation for classification predictions.

The input contract is documented in
``.agents/skills/paperfig-architecture/references/classification-input.md`` and
in the project Quarto book (``docs/classification/input-schema.qmd``).
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import pandas as pd

    from paperfig.classification.metadata import ClassificationMetadata


REQUIRED_COLUMNS: tuple[str, ...] = ("sample_id", "split", "y_true", "y_pred")
"""Non-probability columns that must always be present."""

OPTIONAL_COLUMNS: tuple[str, ...] = (
    "dataset_name",
    "experiment_id",
    "run_id",
    "model_name",
    "model_version",
    "fold",
    "threshold",
    # medical imaging extensions
    "patient_id",
    "study_id",
    "image_id",
    "center_id",
    "modality",
)
"""Columns recognized by the loader but not required."""

PROB_COLUMN_PATTERN = re.compile(r"^prob_(\d+)$")
"""Regex matching probability columns, e.g. ``prob_0``, ``prob_1``."""

ALLOWED_SPLITS: frozenset[str] = frozenset(
    {"train", "val", "validation", "test", "external_test"}
)
"""Recognized split labels. Unknown labels trigger a warning, not an error."""

PROB_SUM_TOLERANCE: float = 1e-3


class SchemaError(ValueError):
    """Raised when a predictions DataFrame violates the schema contract."""


def prob_columns(df: "pd.DataFrame") -> list[str]:
    """Return the ``prob_*`` columns of *df*, sorted by class index."""
    matches = [(int(m.group(1)), col) for col in df.columns if (m := PROB_COLUMN_PATTERN.match(col))]
    matches.sort(key=lambda x: x[0])
    return [col for _, col in matches]


def _prob_class_indices(df: "pd.DataFrame") -> list[int]:
    return sorted(
        int(m.group(1)) for col in df.columns if (m := PROB_COLUMN_PATTERN.match(col))
    )


def validate_predictions(
    df: "pd.DataFrame",
    metadata: "ClassificationMetadata | None" = None,
    *,
    strict: bool = True,
) -> list[str]:
    """Validate the predictions DataFrame against the standard schema.

    Parameters
    ----------
    df:
        DataFrame produced by :func:`paperfig.classification.io.load_predictions`.
    metadata:
        Optional metadata. When supplied, ``n_classes`` is cross-checked against
        the probability columns and ``y_true`` / ``y_pred`` ranges.
    strict:
        If ``True`` (default) any violation raises :class:`SchemaError`.
        If ``False`` violations are returned as a list of message strings.

    Returns
    -------
    list[str]
        List of warning messages (only soft issues, e.g. probability sums).
        Hard errors are raised when ``strict`` is ``True`` and otherwise
        included in the returned list.
    """
    import pandas as pd  # local import keeps module import cheap

    errors: list[str] = []
    warnings: list[str] = []

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        errors.append(f"Missing required columns: {missing}")

    prob_cols = prob_columns(df)
    if len(prob_cols) < 2:
        errors.append(
            f"At least two probability columns are required (prob_0, prob_1, ...), found {prob_cols}"
        )

    indices = _prob_class_indices(df)
    if indices and indices != list(range(len(indices))):
        errors.append(
            f"Probability columns must be contiguous starting at prob_0, found indices {indices}"
        )

    if errors and strict:
        raise SchemaError("; ".join(errors))

    # column-level checks below assume required columns and prob_cols exist
    if missing or len(prob_cols) < 2:
        if not strict:
            return errors + warnings
        raise SchemaError("; ".join(errors))

    if df["sample_id"].duplicated().any():
        msg = "sample_id must be unique within a predictions file"
        if strict:
            raise SchemaError(msg)
        errors.append(msg)

    for col in ("y_true", "y_pred"):
        series = df[col]
        if not pd.api.types.is_integer_dtype(series):
            # accept numeric that are integer-valued
            if not np.allclose(series.dropna() % 1, 0):
                msg = f"Column {col!r} must be integer class indices starting at 0"
                if strict:
                    raise SchemaError(msg)
                errors.append(msg)
        if (series < 0).any():
            msg = f"Column {col!r} contains negative values; class indices start at 0"
            if strict:
                raise SchemaError(msg)
            errors.append(msg)

    n_prob = len(prob_cols)
    for col in prob_cols:
        s = df[col]
        if not pd.api.types.is_numeric_dtype(s):
            msg = f"Probability column {col!r} must be numeric"
            if strict:
                raise SchemaError(msg)
            errors.append(msg)
            continue
        if ((s < -1e-6) | (s > 1 + 1e-6)).any():
            msg = f"Probability column {col!r} has values outside [0, 1]"
            if strict:
                raise SchemaError(msg)
            errors.append(msg)

    max_class = max(int(df["y_true"].max()), int(df["y_pred"].max()))
    if max_class >= n_prob:
        msg = (
            f"Class index {max_class} present in y_true/y_pred but only "
            f"{n_prob} probability columns ({prob_cols}) provided"
        )
        if strict:
            raise SchemaError(msg)
        errors.append(msg)

    # soft check: probability rows sum to ~1
    prob_sum = df[prob_cols].sum(axis=1)
    bad = (prob_sum - 1.0).abs() > PROB_SUM_TOLERANCE
    if bad.any():
        warnings.append(
            f"{int(bad.sum())} of {len(df)} rows have prob_* not summing to 1 "
            f"within {PROB_SUM_TOLERANCE}"
        )

    if not df["split"].astype(str).isin(ALLOWED_SPLITS).all():
        unknown = sorted(set(df["split"].astype(str)) - ALLOWED_SPLITS)
        warnings.append(f"Unrecognized split labels: {unknown}")

    if metadata is not None:
        if metadata.n_classes != n_prob:
            msg = (
                f"metadata.n_classes={metadata.n_classes} but predictions have "
                f"{n_prob} probability columns"
            )
            if strict:
                raise SchemaError(msg)
            errors.append(msg)
        if metadata.task_type == "binary" and n_prob != 2:
            msg = f"metadata.task_type=binary requires exactly 2 probability columns, found {n_prob}"
            if strict:
                raise SchemaError(msg)
            errors.append(msg)

    return errors + warnings
