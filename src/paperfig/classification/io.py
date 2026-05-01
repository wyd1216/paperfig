"""Input layer for classification predictions.

Only this module touches raw files. Everything downstream consumes the
standardized :class:`pandas.DataFrame` returned by :func:`load_predictions`.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from paperfig.classification.metadata import ClassificationMetadata
from paperfig.classification.schema import (
    PROB_COLUMN_PATTERN,
    SchemaError,
    prob_columns,
    validate_predictions,
)

if TYPE_CHECKING:
    import pandas as pd


_LEGACY_RENAMES: dict[str, str] = {
    # legacy plaque-classification column → standard column
    "id": "sample_id",
    "true_label": "y_true",
    "pred_label": "y_pred",
    "score_class_0": "prob_0",
    "score_class_1": "prob_1",
    "score_class_2": "prob_2",
    "score_class_3": "prob_3",
    "score_class_4": "prob_4",
    "score_class_5": "prob_5",
}

_LEGACY_DROP: tuple[str, ...] = (
    "true_class_name",
    "pred_class_name",
    "confidence",
)


def _read_table(path: Path) -> "pd.DataFrame":
    import pandas as pd

    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in (".parquet", ".pq"):
        return pd.read_parquet(path)
    raise ValueError(
        f"Unsupported predictions file extension {suffix!r}; expected .csv or .parquet"
    )


def _normalize(df: "pd.DataFrame", *, allow_legacy: bool) -> "pd.DataFrame":
    if allow_legacy:
        renames = {k: v for k, v in _LEGACY_RENAMES.items() if k in df.columns and v not in df.columns}
        if renames:
            df = df.rename(columns=renames)
        drop = [c for c in _LEGACY_DROP if c in df.columns]
        if drop:
            df = df.drop(columns=drop)

    if "sample_id" in df.columns:
        df = df.assign(sample_id=df["sample_id"].astype(str))

    for col in ("y_true", "y_pred"):
        if col in df.columns:
            df[col] = df[col].astype("int64")

    for col in df.columns:
        if PROB_COLUMN_PATTERN.match(col):
            df[col] = df[col].astype("float64")

    return df


def load_predictions(
    path: str | Path,
    *,
    metadata: ClassificationMetadata | str | Path | None = None,
    validate: bool = True,
    allow_legacy: bool = True,
    strict: bool = True,
) -> "pd.DataFrame":
    """Load a predictions file into the standardized DataFrame.

    Parameters
    ----------
    path:
        Path to ``predictions.csv`` or ``predictions.parquet``.
    metadata:
        Optional :class:`ClassificationMetadata`, path to a ``metadata.yaml``,
        or ``None``. When ``None``, the loader looks for a sibling
        ``metadata.yaml`` and uses it if present.
    validate:
        Run :func:`validate_predictions` after normalization.
    allow_legacy:
        Auto-rename a small set of legacy column names (e.g. ``id`` →
        ``sample_id``, ``score_class_0`` → ``prob_0``). Set ``False`` to
        enforce the strict standard schema.
    strict:
        Forwarded to :func:`validate_predictions`.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Predictions file not found: {path}")

    df = _read_table(path)
    df = _normalize(df, allow_legacy=allow_legacy)

    if metadata is None:
        sibling = path.with_name("metadata.yaml")
        meta_obj: ClassificationMetadata | None = (
            ClassificationMetadata.from_yaml(sibling) if sibling.exists() else None
        )
    elif isinstance(metadata, ClassificationMetadata):
        meta_obj = metadata
    else:
        meta_obj = ClassificationMetadata.from_yaml(metadata)

    if validate:
        issues = validate_predictions(df, meta_obj, strict=strict)
        if issues and not strict:
            # surface soft warnings via the standard logging facility
            import logging

            logger = logging.getLogger(__name__)
            for issue in issues:
                logger.warning("predictions schema issue: %s", issue)

    df.attrs["metadata"] = meta_obj
    df.attrs["source_path"] = str(path)
    df.attrs["prob_columns"] = prob_columns(df)
    return df


def load_metadata(path: str | Path) -> ClassificationMetadata:
    """Load a ``metadata.yaml`` file."""
    return ClassificationMetadata.from_yaml(path)


__all__ = [
    "SchemaError",
    "load_metadata",
    "load_predictions",
]
