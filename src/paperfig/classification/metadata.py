"""Metadata sidecar for classification predictions.

A ``metadata.yaml`` sits next to ``predictions.csv`` / ``predictions.parquet``
and stores task-level information that must NOT live inside the predictions
table itself (class names, positive class, task type, etc.).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import yaml

TaskType = Literal["binary", "multiclass"]


@dataclass(slots=True)
class ClassificationMetadata:
    """Task-level metadata describing a predictions file."""

    task_type: TaskType
    n_classes: int
    class_names: list[str] = field(default_factory=list)
    positive_class: int | None = None
    default_threshold: float | None = None
    dataset_name: str | None = None
    notes: str | None = None

    def __post_init__(self) -> None:
        if self.task_type not in ("binary", "multiclass"):
            raise ValueError(
                f"task_type must be 'binary' or 'multiclass', got {self.task_type!r}"
            )
        if self.n_classes < 2:
            raise ValueError(f"n_classes must be >= 2, got {self.n_classes}")
        if self.task_type == "binary" and self.n_classes != 2:
            raise ValueError("binary task_type requires n_classes == 2")
        if self.class_names and len(self.class_names) != self.n_classes:
            raise ValueError(
                f"class_names length {len(self.class_names)} != n_classes {self.n_classes}"
            )
        if self.positive_class is not None and not 0 <= self.positive_class < self.n_classes:
            raise ValueError(
                f"positive_class={self.positive_class} out of range [0, {self.n_classes})"
            )
        if self.task_type == "binary" and self.positive_class is None:
            self.positive_class = 1

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ClassificationMetadata":
        path = Path(path)
        with path.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        if not isinstance(data, dict):
            raise ValueError(f"metadata file {path} must contain a YAML mapping")
        allowed = {f for f in cls.__dataclass_fields__}
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(f"Unknown metadata keys in {path}: {sorted(unknown)}")
        return cls(**data)
