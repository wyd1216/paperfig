"""Classification plot modules.

Importing this package triggers registration of each plot type with the
central :mod:`paperfig.classification.registry`.
"""

from paperfig.classification.plots import (  # noqa: F401  (registration side-effects)
    calibration,
    confusion_matrix,
    decision_curve,
    metric_barplot,
    per_class_metric_heatmap,
    pr_curve,
    roc,
    score_distribution,
    threshold_curve,
)

__all__ = [
    "calibration",
    "confusion_matrix",
    "decision_curve",
    "metric_barplot",
    "per_class_metric_heatmap",
    "pr_curve",
    "roc",
    "score_distribution",
    "threshold_curve",
]
