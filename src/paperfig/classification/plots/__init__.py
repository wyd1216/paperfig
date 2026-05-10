"""Classification plot modules.

Importing this package triggers registration of each plot type with the
central :mod:`paperfig.classification.registry`.
"""

from paperfig.classification.plots import (  # noqa: F401  (registration side-effects)
    calibration,
    case_gradcam_panel,
    confusion_matrix,
    decision_curve,
    grouped_confusion_matrices,
    metric_barplot,
    paired_auc_delta_forest,
    paired_decision_changes,
    per_class_metric_heatmap,
    probability_shift,
    pr_curve,
    roc,
    score_distribution,
    subgroup_auc_delta_forest,
    threshold_curve,
)

__all__ = [
    "calibration",
    "case_gradcam_panel",
    "confusion_matrix",
    "decision_curve",
    "grouped_confusion_matrices",
    "metric_barplot",
    "paired_auc_delta_forest",
    "paired_decision_changes",
    "per_class_metric_heatmap",
    "probability_shift",
    "pr_curve",
    "roc",
    "score_distribution",
    "subgroup_auc_delta_forest",
    "threshold_curve",
]
