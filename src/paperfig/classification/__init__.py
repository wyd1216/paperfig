"""Classification figure workflows.

Public API exposes the standardized input contract and IO helpers. Downstream
modules (metrics, plots, export) must consume the standardized DataFrame from
:func:`paperfig.classification.io.load_predictions` and never read raw files.
"""

from paperfig.classification.io import load_metadata, load_predictions
from paperfig.classification.metadata import ClassificationMetadata
from paperfig.classification.registry import get as get_plot_fn
from paperfig.classification.registry import names as plot_type_names
from paperfig.classification.registry import register as register_plot
from paperfig.classification.runner import run
from paperfig.classification.schema import (
    OPTIONAL_COLUMNS,
    PROB_COLUMN_PATTERN,
    REQUIRED_COLUMNS,
    SchemaError,
    prob_columns,
    validate_predictions,
)
from paperfig.classification.utils import PlotResult, filter_dataframe, save_figure

# Importing the plots package triggers plot-type registration.
from paperfig.classification import plots  # noqa: F401  (registration side-effects)

__all__ = [
    "ClassificationMetadata",
    "OPTIONAL_COLUMNS",
    "PROB_COLUMN_PATTERN",
    "PlotResult",
    "REQUIRED_COLUMNS",
    "SchemaError",
    "filter_dataframe",
    "get_plot_fn",
    "load_metadata",
    "load_predictions",
    "plot_type_names",
    "prob_columns",
    "register_plot",
    "run",
    "save_figure",
    "validate_predictions",
]
