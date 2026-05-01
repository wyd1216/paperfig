"""Top-level CLI for task-specific figure workflows."""

import typer

from paperfig.classification.cli import app as classification_app
from paperfig.reconstruction.cli import app as reconstruction_app
from paperfig.segmentation.cli import app as segmentation_app

app = typer.Typer(
    help="Generate publication-quality research figures.",
    no_args_is_help=True,
)

app.add_typer(classification_app, name="classification")
app.add_typer(segmentation_app, name="segmentation")
app.add_typer(reconstruction_app, name="reconstruction")


if __name__ == "__main__":
    app()
