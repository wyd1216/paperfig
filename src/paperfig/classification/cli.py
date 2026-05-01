"""CLI entry point for classification figure workflows."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer

from paperfig.classification.config import load_config, to_yaml
from paperfig.classification.io import load_predictions
from paperfig.classification.registry import names as plot_type_names
from paperfig.classification.report import render_report_from_file
from paperfig.classification.runner import run as run_pipeline
from paperfig.classification.schema import prob_columns, validate_predictions

# Importing the plots package registers all plot types in the global registry.
from paperfig.classification import plots  # noqa: F401

app = typer.Typer(
    help="Classification figure workflows.",
    no_args_is_help=True,
)


def _parse_overrides(
    predictions: Optional[Path],
    metadata: Optional[Path],
    extra: list[str] | None,
) -> list[str]:
    overrides: list[str] = list(extra or [])
    if predictions is not None:
        overrides.append(f"input.predictions={predictions}")
    if metadata is not None:
        overrides.append(f"input.metadata={metadata}")
    return overrides


@app.command("show-config")
def show_config(
    predictions: Optional[Path] = typer.Option(None, "--predictions", "-p"),
    metadata: Optional[Path] = typer.Option(None, "--metadata", "-m"),
    overrides: Optional[list[str]] = typer.Argument(None),
) -> None:
    """Print the resolved Hydra configuration."""
    cfg = load_config(_parse_overrides(predictions, metadata, overrides))
    typer.echo(to_yaml(cfg))


@app.command("validate")
def validate(
    predictions: Optional[Path] = typer.Option(None, "--predictions", "-p"),
    metadata: Optional[Path] = typer.Option(None, "--metadata", "-m"),
    strict: bool = typer.Option(True, "--strict/--no-strict"),
    allow_legacy: Optional[bool] = typer.Option(
        None, "--allow-legacy/--no-allow-legacy"
    ),
    overrides: Optional[list[str]] = typer.Argument(None),
) -> None:
    """Validate a predictions file against the standard schema."""
    cfg = load_config(_parse_overrides(predictions, metadata, overrides))
    pred_path = Path(cfg.input.predictions)
    meta_path = Path(cfg.input.metadata) if cfg.input.metadata else None
    use_legacy = cfg.input.allow_legacy if allow_legacy is None else allow_legacy
    use_strict = cfg.input.strict and strict

    try:
        df = load_predictions(
            pred_path,
            metadata=meta_path,
            validate=False,
            allow_legacy=use_legacy,
        )
    except FileNotFoundError as exc:
        raise typer.BadParameter(str(exc)) from exc

    meta = df.attrs.get("metadata")
    issues = validate_predictions(df, meta, strict=False)

    typer.echo(f"file:     {pred_path}")
    typer.echo(f"rows:     {len(df)}")
    typer.echo(f"columns:  {list(df.columns)}")
    typer.echo(f"prob_*:   {prob_columns(df)}")
    typer.echo(f"splits:   {sorted(df['split'].astype(str).unique())}")
    typer.echo(f"metadata: {meta}")

    if issues:
        typer.echo("\nschema messages:")
        for msg in issues:
            typer.echo(f"  - {msg}")
        if use_strict:
            raise typer.Exit(code=1)
    else:
        typer.echo("\nschema: OK")


@app.command("info")
def info(
    predictions: Optional[Path] = typer.Option(None, "--predictions", "-p"),
    metadata: Optional[Path] = typer.Option(None, "--metadata", "-m"),
    overrides: Optional[list[str]] = typer.Argument(None),
) -> None:
    """Show a quick summary of a predictions file."""
    cfg = load_config(_parse_overrides(predictions, metadata, overrides))
    df = load_predictions(
        Path(cfg.input.predictions),
        metadata=Path(cfg.input.metadata) if cfg.input.metadata else None,
        validate=True,
        allow_legacy=cfg.input.allow_legacy,
        strict=cfg.input.strict,
    )
    typer.echo(f"rows: {len(df)}")
    typer.echo("class distribution (y_true):")
    typer.echo(df["y_true"].value_counts().sort_index().to_string())
    typer.echo("\nsplit distribution:")
    typer.echo(df["split"].value_counts().to_string())


@app.command("list-plots")
def list_plots() -> None:
    """List all registered plot types."""
    for name in plot_type_names():
        typer.echo(name)


@app.command("generate")
def generate(
    predictions: Optional[Path] = typer.Option(None, "--predictions", "-p"),
    metadata: Optional[Path] = typer.Option(None, "--metadata", "-m"),
    figure_set: Optional[str] = typer.Option(None, "--figure-set", "-s", help="figure_set name (overrides config)."),
    overrides: Optional[list[str]] = typer.Argument(None),
) -> None:
    """Generate all figures, manifest.json, and report.md."""
    extra = list(overrides or [])
    if figure_set is not None:
        extra.append(f"figure_set={figure_set}")
        extra.append(f"figure_set_name={figure_set}")
    manifest = run_pipeline(_parse_overrides(predictions, metadata, extra))
    s = manifest["summary"]
    typer.echo(
        f"done: {s['succeeded']}/{s['total']} ok"
        f" ({s['failed']} failed, {s['skipped']} skipped)"
    )
    typer.echo(f"output dir: {manifest['output']['dir']}")
    if s["failed"]:
        raise typer.Exit(code=1)


@app.command("report")
def report(
    manifest: Path = typer.Option(..., "--manifest", "-M", help="Path to manifest.json."),
    output: Optional[Path] = typer.Option(None, "--output", "-o"),
    pdf: bool = typer.Option(True, "--pdf/--no-pdf", help="Also render a compact PDF report."),
) -> None:
    """Re-render report.md, and optionally report.pdf, from an existing manifest.json."""
    out = render_report_from_file(manifest, output, render_pdf=pdf)
    typer.echo(f"wrote {out}")
    if pdf:
        typer.echo(f"wrote {out.with_suffix('.pdf')}")


if __name__ == "__main__":
    app()
