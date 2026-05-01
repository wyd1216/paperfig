"""CLI entry point for segmentation figure workflows."""

import typer

app = typer.Typer(
    help="Segmentation figure workflows.",
    invoke_without_command=True,
)


@app.callback()
def main(ctx: typer.Context) -> None:
    """Show help until segmentation commands are added."""
    if ctx.invoked_subcommand is None:
        typer.echo(ctx.get_help())
        raise typer.Exit()
