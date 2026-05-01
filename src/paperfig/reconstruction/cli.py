"""CLI entry point for reconstruction figure workflows."""

import typer

app = typer.Typer(
    help="Reconstruction figure workflows.",
    invoke_without_command=True,
)


@app.callback()
def main(ctx: typer.Context) -> None:
    """Show help until reconstruction commands are added."""
    if ctx.invoked_subcommand is None:
        typer.echo(ctx.get_help())
        raise typer.Exit()
