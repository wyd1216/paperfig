"""CLI entry point for classification figure workflows."""

import typer

app = typer.Typer(
    help="Classification figure workflows.",
    invoke_without_command=True,
)


@app.callback()
def main(ctx: typer.Context) -> None:
    """Show help until classification commands are added."""
    if ctx.invoked_subcommand is None:
        typer.echo(ctx.get_help())
        raise typer.Exit()
