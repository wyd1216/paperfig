"""Markdown report generation from manifest.json.

The report is fully derived from the manifest. It never reloads raw prediction
data, never recomputes metrics, and never regenerates figures.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from jinja2 import Environment, FileSystemLoader, select_autoescape

if TYPE_CHECKING:
    from omegaconf import DictConfig


def _templates_dir() -> Path:
    here = Path(__file__).resolve()
    return here.parent / "templates"


def _env() -> Environment:
    env = Environment(
        loader=FileSystemLoader(str(_templates_dir())),
        autoescape=select_autoescape(disabled_extensions=("md", "j2")),
        trim_blocks=False,
        lstrip_blocks=False,
        keep_trailing_newline=True,
    )
    env.filters["json"] = lambda v, indent=2: json.dumps(v, indent=indent, ensure_ascii=False)
    return env


def _relpath(path_str: str | None, base: Path) -> str | None:
    if not path_str:
        return None
    p = Path(path_str)
    try:
        return str(p.relative_to(base))
    except ValueError:
        return path_str


def render_report(
    manifest: dict[str, Any],
    output_path: str | Path,
    *,
    cfg: "DictConfig | None" = None,
    template_name: str | None = None,
) -> Path:
    """Render the report Markdown next to the manifest."""
    output_path = Path(output_path)
    template = template_name or (
        cfg.report.template if cfg is not None and "report" in cfg else "report.md.j2"
    )
    title = cfg.report.title if cfg is not None and "report" in cfg else "Classification figures"

    env = _env()
    tmpl = env.get_template(template)
    rendered = tmpl.render(manifest=manifest, title=title)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(rendered, encoding="utf-8")
    return output_path


def render_report_from_file(
    manifest_path: str | Path,
    output_path: str | Path | None = None,
    *,
    template_name: str | None = None,
    title: str = "Classification figures",
) -> Path:
    """Render a report from a manifest already on disk (no recomputation)."""
    manifest_path = Path(manifest_path)
    with manifest_path.open("r", encoding="utf-8") as fh:
        manifest = json.load(fh)
    output_path = Path(output_path) if output_path else manifest_path.with_name("report.md")

    env = _env()
    tmpl = env.get_template(template_name or "report.md.j2")
    rendered = tmpl.render(manifest=manifest, title=title)
    output_path.write_text(rendered, encoding="utf-8")
    return output_path


__all__ = ["render_report", "render_report_from_file"]
