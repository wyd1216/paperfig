"""Markdown report generation from manifest.json.

The report is fully derived from the manifest. It never reloads raw prediction
data, never recomputes metrics, and never regenerates figures.
"""

from __future__ import annotations

import json
import textwrap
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


_MISSING = object()


def _cfg_get(cfg: "DictConfig | None", path: tuple[str, ...], default: Any) -> Any:
    if cfg is None:
        return default
    cur: Any = cfg
    for key in path:
        if hasattr(cur, "get"):
            cur = cur.get(key, _MISSING)
        elif isinstance(cur, dict):
            cur = cur.get(key, _MISSING)
        else:
            cur = getattr(cur, key, _MISSING)
        if cur is _MISSING:
            return default
    return cur


def _report_options(cfg: "DictConfig | None" = None) -> dict[str, Any]:
    return {
        "markdown_image_width_px": int(
            _cfg_get(cfg, ("report", "markdown", "image_width_px"), 520)
        ),
        "markdown_image_width_percent": int(
            _cfg_get(cfg, ("report", "markdown", "image_width_percent"), 72)
        ),
        "pdf_enabled": bool(_cfg_get(cfg, ("report", "pdf", "enabled"), True)),
        "pdf_name": str(_cfg_get(cfg, ("report", "pdf", "name"), "report.pdf")),
        "pdf_page_size": str(_cfg_get(cfg, ("report", "pdf", "page_size"), "A4")),
        "pdf_image_max_width_in": float(
            _cfg_get(cfg, ("report", "pdf", "image_max_width_in"), 6.6)
        ),
        "pdf_image_max_height_in": float(
            _cfg_get(cfg, ("report", "pdf", "image_max_height_in"), 4.4)
        ),
    }


def _page_size_inches(name: str) -> tuple[float, float]:
    key = name.strip().lower()
    if key == "letter":
        return (8.5, 11.0)
    return (8.27, 11.69)


def _wrap(text: Any, width: int = 92) -> str:
    value = "" if text is None else str(text)
    if not value:
        return ""
    return "\n".join(textwrap.wrap(value, width=width, break_long_words=False))


def _fmt_num(value: Any, digits: int = 3) -> str:
    if value is None:
        return "-"
    if isinstance(value, (int, float)):
        return f"{value:.{digits}f}"
    return str(value)


def _fmt_ci(ci: Any) -> str:
    if not ci or len(ci) < 2:
        return "-"
    return f"{float(ci[0]):.3f}-{float(ci[1]):.3f}"


def _new_pdf_page(page_size: tuple[float, float]):
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=page_size)
    fig.patch.set_facecolor("#F7F9FB")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    return fig, ax


def _draw_footer(ax, page_no: int) -> None:
    ax.text(
        0.06,
        0.035,
        "paperfig classification report",
        transform=ax.transAxes,
        ha="left",
        va="center",
        fontsize=7,
        color="#667085",
    )
    ax.text(
        0.94,
        0.035,
        str(page_no),
        transform=ax.transAxes,
        ha="right",
        va="center",
        fontsize=7,
        color="#667085",
    )


def _metric_card(ax, x: float, y: float, w: float, h: float, label: str, value: Any) -> None:
    from matplotlib.patches import FancyBboxPatch

    card = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        transform=ax.transAxes,
        linewidth=0.6,
        edgecolor="#D0D5DD",
        facecolor="white",
    )
    ax.add_patch(card)
    ax.text(x + 0.025, y + h - 0.035, label, transform=ax.transAxes,
            ha="left", va="top", fontsize=7, color="#667085")
    ax.text(x + 0.025, y + 0.035, str(value), transform=ax.transAxes,
            ha="left", va="bottom", fontsize=15, color="#101828", fontweight="bold")


def _draw_text_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    lines: list[str],
) -> None:
    from matplotlib.patches import FancyBboxPatch

    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.014,rounding_size=0.014",
        transform=ax.transAxes,
        linewidth=0.6,
        edgecolor="#D0D5DD",
        facecolor="white",
    )
    ax.add_patch(box)
    ax.text(x + 0.02, y + h - 0.03, title, transform=ax.transAxes,
            ha="left", va="top", fontsize=8, color="#101828", fontweight="bold")
    body = "\n".join(lines[:9])
    ax.text(x + 0.02, y + h - 0.065, body, transform=ax.transAxes,
            ha="left", va="top", fontsize=7.2, color="#344054", linespacing=1.35)


def _metric_lines(record: dict[str, Any]) -> list[str]:
    metrics = record.get("metrics") or {}
    fig_type = record.get("type")
    if fig_type == "roc":
        lines = ["ROC AUC by group"]
        for curve in metrics.get("curves", [])[:5]:
            lines.append(
                f"{curve.get('label') or 'Model'}: AUC {_fmt_num(curve.get('auc'))}; "
                f"95% CI {_fmt_ci(curve.get('ci'))}"
            )
        return lines
    if fig_type == "pr_curve":
        lines = [f"Positive prevalence: {_fmt_num(metrics.get('prevalence'))}"]
        for curve in metrics.get("curves", [])[:5]:
            lines.append(f"{curve.get('label') or 'Model'}: AP {_fmt_num(curve.get('ap'))}")
        return lines
    if fig_type == "confusion_matrix":
        return [
            f"Classes: {', '.join(metrics.get('class_names') or [])}",
            f"Support: {metrics.get('support', '-')} samples",
            f"Normalization: {metrics.get('normalize') or 'none'}",
        ]
    if fig_type == "decision_curve":
        threshold_range = metrics.get("threshold_range") or [None, None]
        y_lim = metrics.get("y_lim") or [None, None]
        return [
            f"Curves: {metrics.get('n_curves', '-')}",
            f"Prevalence: {_fmt_num(metrics.get('prevalence'))}",
            f"Threshold range: {_fmt_num(threshold_range[0])}-{_fmt_num(threshold_range[1])}",
            f"Y-axis: {_fmt_num(y_lim[0])}-{_fmt_num(y_lim[1])}",
        ]
    if fig_type == "calibration":
        return [
            f"{curve.get('label') or 'Model'}: Brier {_fmt_num(curve.get('brier'))}"
            for curve in metrics.get("curves", [])[:6]
        ] or ["Calibration summary"]
    if fig_type == "metric_barplot":
        groups = metrics.get("groups") or []
        values = metrics.get("values") or {}
        return [f"Groups: {len(groups)}", f"Metrics: {', '.join(values.keys())}"]
    if fig_type == "threshold_curve":
        return [
            f"Default threshold: {_fmt_num(metrics.get('default_threshold'), 2)}",
            f"Youden-optimal threshold: {_fmt_num(metrics.get('best_threshold_youden'), 2)}",
            f"Best Youden J: {_fmt_num(metrics.get('best_youden_value'))}",
        ]
    return [f"Type: {fig_type or '-'}"]


def _figure_image_path(record: dict[str, Any], base_dir: Path) -> Path | None:
    output_files = record.get("output_files") or {}
    png_path = output_files.get("png")
    if not png_path:
        return None
    path = Path(png_path)
    return path if path.is_absolute() else base_dir / path


def _draw_cover_page(pdf, manifest: dict[str, Any], title: str, page_size: tuple[float, float]) -> int:
    from matplotlib.patches import Rectangle

    fig, ax = _new_pdf_page(page_size)
    ax.add_patch(Rectangle((0, 0.82), 1, 0.18, transform=ax.transAxes, color="#0B3A53"))
    ax.text(0.06, 0.925, title, transform=ax.transAxes, ha="left", va="top",
            fontsize=24, color="white", fontweight="bold")
    ax.text(0.06, 0.855, "Client-ready classification figure report",
            transform=ax.transAxes, ha="left", va="top", fontsize=11, color="#D7E8F2")
    generated = manifest.get("generated_at", "-")
    ax.text(0.94, 0.855, f"Generated: {generated}", transform=ax.transAxes,
            ha="right", va="top", fontsize=8, color="#D7E8F2")

    summary = manifest.get("summary") or {}
    data = manifest.get("data") or {}
    _metric_card(ax, 0.06, 0.68, 0.19, 0.10, "Rows", data.get("rows", "-"))
    _metric_card(ax, 0.28, 0.68, 0.19, 0.10, "Classes", data.get("n_classes", "-"))
    _metric_card(ax, 0.50, 0.68, 0.19, 0.10, "Figures OK", summary.get("succeeded", "-"))
    _metric_card(ax, 0.72, 0.68, 0.19, 0.10, "Skipped", summary.get("skipped", "-"))

    lines = [
        f"Predictions: {data.get('predictions', '-')}",
        f"Metadata: {data.get('metadata') or '-'}",
        f"Highlight group: {data.get('highlight_group') or '-'}",
        f"Figure set: {(manifest.get('figure_set') or {}).get('name', '-')}",
        f"Output formats: {', '.join((manifest.get('output') or {}).get('formats') or [])}",
    ]
    _draw_text_box(ax, 0.06, 0.43, 0.88, 0.18, "Run context", lines)
    _draw_text_box(
        ax,
        0.06,
        0.18,
        0.88,
        0.18,
        "Delivery notes",
        [
            "Figures are generated from the manifest and standardized prediction schema.",
            "PDF pages use compact, fixed image bounds for client-facing review.",
            "Source figure files remain available in the figures directory for manuscript layout.",
        ],
    )
    _draw_footer(ax, 1)
    pdf.savefig(fig)
    import matplotlib.pyplot as plt

    plt.close(fig)
    return 1


def _draw_overview_page(
    pdf,
    manifest: dict[str, Any],
    page_size: tuple[float, float],
    page_no: int,
) -> int:
    fig, ax = _new_pdf_page(page_size)
    ax.text(0.06, 0.94, "Figure overview", transform=ax.transAxes,
            ha="left", va="top", fontsize=17, color="#101828", fontweight="bold")
    ax.text(0.06, 0.905, "Status, section, and plot type", transform=ax.transAxes,
            ha="left", va="top", fontsize=9, color="#667085")
    y = 0.85
    header = "ID                              Type              Section                         Status"
    ax.text(0.06, y, header, transform=ax.transAxes, ha="left", va="top",
            fontsize=7.2, color="#101828", family="monospace", fontweight="bold")
    y -= 0.03
    for record in manifest.get("figures", [])[:24]:
        line = (
            f"{str(record.get('id', '-'))[:30]:30}  "
            f"{str(record.get('type', '-'))[:15]:15} "
            f"{str(record.get('section', '-'))[:30]:30} "
            f"{str(record.get('status', '-'))[:8]:8}"
        )
        ax.text(0.06, y, line, transform=ax.transAxes, ha="left", va="top",
                fontsize=6.8, color="#344054", family="monospace")
        y -= 0.026
        if y < 0.08:
            break
    _draw_footer(ax, page_no)
    pdf.savefig(fig)
    import matplotlib.pyplot as plt

    plt.close(fig)
    return page_no


def _draw_figure_page(
    pdf,
    record: dict[str, Any],
    *,
    base_dir: Path,
    page_size: tuple[float, float],
    options: dict[str, Any],
    page_no: int,
) -> int:
    import matplotlib.image as mpimg
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fig, ax = _new_pdf_page(page_size)
    ax.add_patch(Rectangle((0, 0.955), 1, 0.045, transform=ax.transAxes, color="#0B3A53"))
    ax.text(0.06, 0.978, record.get("section") or "Results", transform=ax.transAxes,
            ha="left", va="center", fontsize=8, color="white", fontweight="bold")
    ax.text(0.06, 0.925, record.get("title") or record.get("id") or "Figure",
            transform=ax.transAxes, ha="left", va="top", fontsize=13.5,
            color="#101828", fontweight="bold")
    ax.text(0.06, 0.895, f"ID: {record.get('id', '-')}  |  Type: {record.get('type', '-')}",
            transform=ax.transAxes, ha="left", va="top", fontsize=7.5, color="#667085")

    page_w, page_h = page_size
    img_w = min(float(options["pdf_image_max_width_in"]), page_w - 1.0) / page_w
    img_h = min(float(options["pdf_image_max_height_in"]), page_h - 4.5) / page_h
    img_x = (1.0 - img_w) / 2.0
    img_y = 0.405
    image_path = _figure_image_path(record, base_dir)
    if image_path is not None and image_path.exists():
        img = mpimg.imread(image_path)
        img_ax = fig.add_axes([img_x, img_y, img_w, img_h])
        img_ax.imshow(img)
        img_ax.set_axis_off()
    else:
        ax.text(0.5, img_y + img_h / 2.0, "Preview image unavailable",
                transform=ax.transAxes, ha="center", va="center", fontsize=10, color="#667085")

    caption = _wrap(record.get("caption") or "", width=105)
    _draw_text_box(ax, 0.06, 0.245, 0.88, 0.115, "Caption", caption.splitlines() or ["-"])
    _draw_text_box(ax, 0.06, 0.105, 0.88, 0.105, "Key metrics", _metric_lines(record))
    _draw_footer(ax, page_no)
    pdf.savefig(fig)
    plt.close(fig)
    return page_no


def render_pdf_report(
    manifest: dict[str, Any],
    output_path: str | Path,
    *,
    title: str = "Classification figures",
    cfg: "DictConfig | None" = None,
    options: dict[str, Any] | None = None,
) -> Path:
    """Render a compact client-facing PDF report from a manifest."""
    from matplotlib.backends.backend_pdf import PdfPages

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    opts = options or _report_options(cfg)
    page_size = _page_size_inches(str(opts["pdf_page_size"]))
    base_dir = output_path.parent

    page_no = 1
    ok_figures = [f for f in manifest.get("figures", []) if f.get("status") == "ok"]
    with PdfPages(output_path) as pdf:
        _draw_cover_page(pdf, manifest, title, page_size)
        page_no += 1
        _draw_overview_page(pdf, manifest, page_size, page_no)
        page_no += 1
        for record in ok_figures:
            _draw_figure_page(
                pdf,
                record,
                base_dir=base_dir,
                page_size=page_size,
                options=opts,
                page_no=page_no,
            )
            page_no += 1
    return output_path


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
    report_options = _report_options(cfg)

    env = _env()
    tmpl = env.get_template(template)
    rendered = tmpl.render(manifest=manifest, title=title, report_options=report_options)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(rendered, encoding="utf-8")
    if report_options["pdf_enabled"]:
        render_pdf_report(
            manifest,
            output_path.with_name(report_options["pdf_name"]),
            title=title,
            cfg=cfg,
            options=report_options,
        )
    return output_path


def render_report_from_file(
    manifest_path: str | Path,
    output_path: str | Path | None = None,
    *,
    template_name: str | None = None,
    title: str = "Classification figures",
    render_pdf: bool = True,
) -> Path:
    """Render a report from a manifest already on disk (no recomputation)."""
    manifest_path = Path(manifest_path)
    with manifest_path.open("r", encoding="utf-8") as fh:
        manifest = json.load(fh)
    output_path = Path(output_path) if output_path else manifest_path.with_name("report.md")

    env = _env()
    tmpl = env.get_template(template_name or "report.md.j2")
    report_options = _report_options(None)
    report_options["pdf_enabled"] = render_pdf
    rendered = tmpl.render(manifest=manifest, title=title, report_options=report_options)
    output_path.write_text(rendered, encoding="utf-8")
    if render_pdf:
        render_pdf_report(
            manifest,
            output_path.with_suffix(".pdf"),
            title=title,
            options=report_options,
        )
    return output_path


__all__ = ["render_pdf_report", "render_report", "render_report_from_file"]
