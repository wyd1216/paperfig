"""Runner: compose configs, dispatch plot functions, write manifest + report.

Public entry point: :func:`run`.

Responsibilities:
- Resolve the ``highlight_group`` (auto-pick from ``model_name`` if null).
- Substitute ``${highlight_group}`` placeholders inside per-figure filters.
- Inject ``highlight_group`` into every figure's ``plot_cfg`` so plots colour
  the primary group consistently.
- Honour figure ``requires`` declarations (columns / min_unique /
  min_classes) so conditional figures are skipped cleanly when the data
  does not support them.
- Capture per-figure metrics in ``manifest.json`` and render ``report.md``
  via the Jinja2 template (no recomputation).
"""

from __future__ import annotations

import json
import logging
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
from omegaconf import DictConfig, OmegaConf

from paperfig.classification import plots as _plots  # noqa: F401  (registers plot types)
from paperfig.classification.config import load_config, load_figure_config
from paperfig.classification.io import load_predictions
from paperfig.classification.plots._common import n_prob_cols
from paperfig.classification.registry import get as get_plot_fn
from paperfig.classification.report import render_report
from paperfig.classification.style import use_style
from paperfig.classification.utils import filter_dataframe, save_figure

if TYPE_CHECKING:
    import pandas as pd

logger = logging.getLogger(__name__)

_HIGHLIGHT_PLACEHOLDER = "__HIGHLIGHT_GROUP__"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _serializable(obj: Any) -> Any:
    """Best-effort recursive conversion to JSON-friendly types."""
    if isinstance(obj, dict):
        return {str(k): _serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_serializable(v) for v in obj]
    if isinstance(obj, (str, int, bool)) or obj is None:
        return obj
    if isinstance(obj, float):
        import math
        return obj if math.isfinite(obj) else None
    if hasattr(obj, "item"):
        try:
            return _serializable(obj.item())
        except Exception:
            pass
    return str(obj)


def _resolve_output_paths(cfg: DictConfig) -> tuple[Path, Path, Path, Path]:
    out_dir = Path(cfg.output.dir)
    figures_dir = out_dir / cfg.output.figures_subdir
    manifest_path = out_dir / cfg.output.manifest_name
    report_path = out_dir / cfg.output.report_name
    return out_dir, figures_dir, manifest_path, report_path


def _formats_for(figure: DictConfig, cfg: DictConfig) -> list[str]:
    fmts = figure.output.get("formats") if "output" in figure else None
    return list(fmts) if fmts else list(cfg.output.formats)


def _resolve_highlight_group(cfg: DictConfig, df: "pd.DataFrame") -> str | None:
    """Return the configured highlight group, or auto-pick from data."""
    explicit = cfg.get("highlight_group")
    if explicit:
        return str(explicit)
    if "model_name" in df.columns:
        unique = sorted(df["model_name"].dropna().astype(str).unique())
        if unique:
            return unique[0]
    return None


def _substitute_placeholders(value: Any, highlight_group: str | None) -> Any:
    """Recursively replace ``${highlight_group}`` strings with the resolved value."""
    if isinstance(value, str) and value == _HIGHLIGHT_PLACEHOLDER:
        return highlight_group
    if isinstance(value, dict):
        return {k: _substitute_placeholders(v, highlight_group) for k, v in value.items()}
    if isinstance(value, list):
        return [_substitute_placeholders(v, highlight_group) for v in value]
    return value


def _check_requires(
    requires: dict | None,
    df: "pd.DataFrame",
    *,
    n_classes: int,
) -> str | None:
    """Return a skip reason or ``None`` when requirements are met."""
    if not requires:
        return None
    cols: list[str] = list(requires.get("columns", []) or [])
    for c in cols:
        if c not in df.columns:
            return f"required column {c!r} not present"
    min_unique = requires.get("min_unique") or {}
    for c, threshold in min_unique.items():
        if c not in df.columns:
            return f"required column {c!r} not present"
        u = df[c].dropna().astype(str).nunique()
        if u < int(threshold):
            return f"column {c!r} has only {u} unique values (need >= {threshold})"
    min_classes = requires.get("min_classes")
    if min_classes is not None and n_classes < int(min_classes):
        return f"only {n_classes} classes detected (need >= {min_classes})"
    return None


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def run(
    overrides: list[str] | None = None,
    *,
    config_name: str = "config",
) -> dict:
    """Execute the full classification figure pipeline. Returns the manifest dict."""
    cfg = load_config(overrides or [], config_name=config_name)
    out_dir, figures_dir, manifest_path, report_path = _resolve_output_paths(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1) load data
    pred_path = Path(cfg.input.predictions)
    meta_path = Path(cfg.input.metadata) if cfg.input.metadata else None
    df = load_predictions(
        pred_path,
        metadata=meta_path,
        validate=True,
        allow_legacy=cfg.input.allow_legacy,
        strict=cfg.input.strict,
    )
    metadata = df.attrs.get("metadata")
    n_classes = n_prob_cols(df)

    # 2) resolve highlight group
    highlight_group = _resolve_highlight_group(cfg, df)
    if highlight_group:
        logger.info("highlight_group resolved to %r", highlight_group)

    # 3) figure ids from figure_set
    figure_ids = list(cfg.figure_set.figures)
    logger.info("Generating %d figures: %s", len(figure_ids), figure_ids)

    figure_records: list[dict] = []

    with use_style(cfg.style):
        for fig_id in figure_ids:
            record = _run_one(
                fig_id, df, cfg,
                figures_dir=figures_dir,
                metadata=metadata,
                highlight_group=highlight_group,
                n_classes=n_classes,
            )
            figure_records.append(record)

    # 4) manifest
    manifest = {
        "project": "paperfig.classification",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data": {
            "predictions": str(pred_path),
            "metadata": str(meta_path) if meta_path else None,
            "rows": int(len(df)),
            "n_classes": int(n_classes),
            "highlight_group": highlight_group,
        },
        "output": {
            "dir": str(out_dir),
            "figures_dir": str(figures_dir),
            "formats": list(cfg.output.formats),
            "dpi": int(cfg.output.dpi),
        },
        "figure_set": {
            "name": cfg.figure_set.get("name", cfg.get("figure_set_name", "")),
            "figures": figure_ids,
        },
        "figures": figure_records,
        "summary": {
            "total": len(figure_records),
            "succeeded": sum(1 for r in figure_records if r["status"] == "ok"),
            "failed": sum(1 for r in figure_records if r["status"] == "failed"),
            "skipped": sum(1 for r in figure_records if r["status"] == "skipped"),
        },
    }
    with manifest_path.open("w", encoding="utf-8") as fh:
        json.dump(_serializable(manifest), fh, indent=2, ensure_ascii=False)

    # 5) report
    render_report(manifest, report_path, cfg=cfg)

    return manifest


def _run_one(
    fig_id: str,
    df: "pd.DataFrame",
    cfg: DictConfig,
    *,
    figures_dir: Path,
    metadata,
    highlight_group: str | None,
    n_classes: int,
) -> dict:
    record: dict[str, Any] = {
        "id": fig_id,
        "type": None,
        "title": None,
        "caption": None,
        "section": None,
        "status": "ok",
        "filter": {},
        "params": {},
        "output_files": {},
        "metrics": {},
        "error": None,
    }
    try:
        figure_cfg = load_figure_config(fig_id)
    except FileNotFoundError as exc:
        record["status"] = "failed"
        record["error"] = str(exc)
        return record

    record["type"] = str(figure_cfg.get("type"))
    record["title"] = figure_cfg.get("title")
    record["caption"] = figure_cfg.get("caption")
    report_cfg = figure_cfg.get("report")
    report_block = (
        OmegaConf.to_container(report_cfg, resolve=True) if report_cfg is not None else {}
    ) or {}
    record["section"] = report_block.get("section") or "Main Results"

    filter_cfg = figure_cfg.get("filter")
    raw_filter = (
        OmegaConf.to_container(filter_cfg, resolve=True) if filter_cfg is not None else {}
    ) or {}
    raw_filter = _substitute_placeholders(raw_filter, highlight_group)
    if isinstance(raw_filter, dict):
        unresolved = [k for k, v in raw_filter.items() if v is None]
        raw_filter = {k: v for k, v in raw_filter.items() if v is not None}
    else:
        unresolved = []
    record["filter"] = raw_filter

    plot_raw = figure_cfg.get("plot")
    plot_cfg = (
        OmegaConf.to_container(plot_raw, resolve=True) if plot_raw is not None else {}
    ) or {}
    plot_cfg = _substitute_placeholders(plot_cfg, highlight_group)
    plot_cfg.setdefault("highlight_group", highlight_group)
    record["params"] = plot_cfg

    requires_cfg = figure_cfg.get("requires")
    if requires_cfg is None:
        requires = {}
    else:
        requires = OmegaConf.to_container(requires_cfg, resolve=True) or {}
    record["requires"] = requires

    if not bool(figure_cfg.get("enabled", True)):
        record["status"] = "skipped"
        record["error"] = "disabled in config (enabled: false)"
        return record

    if unresolved:
        record["status"] = "skipped"
        record["error"] = (
            f"unresolved placeholder(s) in filter: {unresolved} "
            "(highlight_group is null and no auto value available)"
        )
        return record

    skip_reason = _check_requires(requires, df, n_classes=n_classes)
    if skip_reason:
        record["status"] = "skipped"
        record["error"] = f"requirements not met: {skip_reason}"
        return record

    try:
        sub_df = filter_dataframe(df, raw_filter)
        if sub_df.empty:
            record["status"] = "skipped"
            record["error"] = (
                f"filter {raw_filter} matched 0 rows of {len(df)} predictions"
            )
            return record

        plot_fn = get_plot_fn(record["type"])
        result = plot_fn(
            sub_df, plot_cfg,
            style=cfg.style, metadata=metadata, ax=None,
        )

        out_name = str(figure_cfg.output.get("name", fig_id))
        formats = _formats_for(figure_cfg, cfg)
        paths = save_figure(
            result.fig, figures_dir, out_name,
            formats=formats, dpi=int(cfg.output.dpi),
        )
        plt.close(result.fig)

        out_root = Path(cfg.output.dir).resolve()
        record["output_files"] = {
            fmt: str(Path(p).resolve().relative_to(out_root)) for fmt, p in paths.items()
        }
        record["metrics"] = result.metrics
    except Exception as exc:  # noqa: BLE001
        plt.close("all")
        record["status"] = "failed"
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["traceback"] = traceback.format_exc(limit=4)
        logger.exception("figure %s failed", fig_id)

    return record


__all__ = ["run"]
