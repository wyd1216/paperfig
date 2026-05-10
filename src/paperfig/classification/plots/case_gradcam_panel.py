"""Representative classification case panels with Grad-CAM overlays."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np

from paperfig.classification.registry import register
from paperfig.classification.style import figsize_inches
from paperfig.classification.utils import PlotResult

if TYPE_CHECKING:
    import pandas as pd
    from omegaconf import DictConfig

    from paperfig.classification.metadata import ClassificationMetadata


def _as_list(value) -> list[str]:
    if value is None:
        return []
    return [str(v) for v in value]


def _as_context_columns(value) -> list[dict[str, str]]:
    if value is None:
        return []
    columns: list[dict[str, str]] = []
    for item in value:
        if item is None:
            continue
        if isinstance(item, Mapping) or hasattr(item, "items"):
            normalized = {str(k): str(v) for k, v in item.items() if v is not None}
        else:
            normalized = {"image_col": str(item)}
        if normalized.get("image_col"):
            columns.append(normalized)
    return columns


def _resolve_path(path_value: str, image_root: str | None) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    if image_root:
        return Path(image_root) / path
    return path


def _truth_text(value: object) -> str:
    text = str(value).strip()
    if not text:
        return ""
    return text[:1].upper() + text[1:]


def _status_text(value: object) -> str:
    return "Correct" if int(value) == 1 else "Wrong"


def _status_color(value: object) -> str:
    return "#009E73" if int(value) == 1 else "#D55E00"


@register("case_gradcam_panel")
def plot_case_gradcam_panel(
    df: "pd.DataFrame",
    plot_cfg: dict,
    *,
    style: "DictConfig",
    metadata: "ClassificationMetadata | None" = None,
    ax=None,
) -> PlotResult:
    del metadata, ax

    case_col = str(plot_cfg.get("case_col", "case_key"))
    step_col = str(plot_cfg.get("step_col", "step"))
    image_col = str(plot_cfg.get("image_col", "gradcam_unstable_file_abs"))
    prob_col = str(plot_cfg.get("probability_col", "prob_1"))
    correct_col = str(plot_cfg.get("correct_col", "correct"))
    true_col = str(plot_cfg.get("true_class_col", "true_class_name"))
    case_label_col = str(plot_cfg.get("case_label_col", "case_display_label"))
    case_role_col = str(plot_cfg.get("case_role_col", "case_role"))
    image_root = plot_cfg.get("image_root")
    context_columns = _as_context_columns(plot_cfg.get("context_columns"))

    case_order = _as_list(plot_cfg.get("case_order"))
    if not case_order:
        case_order = list(dict.fromkeys(df[case_col].astype(str)))
    step_order = _as_list(plot_cfg.get("step_order"))
    if not step_order:
        step_order = list(dict.fromkeys(df[step_col].astype(str)))

    step_title_map = {str(k): str(v) for k, v in (plot_cfg.get("step_title_map") or {}).items()}
    context_spine_color = str(plot_cfg.get("context_spine_color", "#8C8C8C"))
    missing_facecolor = str(plot_cfg.get("missing_facecolor", "#F5F5F5"))

    column_specs: list[dict[str, str]] = []
    for context_idx, context_col in enumerate(context_columns):
        column_specs.append(
            {
                "kind": "context",
                "title": context_col.get("title", f"Input {context_idx + 1}"),
                "image_col": context_col["image_col"],
                "step": context_col.get("step", ""),
            }
        )
    for step in step_order:
        column_specs.append(
            {
                "kind": "gradcam",
                "title": step_title_map.get(step, step),
                "step": step,
                "image_col": image_col,
            }
        )

    figure_width = plot_cfg.get("figure_width")
    width, default_height = figsize_inches(style, width=figure_width)
    height = float(plot_cfg.get("figure_height") or max(default_height, len(case_order) * 1.35))
    fig = plt.figure(figsize=(width, height))

    left = float(plot_cfg.get("layout_left", 0.18))
    right = float(plot_cfg.get("layout_right", 0.99))
    top = float(plot_cfg.get("layout_top", 0.94))
    bottom = float(plot_cfg.get("layout_bottom", 0.035))
    wspace = float(plot_cfg.get("wspace", 0.04))
    hspace = float(plot_cfg.get("hspace", 0.16))

    grid = fig.add_gridspec(
        len(case_order),
        len(column_specs),
        left=left,
        right=right,
        top=top,
        bottom=bottom,
        wspace=wspace,
        hspace=hspace,
    )

    header_fontsize = float(plot_cfg.get("header_fontsize", 7.0))
    row_label_fontsize = float(plot_cfg.get("row_label_fontsize", 6.2))
    cell_fontsize = float(plot_cfg.get("cell_fontsize", 5.6))
    annotation_alpha = float(plot_cfg.get("annotation_alpha", 0.82))
    spine_linewidth = float(plot_cfg.get("spine_linewidth", 1.0))

    axes = []
    missing: list[dict[str, str]] = []
    rendered_cases: list[dict[str, object]] = []

    for row_idx, case_key in enumerate(case_order):
        row_axes = []
        case_rows = df[df[case_col].astype(str) == case_key]
        if case_rows.empty:
            continue
        first = case_rows.iloc[0]
        label = str(first.get(case_label_col, f"Case {row_idx + 1}"))
        role = str(first.get(case_role_col, ""))
        truth = _truth_text(first.get(true_col, ""))

        for col_idx, column_spec in enumerate(column_specs):
            ax_i = fig.add_subplot(grid[row_idx, col_idx])
            row_axes.append(ax_i)
            step = column_spec.get("step", "")
            if step:
                sub = case_rows[case_rows[step_col].astype(str) == step]
            else:
                sub = case_rows
            if sub.empty:
                ax_i.set_facecolor(missing_facecolor)
                ax_i.text(0.5, 0.5, "Missing", ha="center", va="center", fontsize=cell_fontsize)
                missing.append({"case": case_key, "step": step, "column": column_spec.get("title", "")})
            else:
                rec = sub.iloc[0]
                image_path = _resolve_path(str(rec[column_spec["image_col"]]), image_root)
                if image_path.exists():
                    img = mpimg.imread(image_path)
                    if img.dtype.kind in {"u", "i"}:
                        img = img.astype(np.float32) / np.iinfo(img.dtype).max
                    if img.ndim == 2:
                        ax_i.imshow(img, cmap="gray", vmin=0.0, vmax=1.0)
                    else:
                        ax_i.imshow(img)
                else:
                    ax_i.set_facecolor(missing_facecolor)
                    ax_i.text(
                        0.5,
                        0.5,
                        "Missing image",
                        ha="center",
                        va="center",
                        fontsize=cell_fontsize,
                    )
                    missing.append(
                        {
                            "case": case_key,
                            "step": step,
                            "column": column_spec.get("title", ""),
                            "path": str(image_path),
                        }
                    )

                if column_spec["kind"] == "gradcam":
                    prob = float(rec[prob_col])
                    correct = int(rec[correct_col])
                    text = f"pU={prob:.2f}\n{_status_text(correct)}"
                    ax_i.text(
                        0.035,
                        0.035,
                        text,
                        transform=ax_i.transAxes,
                        ha="left",
                        va="bottom",
                        fontsize=cell_fontsize,
                        color="black",
                        bbox={
                            "boxstyle": "round,pad=0.18",
                            "facecolor": "white",
                            "edgecolor": "none",
                            "alpha": annotation_alpha,
                        },
                    )
                    spine_color = _status_color(correct)
                else:
                    spine_color = context_spine_color

                for spine in ax_i.spines.values():
                    spine.set_visible(True)
                    spine.set_linewidth(spine_linewidth)
                    spine.set_edgecolor(spine_color)

            ax_i.set_xticks([])
            ax_i.set_yticks([])
            ax_i.set_aspect("equal", adjustable="box")
            if row_idx == 0:
                ax_i.set_title(
                    column_spec.get("title", ""),
                    fontsize=header_fontsize,
                    pad=2.0,
                )
        axes.append(row_axes)
        rendered_cases.append(
            {
                "case": case_key,
                "label": label,
                "role": role,
                "true_class": truth.lower(),
            }
        )

    for row_idx, row_axes in enumerate(axes):
        if not row_axes:
            continue
        bbox = row_axes[0].get_position()
        case_info = rendered_cases[row_idx]
        role = str(case_info["role"])
        truth = _truth_text(case_info["true_class"])
        label_lines = [str(case_info["label"])]
        if role:
            label_lines.append(role)
        if truth:
            label_lines.append(f"True {truth.lower()}")
        fig.text(
            float(plot_cfg.get("row_label_x", 0.02)),
            (bbox.y0 + bbox.y1) / 2.0,
            "\n".join(label_lines),
            ha="left",
            va="center",
            fontsize=row_label_fontsize,
            color="black",
            linespacing=1.2,
        )

    metrics = {
        "n_cases": len(rendered_cases),
        "n_steps": len(step_order),
        "n_context_columns": len(context_columns),
        "image_col": image_col,
        "target": str(plot_cfg.get("target", "unstable")),
        "cases": rendered_cases,
        "missing": missing,
    }
    return PlotResult(fig=fig, ax=axes[0][0] if axes and axes[0] else fig.add_subplot(), metrics=metrics)
