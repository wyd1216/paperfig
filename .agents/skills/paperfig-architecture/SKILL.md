---
name: paperfig-architecture
description: Project-specific architecture conventions for paperfig. Use when changing paperfig repository structure, task module boundaries, task CLI wiring, visualization pipelines, input schemas, or task-specific design rules for classification, segmentation, reconstruction, or future research visualization tasks.
---

# Paperfig Architecture

Use this skill to preserve project architecture decisions for `paperfig`.

## Project-Wide Rules

- **Publication-quality output**: every figure produced by `paperfig` must meet the
  standards of peer-reviewed scientific publications. This is a hard project
  constraint, not an optional polish step.
  - Use vector formats (`.pdf`, `.svg`) as the primary output; `.png` only as a
    preview, rendered at >= 300 DPI (>= 600 DPI for line art).
  - Embed all fonts. Prefer a small, consistent typeface set (e.g. Arial /
    Helvetica / Liberation Sans for sans-serif; Times New Roman / Liberation
    Serif for serif; a CJK font such as Noto Sans CJK SC / Source Han Sans for
    Chinese).
  - Respect common journal column widths: single column ~ 85 mm,
    1.5 column ~ 115 mm, double column ~ 174 mm. Figure size must be set in
    physical units, not pixels.
  - Use colorblind-safe, perceptually uniform palettes (e.g. Okabe–Ito,
    `viridis`, `cividis`). Never rely on color alone to encode categories;
    combine with markers, line styles, or hatching.
  - Keep typography consistent: tick labels 7–8 pt, axis labels 8–9 pt, panel
    titles 9–10 pt. No bold-italic mixing unless required by a journal.
  - Remove chart junk: no 3D effects, no gradient fills, no drop shadows, no
    default Matplotlib top/right spines unless meaningful.
  - Number significant digits and units must be explicit; align decimals in
    tables; show uncertainty (CI / SD / IQR) wherever a point estimate is
    reported.
  - Each figure must be reproducible from a config file plus the standardized
    input DataFrame; no hand-edited PDFs.

## References

Load only the reference needed for the current change:

- `references/task-module-independence.md`: task module boundary and no-shared-layer rules.
- `references/classification-input.md`: classification standard input contract.
