# paperfig

`paperfig` is a research visualization project skeleton for producing publication-quality figures.

The repository is organized as one project with independent task modules. Each task can later own its own `config`, `io`, `plots`, `metrics`, `export`, `pipeline`, and `cli` code without introducing a premature shared layer.

## Structure

```text
paperfig/
├── pyproject.toml
├── README.md
├── docs/                      # Quarto book (zh-first, HTML/PDF)
├── examples/
│   └── classification/        # standard-schema sample data
└── src/
    └── paperfig/
        ├── cli.py
        ├── classification/    # io / schema / metadata / config / plots / runner / cli
        │   ├── conf/          # task-owned Hydra config tree
        │   ├── plots/         # plot fns registered by `type`
        │   └── templates/     # Jinja2 report template
        ├── segmentation/
        └── reconstruction/
```

Each task owns its own Hydra `conf/` tree under `src/paperfig/<task>/conf/`. There is no top-level `configs/` directory.

## Development

This project uses `uv` for Python environment and dependency management.

```bash
uv sync
uv run paperfig --help
uv run paperfig classification --help
```

Render the Quarto documentation:

```bash
cd docs && quarto render --to html      # output: docs/_book/index.html
cd docs && quarto render --to pdf       # requires a TeX installation
```

## Classification quick start

End-to-end: load standard-schema predictions + metadata, render an opinionated set of publication figures, write `manifest.json`, a sectioned `report.md`, and a compact client-facing `report.pdf`.

```bash
# 1. validate the data file against the standard schema
uv run paperfig classification validate -p examples/classification/predictions.parquet

# 2. inspect what plot types and figure ids are wired up
uv run paperfig classification list-plots
uv run paperfig classification list-figures

# 3. render all figures of the default figure set (writes outputs/classification/)
uv run paperfig classification generate

# 4. show the resolved Hydra config (after defaults + overrides)
uv run paperfig classification show-config
```

### Specifying a custom prediction file

The most common workflow is "point the tool at one prediction file and one metadata file, get every default figure plus `manifest.json` and `report.md`":

```bash
uv run paperfig classification generate \
    input.predictions=path/to/predictions.parquet \
    input.metadata=path/to/metadata.yaml \
    output.dir=outputs/my_run
```

Any field in `src/paperfig/classification/conf/config.yaml` can be overridden the same way (Hydra dotted overrides):

| Override | Meaning |
| --- | --- |
| `input.predictions=...` | Path to the predictions parquet/csv (standard schema). |
| `input.metadata=...` | Path to the metadata YAML/JSON (or `null` to skip). |
| `output.dir=...` | Output root (figures + manifest + report go here). |
| `output.formats=[png,pdf]` | Override the per-figure format list. SVG is supported only when explicitly requested. |
| `output.dpi=200` | Raster DPI for `.png` (vector formats unaffected). |
| `figure_set@figure_set=default` | Switch to a different figure set under `conf/figure_sets/`. |
| `highlight_group=ensemble` | Pick the primary model. `null` = first sorted `model_name`. |
| `style=paper` | Switch the matplotlib style block under `conf/style/`. |

### Outputs

```
outputs/classification/
├── figures/
│   ├── main_roc_models_test.{png,pdf}
│   ├── main_pr_models_test.{png,pdf}
│   ├── ...
├── manifest.json     # machine-readable record of every figure + its metrics
├── report.md         # human-readable Markdown report grouped by section
└── report.pdf        # compact client-facing PDF report
```

For a richer schema demo that includes optional imaging fields, multiple models,
datasets, splits, and folds, use:

```bash
uv run paperfig classification generate \
  input.predictions=examples/classification/predictions_rich.csv \
  input.metadata=examples/classification/metadata_rich.yaml \
  output.dir=outputs/classification_rich
```

### The default figure set

`figure_set=default` is opinionated and follows the rule "one comparison axis per figure". It produces the following sections in `report.md`:

- **Main Test Performance** — model comparison on the test split (ROC, PR, headline metrics, confusion matrix of the highlight model).
- **Calibration and Clinical Utility** — calibration curves and decision curves across models.
- **Threshold Analysis** — score distribution and threshold–performance curve for the highlight model.
- **Generalization Analysis** — highlight model on each `dataset_name`. *Auto-skipped when only one dataset is present.*
- **Multiclass / Per-class Analysis** — one-vs-rest ROC/PR/heatmap. *Auto-skipped when `n_classes < 3`.*
- **Cross-validation Diagnostics** — fold-wise summary. *Auto-skipped when only one fold is present.*
- **Split-wise Diagnostics for Highlight Model** — train/val/test diagnostic curves for the highlight model. Diagnostic only — never used as final performance evidence.

Conditional skipping is declared per-figure via a `requires:` block (columns / `min_unique` / `min_classes`); the runner records each skip with a reason in `manifest.json`.

### Highlight group

`highlight_group` is the primary model on which "single-model" figures (confusion matrix, threshold curve, score distribution, generalization, splitwise) are computed.

- Set `highlight_group=<model_name>` on the command line to pin it explicitly.
- Leave it `null` (the default) and the runner picks the first sorted unique value of `model_name`.
- Inside per-figure YAMLs the literal placeholder `__HIGHLIGHT_GROUP__` is substituted with the resolved value, e.g. `filter: { model_name: __HIGHLIGHT_GROUP__ }`.

### Defining a custom figure set

Drop a YAML under `src/paperfig/classification/conf/figure_sets/`:

```yaml
# conf/figure_sets/my_set.yaml
name: my_set
figures:
  - main_roc_models_test
  - my_custom_figure   # must exist under conf/figures/
```

Then run:

```bash
uv run paperfig classification generate figure_sets@figure_set=my_set
```

## Agent Skills

The project skill at `.agents/skills/python-project-setup` is a symlink to the shared skill source:

```text
../../../../ai-agent-workspace/ai-skills/skills/python-project-setup
```
