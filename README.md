# paperfig

`paperfig` is a research visualization project skeleton for producing publication-quality figures.

The repository is organized as one project with independent task modules. Each task can later own its own `config`, `io`, `plots`, `metrics`, `export`, `pipeline`, and `cli` code without introducing a premature shared layer.

## Structure

```text
paperfig/
├── pyproject.toml
├── README.md
├── configs/
└── src/
    └── paperfig/
        ├── cli.py
        ├── classification/
        ├── segmentation/
        └── reconstruction/
```

## Development

This project uses `uv` for Python environment and dependency management.

```bash
uv sync
uv run paperfig --help
```

The top-level CLI only mounts task module entry points. Task-specific behavior is intentionally not implemented yet.

## Agent Skills

The project skill at `.agents/skills/python-project-setup` is a symlink to the shared skill source:

```text
../../../../ai-agent-workspace/ai-skills/skills/python-project-setup
```
