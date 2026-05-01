"""Hydra config composition helpers for the classification task.

Typer drives the user-facing CLI; Hydra is used in *compose* mode so that we
keep a single declarative config tree on disk while exposing imperative
``paperfig classification ...`` commands.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf


def _configs_root() -> Path:
    """Resolve the classification ``conf/`` directory.

    Configs are owned by the classification task module and live next to
    the package source at ``src/paperfig/classification/conf``.
    """
    here = Path(__file__).resolve()
    candidate = here.parent / "conf"
    if candidate.is_dir():
        return candidate
    raise FileNotFoundError(
        f"Could not locate classification conf directory at {candidate}."
    )


def load_config(
    overrides: Iterable[str] | None = None,
    *,
    config_name: str = "config",
    config_dir: str | Path | None = None,
) -> DictConfig:
    """Compose the classification Hydra config.

    Parameters
    ----------
    overrides:
        Hydra-style overrides, e.g. ``["input.predictions=foo.csv"]``.
    config_name:
        Top-level config file name without extension.
    config_dir:
        Optional override for the config directory. Defaults to the
        project ``configs/classification`` directory.
    """
    cfg_dir = Path(config_dir) if config_dir is not None else _configs_root()
    overrides = list(overrides or [])
    with initialize_config_dir(config_dir=str(cfg_dir), version_base=None):
        cfg = compose(config_name=config_name, overrides=overrides)
    return cfg


def to_yaml(cfg: DictConfig) -> str:
    return OmegaConf.to_yaml(cfg, resolve=True)


def load_figure_config(figure_id: str, *, conf_root: Path | None = None) -> DictConfig:
    """Load a single figure config and merge with its template (if any).

    Resolution order (later wins):
        1. ``conf/figure_templates/<figure.template>.yaml`` (if ``template`` key present)
        2. ``conf/figures/<figure_id>.yaml``
    """
    root = Path(conf_root) if conf_root is not None else _configs_root()
    figure_path = root / "figures" / f"{figure_id}.yaml"
    if not figure_path.exists():
        raise FileNotFoundError(f"Figure config not found: {figure_path}")
    fig_cfg = OmegaConf.load(figure_path)

    template = fig_cfg.get("template")
    if template:
        tmpl_path = root / "figure_templates" / f"{template}.yaml"
        if not tmpl_path.exists():
            raise FileNotFoundError(
                f"Figure template not found: {tmpl_path} (referenced by {figure_id})"
            )
        tmpl_cfg = OmegaConf.load(tmpl_path)
        fig_cfg = OmegaConf.merge(tmpl_cfg, fig_cfg)
    return fig_cfg  # type: ignore[return-value]


__all__ = ["load_config", "load_figure_config", "to_yaml"]
