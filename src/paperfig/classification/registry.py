"""Plot function registry.

Each plot module registers itself by calling :func:`register` at import time.
The runner dispatches by ``figure.type`` through this registry.

Contract
--------
Registered functions must have the signature::

    plot(df: pd.DataFrame, plot_cfg: dict, *, style, metadata, ax=None) -> PlotResult

- ``df`` is the standardized predictions DataFrame *after filtering*.
- ``plot_cfg`` is the merged template + figure ``plot:`` block as a plain dict.
- ``style`` is the resolved style ``DictConfig`` (matplotlib rcParams etc.).
- ``metadata`` is the :class:`ClassificationMetadata` from ``metadata.yaml``.
- ``ax`` is optional; when ``None`` the function creates its own figure.
"""

from __future__ import annotations

from typing import Callable, Iterator

from paperfig.classification.utils import PlotResult

PlotFn = Callable[..., PlotResult]

_REGISTRY: dict[str, PlotFn] = {}


def register(plot_type: str) -> Callable[[PlotFn], PlotFn]:
    """Decorator: register *plot_type* → function in the global registry."""

    def _wrap(fn: PlotFn) -> PlotFn:
        if plot_type in _REGISTRY:
            raise ValueError(f"plot_type {plot_type!r} already registered")
        _REGISTRY[plot_type] = fn
        return fn

    return _wrap


def get(plot_type: str) -> PlotFn:
    if plot_type not in _REGISTRY:
        raise KeyError(
            f"Unknown plot_type {plot_type!r}. Registered: {sorted(_REGISTRY)}"
        )
    return _REGISTRY[plot_type]


def items() -> Iterator[tuple[str, PlotFn]]:
    return iter(_REGISTRY.items())


def names() -> list[str]:
    return sorted(_REGISTRY)


__all__ = ["PlotFn", "PlotResult", "get", "items", "names", "register"]
