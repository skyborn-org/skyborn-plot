"""Shared axes and CRS-like detection helpers for Skyborn plots."""

from __future__ import annotations

from typing import Any


def _is_cartopy_crs_like(transform: Any) -> bool:
    """Return whether *transform* looks like a Cartopy CRS object."""
    return transform is not None and hasattr(transform, "_as_mpl_transform")


def _looks_like_axes(value: Any) -> bool:
    """Return whether *value* looks like a Matplotlib axes object."""
    return (
        hasattr(value, "transData")
        and hasattr(value, "transAxes")
        and (hasattr(value, "add_collection") or hasattr(value, "add_artist"))
    )


def _resolve_axes_and_args(
    args: tuple[Any, ...],
    ax: Any,
    *,
    name: str,
    min_rest: int,
    max_rest: int,
) -> tuple[Any, tuple[Any, ...]]:
    """Extract optional leading *ax* from *args* or fall back to ``plt.gca()``."""
    axes = ax
    rest = args
    if args and _looks_like_axes(args[0]):
        if axes is not None:
            raise TypeError(f"{name}() received axes both positionally and via ax=")
        axes = args[0]
        rest = args[1:]
    if len(rest) < min_rest or len(rest) > max_rest:
        raise TypeError(
            f"{name}() expects {min_rest}..={max_rest} positional data arguments after optional ax, "
            f"got {len(rest)}"
        )
    if axes is None:
        import matplotlib.pyplot as plt

        axes = plt.gca()
    return axes, rest
