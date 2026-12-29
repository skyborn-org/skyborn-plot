"""Dynamic AxesImage artists and adaptive resolution helpers for projected raster plots."""

from __future__ import annotations

import typing
from typing import Any

import matplotlib.image as mimage
import numpy as np

from .dynamic import _DynamicGeometryOnDraw


from .._shared.style import _is_bool_like


class _DynamicAxesImage(_DynamicGeometryOnDraw, mimage.AxesImage):
    """AxesImage supporting automatic screen-space re-rasterization on draw."""


def _resolve_axes_raster_shape(
    axes: Any,
    *,
    resolution: int | tuple[int, int] | None = None,
    oversample: float = 1.0,
    min_dim: int = 64,
    max_dim: int = 4096,
) -> tuple[int, int]:
    """Return target `(width, height)` pixel dimensions for screen-space rasterization."""
    if _is_bool_like(oversample):
        raise ValueError("oversample must be a positive finite number, not bool")
    oversample_val = float(oversample)
    if not np.isfinite(oversample_val) or oversample_val <= 0.0:
        raise ValueError("oversample must be a positive finite number")

    if resolution is not None:
        if _is_bool_like(resolution):
            raise ValueError("resolution must be an int or (width, height) tuple, not bool")
        if isinstance(resolution, (int, np.integer)):
            dim = int(resolution)
            if dim < 1 or dim > max_dim * 4:
                raise ValueError(f"resolution must be in [1, {max_dim * 4}], got {dim}")
            return dim, dim
        if isinstance(resolution, (tuple, list, np.ndarray)):
            seq = list(typing.cast(Any, resolution))
            if len(seq) != 2 or any(_is_bool_like(v) for v in seq):
                raise ValueError("resolution must be an int or (width, height) tuple")
            w, h = int(seq[0]), int(seq[1])
            if w < 1 or h < 1:
                raise ValueError("resolution dimensions must be >= 1")
            return w, h
        raise ValueError("resolution must be an int or (width, height) tuple")

    bbox = axes.bbox
    width = int(round(max(float(bbox.width), 1.0) * oversample_val))
    height = int(round(max(float(bbox.height), 1.0) * oversample_val))
    width = min(max(width, min_dim), max_dim)
    height = min(max(height, min_dim), max_dim)
    return width, height
