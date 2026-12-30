"""Python shim re-exporting pure-Rust ``contour`` kernels from ``_plot_rs``."""

from __future__ import annotations

from .._plot_rs.contour import (
    blur_shadow_rgba,
    build_arrow_segments,
    build_swept_arrow_segments,
)

__all__ = [
    "blur_shadow_rgba",
    "build_arrow_segments",
    "build_swept_arrow_segments",
]
