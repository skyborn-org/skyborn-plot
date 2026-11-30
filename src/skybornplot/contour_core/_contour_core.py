"""Python shim re-exporting pure-Rust ``contour`` kernels from ``_plot_rs``."""

from __future__ import annotations

from .._plot_rs.contour import build_arrow_segments, build_swept_arrow_segments

__all__ = [
    "build_arrow_segments",
    "build_swept_arrow_segments",
]
