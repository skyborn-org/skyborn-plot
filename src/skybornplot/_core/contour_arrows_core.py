"""Python shim re-exporting pure-Rust ``contour_arrows`` kernels from ``_plot_rs``."""

from __future__ import annotations

from .._plot_rs.contour_arrows import (
    local_straightness_score,
    local_tangent_at_distance,
    point_at_distance,
    select_arrow_end_distances,
)

__all__ = [
    "local_straightness_score",
    "local_tangent_at_distance",
    "point_at_distance",
    "select_arrow_end_distances",
]
