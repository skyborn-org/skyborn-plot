"""Compiled Rust helpers for Skyborn NCL-like curly-vector tracing.

Author: Qianye Su <suqianye2000@gmail.com>
Copyright (c) 2025-2026 Qianye Su
Created: 2026-03-01 14:58:56
"""

from ._ncl_curly_core import (
    build_filled_arrow_polygons,
    build_open_arrow_segments,
    compute_display_cell_valid,
    filter_non_overlapping_curves,
    generate_cell_candidates,
    generate_pattern_candidates,
    sample_display_grid,
    sample_grid_field,
    sample_grid_field_array,
    thin_display_candidates,
    thin_display_candidates_ordered,
    thin_mapped_candidates,
    trace_ncl_direction,
    trace_ncl_glyphs_batch,
    validate_display_curve,
)

__all__ = [
    "build_filled_arrow_polygons",
    "build_open_arrow_segments",
    "compute_display_cell_valid",
    "filter_non_overlapping_curves",
    "generate_cell_candidates",
    "generate_pattern_candidates",
    "sample_display_grid",
    "sample_grid_field",
    "sample_grid_field_array",
    "thin_display_candidates",
    "thin_display_candidates_ordered",
    "thin_mapped_candidates",
    "trace_ncl_direction",
    "trace_ncl_glyphs_batch",
    "validate_display_curve",
]
