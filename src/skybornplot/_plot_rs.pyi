"""Type stubs for the Pure-Rust ``skybornplot._plot_rs`` extension module."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

__version__: str

class nclcurly:
    @staticmethod
    def trace_ncl_direction(
        u: ArrayLike,
        v: ArrayLike,
        display_grid: ArrayLike,
        cell_valid: ArrayLike,
        x_origin: float,
        y_origin: float,
        dx: float,
        dy: float,
        start_x: float,
        start_y: float,
        max_length_px: float,
        direction_sign: float,
        step_px: float,
        speed_scale: float,
        viewport_x0: float,
        viewport_y0: float,
        viewport_x1: float,
        viewport_y1: float,
        max_steps: int = 512,
        return_display: bool | None = None,
        cyclic_x: bool = False,
        min_speed_ratio: float = 0.25,
    ) -> NDArray[np.float64] | tuple[NDArray[np.float64], NDArray[np.float64]] | None: ...

    @staticmethod
    def sample_grid_field(
        field: ArrayLike,
        x_origin: float,
        y_origin: float,
        dx: float,
        dy: float,
        x: float,
        y: float,
        cyclic_x: bool = False,
    ) -> float | None: ...

    @staticmethod
    def sample_grid_field_array(
        field: ArrayLike,
        x_origin: float,
        y_origin: float,
        dx: float,
        dy: float,
        points: ArrayLike,
        cyclic_x: bool = False,
    ) -> NDArray[np.float64]: ...

    @staticmethod
    def compute_display_cell_valid(
        display_grid: ArrayLike,
        cyclic_x: bool = False,
    ) -> NDArray[np.bool_]: ...

    @staticmethod
    def sample_display_grid(
        display_grid: ArrayLike,
        cell_valid: ArrayLike,
        x_origin: float,
        y_origin: float,
        dx: float,
        dy: float,
        points: ArrayLike,
        include_jacobian: bool | None = None,
        cyclic_x: bool = False,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64] | None, NDArray[np.bool_]]: ...

    @staticmethod
    def thin_mapped_candidates(
        mapped_points: ArrayLike,
        spacing_frac: float,
    ) -> NDArray[np.intp]: ...

    @staticmethod
    def thin_display_candidates(
        display_points: ArrayLike,
        viewport_x0: float,
        viewport_y0: float,
        viewport_width: float,
        viewport_height: float,
        spacing_frac: float,
        isotropic: bool = True,
    ) -> NDArray[np.intp]: ...

    @staticmethod
    def thin_display_candidates_ordered(
        display_points: ArrayLike,
        viewport_x0: float,
        viewport_y0: float,
        viewport_width: float,
        viewport_height: float,
        spacing_frac: float,
        method: str = "greedy",
        priority: ArrayLike | None = None,
        seed: int | None = None,
        isotropic: bool = True,
        hexbin_cleanup_frac: float = 0.5,
    ) -> NDArray[np.intp]: ...

    @staticmethod
    def filter_non_overlapping_curves(
        display_points: ArrayLike,
        curve_offsets: ArrayLike,
        viewport_x0: float,
        viewport_y0: float,
        viewport_width: float,
        viewport_height: float,
        min_clearance_frac: float,
    ) -> NDArray[np.intp]: ...

    @staticmethod
    def generate_cell_candidates(
        corners: ArrayLike,
        mapped_corners: ArrayLike,
        source_points: ArrayLike,
        spacing_frac: float,
    ) -> tuple[NDArray[np.float64], NDArray[np.intp]]: ...

    @staticmethod
    def generate_pattern_candidates(
        corners: ArrayLike,
        display_corners: ArrayLike,
        viewport_x0: float,
        viewport_y0: float,
        viewport_width: float,
        viewport_height: float,
        spacing_frac: float,
        pattern: str = "hex",
        angle: float | None = None,
        seed: int | None = None,
        poisson_attempts: int | None = None,
        max_candidates: int | None = None,
        seam_viewport_frac: float | None = None,
        seam_diag_ratio: float | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.intp]]: ...

    @staticmethod
    def validate_display_curve(
        display_curve: ArrayLike,
        viewport_width: float = 0.0,
        viewport_height: float = 0.0,
        max_step_turn: float = 36.0,
        max_total_turn: float = 95.0,
        max_inflection_total_turn: float = 45.0,
        max_inflection_minor_turn: float = 10.0,
        max_tortuosity: float = 1.18,
    ) -> bool: ...

    @staticmethod
    def build_open_arrow_segments(
        display_points: ArrayLike,
        curve_offsets: ArrayLike,
        head_lengths_px: ArrayLike,
        head_widths_px: ArrayLike,
    ) -> tuple[NDArray[np.float64], NDArray[np.intp]]: ...

    @staticmethod
    def build_filled_arrow_polygons(
        display_points: ArrayLike,
        curve_offsets: ArrayLike,
        head_lengths_px: ArrayLike,
        head_widths_px: ArrayLike,
    ) -> tuple[NDArray[np.float64], NDArray[np.intp]]: ...

    @staticmethod
    def trace_ncl_glyphs_batch(
        u: ArrayLike,
        v: ArrayLike,
        display_grid: ArrayLike,
        cell_valid: ArrayLike,
        x_origin: float,
        y_origin: float,
        dx: float,
        dy: float,
        centers: ArrayLike,
        target_lengths_px: ArrayLike,
        anchor: str,
        step_px: float,
        speed_scale: float,
        viewport_x0: float,
        viewport_y0: float,
        viewport_x1: float,
        viewport_y1: float,
        cyclic_x: bool = False,
        min_speed_ratio: float = 0.25,
        max_step_turn: float = 36.0,
        max_total_turn: float = 95.0,
        max_inflection_total_turn: float = 45.0,
        max_inflection_minor_turn: float = 10.0,
        max_tortuosity: float = 1.18,
    ) -> tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.intp],
        NDArray[np.intp],
        int,
    ]: ...

class contour_arrows:
    @staticmethod
    def point_at_distance(
        vertices: NDArray[np.float64],
        distance: float,
    ) -> NDArray[np.float64] | None: ...

    @staticmethod
    def local_tangent_at_distance(
        vertices: NDArray[np.float64],
        distance: float,
        total_length: float,
        probe: float,
    ) -> NDArray[np.float64] | None: ...

    @staticmethod
    def local_straightness_score(
        vertices: NDArray[np.float64],
        distance: float,
        arrow_length: float,
    ) -> float: ...

    @staticmethod
    def select_arrow_end_distances(
        vertices: NDArray[np.float64],
        total_length: float,
        arrow_count: int,
        arrow_length: float,
        min_spacing_override: float | None = None,
    ) -> NDArray[np.float64]: ...

    @staticmethod
    def build_filled_arrow_triangles(
        vertices: ArrayLike,
        total_length: float,
        arrow_count: int,
        arrow_length: float,
        arrow_size: float,
        min_spacing_override: float | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...

    @staticmethod
    def build_line_arrow_segments(
        vertices: ArrayLike,
        total_length: float,
        arrow_count: int,
        arrow_length: float,
        arrow_size: float,
        min_spacing_override: float | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...

    @staticmethod
    def stitch_display_contour_subpaths(
        vertices: ArrayLike,
        poly_offsets: ArrayLike,
        segment_ids: ArrayLike,
        group_ids: ArrayLike,
        raw_closed_flags: ArrayLike,
        orient_modes: ArrayLike,
        tol_px: float = 1e-2,
        min_length_px: float = 0.5,
    ) -> tuple[
        NDArray[np.float64],
        NDArray[np.intp],
        NDArray[np.intp],
        NDArray[np.bool_],
        NDArray[np.bool_],
        NDArray[np.float64],
    ]: ...

    @staticmethod
    def build_contour_arrows_batch(
        vertices: ArrayLike,
        path_offsets: ArrayLike,
        arrow_style: str,
        arrow_count: int,
        arrow_lengths: ArrayLike,
        arrow_size: float,
        arrow_angle: float = 22.5,
        min_spacing_override: float | None = None,
    ) -> tuple[
        NDArray[np.float64],
        NDArray[np.intp],
        NDArray[np.float64],
        NDArray[np.intp],
    ]: ...

    @staticmethod
    def select_contour_label_anchors_batch(
        vertices: ArrayLike,
        path_offsets: ArrayLike,
        arrow_midpoints: ArrayLike,
        midpoint_offsets: ArrayLike,
        closed_flags: ArrayLike,
        n_candidates: int = 200,
    ) -> tuple[NDArray[np.float64], NDArray[np.bool_]]: ...

class contour:
    @staticmethod
    def build_arrow_segments(
        vertices: ArrayLike,
        arrow_count: int,
        arrow_length: float,
        arrow_size: float = 0.45,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...

    @staticmethod
    def build_swept_arrow_segments(
        vertices: ArrayLike,
        total_length: float,
        arrow_count: int,
        arrow_length: float,
        arrow_size: float,
        arrow_angle: float = 22.5,
        min_spacing_override: float | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
