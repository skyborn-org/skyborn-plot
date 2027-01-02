"""Type stubs for the Pure-Rust ``skybornplot._plot_rs`` extension module."""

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
        geographic_cos_lat: bool = False,
        polar_lat_limit_deg: float = 89.5,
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
        geographic_cos_lat: bool = False,
        polar_lat_limit_deg: float = 89.5,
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
    @staticmethod
    def blur_shadow_rgba(
        image: ArrayLike,
        sigma_pixels: float,
        color_rgb: tuple[float, float, float] | None = None,
        truncate: float = 4.0,
        cached_digest: int | None = None,
    ) -> tuple[NDArray[np.float32] | None, int, int, int] | None: ...

class nclstream:
    @staticmethod
    def trace_ncl_streamlines(
        u: ArrayLike,
        v: ArrayLike,
        x_coords: ArrayLike,
        y_coords: ArrayLike,
        display_grid: ArrayLike,
        cell_valid: ArrayLike,
        viewport_x0: float,
        viewport_y0: float,
        viewport_x1: float,
        viewport_y1: float,
        step_px: float,
        min_line_spacing_px: float,
        min_distance_px: float = 0.0,
        min_arrow_spacing_px: float = 0.0,
        arrow_length_px: float = 8.0,
        line_start_stride: int = 2,
        arrow_stride: int = 2,
        min_step_factor: float = 2.0,
        length_check_count: int = 35,
        crossover_check_count: int = -99,
        interpolation: str = "bessel",
        map_direction: bool = True,
        geographic_cos_lat: bool = False,
        cyclic_x: bool = False,
        period_x: float = 360.0,
        min_magnitude: float | None = None,
        max_magnitude: float | None = None,
        integration_direction: str = "both",
        start_points: ArrayLike | None = None,
        arrow_half_angle_rad: float = 0.5,
        self_exclusion_boxes: int | None = None,
        self_exclusion_arc_factor: float | None = None,
        polar_lat_limit_deg: float | None = None,
        seed_spacing_factor: float | None = None,
        min_curve_length_factor: float | None = None,
        arrow_cross_sep_factor: float | None = None,
        min_arrow_sep_factor: float | None = None,
        min_duv_cutoff: float | None = None,
        max_steps_per_direction: int | None = None,
        inverse_max_iters: int | None = None,
        boundary_bisect_iters: int | None = None,
        max_step_jump_mult: float | None = None,
        subsample_ratio: float | None = None,
        newton_residual_sq_loose: float | None = None,
        newton_max_cell_step: float | None = None,
        swept_notch_ratio: float | None = None,
    ) -> tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.intp],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.intp],
    ]: ...
    @staticmethod
    def sample_rectilinear_field_array(
        field: ArrayLike,
        x_coords: ArrayLike,
        y_coords: ArrayLike,
        points: ArrayLike,
        cyclic_x: bool = False,
        period_x: float = 360.0,
    ) -> NDArray[np.float64]: ...
    @staticmethod
    def build_streamline_arrow_geometry(
        arrow_disp: ArrayLike,
        head_lengths_px: ArrayLike | float,
        arrowstyle: str = "->",
        arrow_half_angle_rad: float = 0.5,
        swept_notch_ratio: float | None = None,
    ) -> NDArray[np.float64]: ...
    @staticmethod
    def compute_rectilinear_display_cell_valid(
        x_coords: ArrayLike,
        y_coords: ArrayLike,
        display_grid: ArrayLike,
        cyclic_x: bool = False,
        period_x: float = 360.0,
        seam_ratio_limit: float = 12.0,
        seam_viewport_frac: float = 0.15,
    ) -> NDArray[np.bool_]: ...

class raster:
    @staticmethod
    def rasterize_rectilinear(
        lon: ArrayLike,
        lat: ArrayLike,
        values: ArrayLike,
        width: int,
        height: int,
        *,
        extent: ArrayLike | None = None,
        proj_name: str | None = None,
        proj_params: ArrayLike | None = None,
        lon_grid: ArrayLike | None = None,
        lat_grid: ArrayLike | None = None,
        sampling: str = "nearest",
        cyclic_x: bool = True,
        period_x: float | None = None,
        return_cell_ids: bool = False,
        newton_max_iter: int | None = None,
        newton_tol: float | None = None,
        polar_eps: float | None = None,
        uniform_grid_tol: float | None = None,
        parallel_min_pixels: int | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.int64] | None]: ...
    @staticmethod
    def rasterize_reduced_gg(
        values: ArrayLike,
        pl: ArrayLike,
        latitudes: ArrayLike,
        width: int,
        height: int,
        *,
        lon_first_deg: float | None = None,
        lon_span_deg: float | None = None,
        extent: ArrayLike | None = None,
        proj_name: str | None = None,
        proj_params: ArrayLike | None = None,
        lon_grid: ArrayLike | None = None,
        lat_grid: ArrayLike | None = None,
        sampling: str = "nearest",
        return_cell_ids: bool = False,
        newton_max_iter: int | None = None,
        newton_tol: float | None = None,
        polar_eps: float | None = None,
        uniform_grid_tol: float | None = None,
        parallel_min_pixels: int | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.int64] | None]: ...
    @staticmethod
    def rasterize_healpix(
        values: ArrayLike,
        nside: int,
        ordering: str,
        width: int,
        height: int,
        *,
        extent: ArrayLike | None = None,
        proj_name: str | None = None,
        proj_params: ArrayLike | None = None,
        lon_grid: ArrayLike | None = None,
        lat_grid: ArrayLike | None = None,
        return_cell_ids: bool = False,
        newton_max_iter: int | None = None,
        newton_tol: float | None = None,
        polar_eps: float | None = None,
        uniform_grid_tol: float | None = None,
        parallel_min_pixels: int | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.int64] | None]: ...
    @staticmethod
    def build_cell_edge_rgba(
        cell_ids: ArrayLike,
        width: int,
        height: int,
        edge_rgba: tuple[int, int, int, int] = (0, 0, 0, 255),
        parallel_min_pixels: int | None = None,
    ) -> NDArray[np.uint8]: ...
    @staticmethod
    def values_to_rgba(
        values: ArrayLike,
        vmin: float,
        vmax: float,
        lut: ArrayLike,
        alpha: float | None = None,
        parallel_min_pixels: int | None = None,
    ) -> NDArray[np.uint8]: ...
    @staticmethod
    def healpix_ang2pix(
        nside: int,
        lon_deg: ArrayLike,
        lat_deg: ArrayLike,
        ordering: str = "ring",
    ) -> NDArray[np.int64]: ...
    @staticmethod
    def healpix_pix2ang(
        nside: int,
        pix: ArrayLike,
        ordering: str = "ring",
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...

class repel:
    @staticmethod
    def solve_repel_labels(
        anchors: ArrayLike,
        box_sizes: ArrayLike,
        viewport_x0: float,
        viewport_y0: float,
        viewport_x1: float,
        viewport_y1: float,
        obstacles: ArrayLike | None = None,
        obstacle_boxes: ArrayLike | None = None,
        max_iter: int | None = None,
        force_repel: float | None = None,
        force_pull: float | None = None,
        padding_px: float | None = None,
        point_padding_px: float | None = None,
        xlim_pad_px: float | None = None,
        ylim_pad_px: float | None = None,
        leader_min_dist_px: float | None = None,
        leader_inset_px: float | None = None,
        seed: int | None = None,
        init_offset_x_px: float | None = None,
        init_offset_y_px: float | None = None,
        overlap_push_gain: float | None = None,
        overlap_push_bias_px: float | None = None,
        max_step_px: float | None = None,
        spring_decay_frac: float | None = None,
        early_stop_min_iter: int | None = None,
        settle_eps_px: float | None = None,
        broadphase_threshold: int | None = None,
        fallback_rings: int | None = None,
        fallback_angles: int | None = None,
        fallback_min_radius_px: float | None = None,
        fallback_max_radius_px: float | None = None,
        momentum: float | None = None,
        bias_min_frac: float | None = None,
        stall_patience: int | None = None,
        ensure_inside_axes: bool | None = None,
        move_text: str | None = None,
        move_static: str | None = None,
        move_explode: str | None = None,
        move_pull: str | None = None,
    ) -> tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.intp],
        int,
        int,
        int,
    ]: ...

class lic:
    @staticmethod
    def compute_lic_rectilinear(
        x_coords: ArrayLike,
        y_coords: ArrayLike,
        u: ArrayLike,
        v: ArrayLike,
        x_pixel_coords: ArrayLike,
        y_pixel_coords: ArrayLike,
        *,
        scalar: ArrayLike | None = None,
        kernel_length: int | None = None,
        step_px: float | None = None,
        stagnation_eps: float | None = None,
        contrast_low_pct: float | None = None,
        contrast_high_pct: float | None = None,
        blend_mode: str = "luminance",
        blend_strength: float | None = None,
        seed: int | None = None,
        interpolation: str = "bessel",
        cyclic_x: bool = False,
        period_x: float | None = None,
        map_direction: bool = True,
        pole_cos_floor: float | None = None,
        jacobian_det_eps: float | None = None,
        luminance_base_weight: float | None = None,
        luminance_midtone_weight: float | None = None,
        multiply_floor: float | None = None,
        multiply_span: float | None = None,
        newton_max_iter: int | None = None,
        newton_tol: float | None = None,
        polar_eps: float | None = None,
        parallel_min_pixels: int | None = None,
        max_resolution: int | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
    @staticmethod
    def compute_lic_projected(
        lon_coords: ArrayLike,
        lat_coords: ArrayLike,
        u: ArrayLike,
        v: ArrayLike,
        width: int,
        height: int,
        *,
        scalar: ArrayLike | None = None,
        extent: ArrayLike | None = None,
        proj_name: str | None = None,
        proj_params: ArrayLike | None = None,
        lon_grid: ArrayLike | None = None,
        lat_grid: ArrayLike | None = None,
        kernel_length: int | None = None,
        step_px: float | None = None,
        stagnation_eps: float | None = None,
        contrast_low_pct: float | None = None,
        contrast_high_pct: float | None = None,
        blend_mode: str = "luminance",
        blend_strength: float | None = None,
        seed: int | None = None,
        interpolation: str = "bessel",
        cyclic_x: bool = False,
        period_x: float | None = None,
        map_direction: bool = True,
        pole_cos_floor: float | None = None,
        jacobian_det_eps: float | None = None,
        luminance_base_weight: float | None = None,
        luminance_midtone_weight: float | None = None,
        multiply_floor: float | None = None,
        multiply_span: float | None = None,
        newton_max_iter: int | None = None,
        newton_tol: float | None = None,
        polar_eps: float | None = None,
        parallel_min_pixels: int | None = None,
        max_resolution: int | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
    @staticmethod
    def blend_lic_rgba(
        lic: ArrayLike,
        vmin: float,
        vmax: float,
        *,
        scalar: ArrayLike | None = None,
        lut: ArrayLike | None = None,
        alpha: float | None = None,
        contrast_low_pct: float | None = None,
        contrast_high_pct: float | None = None,
        blend_mode: str = "luminance",
        blend_strength: float | None = None,
        luminance_base_weight: float | None = None,
        luminance_midtone_weight: float | None = None,
        multiply_floor: float | None = None,
        multiply_span: float | None = None,
        parallel_min_pixels: int | None = None,
    ) -> NDArray[np.uint8]: ...
