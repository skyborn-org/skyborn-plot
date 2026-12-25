"""Pure vector-engine helpers extracted from ``vector_plot.py``."""

from __future__ import annotations

import warnings
from functools import partial

import matplotlib as mpl
import matplotlib.lines as mlines
import numpy as np

from .._adapters.grid_prepare import (
    _extend_open_cyclic_fields,
    _normalize_density_pair,
    _resolve_cyclic_x_axis,
)
from .._artists import vector_artists as _artist_helpers
from .._shared.coords import _coerce_matching_plot_field, _is_geographic_transform
from . import native as _native_helpers
from .geometry import _display_points_to_data
from .native import (
    _rs_sample_grid_field,
    _rs_sample_grid_field_array,
)
from .thinning import (
    _map_ncl_display_points_to_viewport,
    _resolve_ncl_min_distance_fraction,
)

_OPEN_ARROW_COS_HALF = float(np.cos(0.5))
_OPEN_ARROW_TWO_SIN_HALF = float(2.0 * np.sin(0.5))


def _as_finite_or_nan_float64(values):
    """Return a float64 ndarray with masked and +/-inf entries converted to NaN."""
    if np.ma.isMaskedArray(values):
        arr = np.asarray(np.ma.asarray(values, dtype=float).filled(np.nan), dtype=float)
    else:
        arr = np.asarray(values, dtype=float)
    if np.isinf(arr).any():
        arr = np.where(np.isinf(arr), np.nan, arr)
    return arr


def _validate_positive_finite_optional(value, name, *, allow_zero=False):
    """Validate that an optional numeric control is finite and positive (or >= 0)."""
    if value is None:
        return None
    kind = "non-negative" if allow_zero else "positive"
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(  # noqa: TRY004
            f"{name} must be a finite {kind} number, got {value!r}"
        )
    try:
        numeric = float(value)
    except (TypeError, ValueError) as err:
        raise ValueError(
            f"{name} must be a finite {kind} number, got {value!r}"
        ) from err
    invalid = numeric < 0.0 if allow_zero else numeric <= 0.0
    if not np.isfinite(numeric) or invalid:
        raise ValueError(f"{name} must be a finite {kind} number, got {value!r}")
    return numeric


def _validate_required_positive_finite(value, name, *, allow_zero=False):
    """Validate that a required numeric control is not None, finite, and positive (or >= 0)."""
    kind = "non-negative" if allow_zero else "positive"
    if value is None:
        raise ValueError(f"{name} must be a finite {kind} number, got {value!r}")
    return _validate_positive_finite_optional(value, name, allow_zero=allow_zero)


def _is_matplotlib_polar_axes(axes) -> bool:
    """Return whether *axes* is a Matplotlib PolarAxes (not a Cartopy GeoAxes)."""
    return getattr(axes, "name", None) == "polar" and not hasattr(axes, "projection")


def _unwrap_polar_packed_curves(points: np.ndarray, curve_offsets: np.ndarray) -> np.ndarray:
    """Unwrap theta (column 0) per packed polyline to eliminate 2*pi branch-cut jumps."""
    out = np.array(points, dtype=np.float64, copy=True)
    if out.ndim != 2 or out.shape[0] == 0 or out.shape[1] != 2:
        return out
    offsets = np.asarray(curve_offsets, dtype=np.intp).tolist()
    for idx in range(len(offsets) - 1):
        s0, s1 = offsets[idx], offsets[idx + 1]
        if s1 - s0 >= 2:
            out[s0:s1, 0] = np.unwrap(out[s0:s1, 0])
    return out


def _unwrap_polar_arrow_vertices(verts: np.ndarray, tip_index: int = 0) -> np.ndarray:
    """Align each baked polar arrowhead's theta vertices relative to its tip vertex."""
    arr = np.array(verts, dtype=np.float64, copy=True)
    if arr.ndim != 3 or arr.shape[0] == 0 or arr.shape[2] != 2:
        return arr
    ref = arr[:, tip_index : tip_index + 1, 0]
    arr[:, :, 0] = ref + ((arr[:, :, 0] - ref + np.pi) % (2.0 * np.pi) - np.pi)
    return arr


def _validate_magnitude_bounds(min_magnitude, max_magnitude):
    """Validate optional ``min_magnitude`` and ``max_magnitude`` bounds."""
    min_val = _validate_positive_finite_optional(
        min_magnitude, "min_magnitude", allow_zero=True
    )
    max_val = _validate_positive_finite_optional(max_magnitude, "max_magnitude")
    if min_val is not None and max_val is not None and min_val > max_val:
        raise ValueError(
            f"min_magnitude ({min_val}) must be <= max_magnitude ({max_val})"
        )
    return min_val, max_val


def _validate_non_negative_finite_optional(value, name):
    """Validate that an optional numeric control is finite and non-negative."""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(  # noqa: TRY004
            f"{name} must be a finite non-negative number, got {value!r}"
        )
    try:
        numeric = float(value)
    except (TypeError, ValueError) as err:
        raise ValueError(
            f"{name} must be a finite non-negative number, got {value!r}"
        ) from err
    if not np.isfinite(numeric) or numeric < 0.0:
        raise ValueError(f"{name} must be a finite non-negative number, got {value!r}")
    return numeric


def _resolve_collision_clearance_fraction(
    avoid_overlap,
    min_path_distance,
    density,
    min_distance,
    ncl_preset=None,
):
    """Resolve the normalized viewport clearance for optional path-overlap culling."""
    min_path_distance_value = _validate_non_negative_finite_optional(
        min_path_distance, "min_path_distance"
    )
    if min_path_distance_value is not None:
        return min_path_distance_value if min_path_distance_value > 0.0 else None
    if not bool(avoid_overlap):
        return None
    resolved_spacing_frac = _resolve_ncl_min_distance_fraction(
        density=density,
        min_distance=min_distance,
        ncl_preset=ncl_preset,
    )
    return float(np.clip(0.5 * resolved_spacing_frac, 0.004, 0.05))


def _convert_polar_to_cartesian(u, v):
    """Convert polar ``(speed, angle_deg)`` arrays into Cartesian ``(u, v)``."""
    speed = _as_finite_or_nan_float64(u)
    angle_deg = _as_finite_or_nan_float64(v)
    if speed.shape != angle_deg.shape:
        raise ValueError("'u' and 'v' must have the same shape")
    invalid = ~(np.isfinite(speed) & np.isfinite(angle_deg)) | (speed < 0.0)
    if np.any(invalid):
        speed = np.where(invalid, np.nan, speed)
    rad = np.deg2rad(angle_deg)
    return speed * np.cos(rad), speed * np.sin(rad)


def _resolve_zero_field_label(zero_field_label):
    """Normalize ``zero_field_label`` into display text or ``None``."""
    if zero_field_label is None or zero_field_label is False:
        return None
    if zero_field_label is True:
        return "ZERO FIELD"
    if isinstance(zero_field_label, str):
        return zero_field_label if zero_field_label else None
    raise ValueError(
        f"zero_field_label must be None, bool, or str, got {zero_field_label!r}"
    )


_sync_zero_field_text = _artist_helpers._sync_zero_field_text


def _strip_closed_cyclic_column(x, y, u, v, color=None, linewidth=None):
    """Slice a duplicate periodic seam column (e.g. 0..360) for open-periodic wrapping."""
    x_arr = np.asarray(x)
    if x_arr.ndim == 1:
        x_1d = np.asarray(x_arr, dtype=float)
    elif x_arr.ndim == 2 and x_arr.shape[0] > 0:
        x_1d = np.asarray(x_arr[0, :], dtype=float)
        if not np.allclose(x_1d, np.asarray(x_arr, dtype=float), equal_nan=True):
            return x, y, u, v, color, linewidth, True
    else:
        return x, y, u, v, color, linewidth, True

    nx = x_1d.size
    has_closed_endpoint, _ = _resolve_cyclic_x_axis(x_1d, True)
    if nx < 3 or not has_closed_endpoint:
        return x, y, u, v, color, linewidth, True

    u_arr = _as_finite_or_nan_float64(u)
    v_arr = _as_finite_or_nan_float64(v)
    if (
        u_arr.ndim != 2
        or v_arr.ndim != 2
        or u_arr.shape != v_arr.shape
        or u_arr.shape[1] != nx
    ):
        return x, y, u, v, color, linewidth, True

    seam_matches = np.allclose(
        u_arr[:, 0], u_arr[:, -1], rtol=1e-4, atol=1e-6, equal_nan=True
    ) and np.allclose(
        v_arr[:, 0], v_arr[:, -1], rtol=1e-4, atol=1e-6, equal_nan=True
    )
    if not seam_matches:
        return x, y, u, v, color, linewidth, True

    x_out = x_arr[:-1] if x_arr.ndim == 1 else x_arr[:, :-1]
    y_arr = np.asarray(y)
    y_out = y_arr if y_arr.ndim != 2 else y_arr[:, :-1]
    u_out = u[:, :-1] if isinstance(u, np.ndarray) or np.ma.isMaskedArray(u) else u_arr[:, :-1]
    v_out = v[:, :-1] if isinstance(v, np.ndarray) or np.ma.isMaskedArray(v) else v_arr[:, :-1]

    color_field, _ = _coerce_matching_plot_field(color, u_arr.shape)
    if color_field is not None:
        color = color_field[:, :-1]
    linewidth_field, _ = _coerce_matching_plot_field(linewidth, u_arr.shape)
    if linewidth_field is not None:
        linewidth = linewidth_field[:, :-1]

    return x_out, y_out, u_out, v_out, color, linewidth, True


def _resolve_open_arrow_sizes_vectorized(magnitudes, max_mag, min_edge_px, max_edge_px):
    """Vectorized equivalent of ``_resolve_open_arrow_size(_ncl_arrow_edge_size_px(...))``."""
    mags = np.asarray(magnitudes, dtype=float)
    safe_max_mag = max(float(max_mag), 1e-12)
    vmf = np.clip(mags / safe_max_mag, 0.0, 1.0)
    edge_sizes = np.maximum(
        float(min_edge_px) + (float(max_edge_px) - float(min_edge_px)) * vmf,
        1.0,
    )
    return edge_sizes * _OPEN_ARROW_COS_HALF, edge_sizes * _OPEN_ARROW_TWO_SIN_HALF


def _slice_packed_curves(points, curve_offsets):
    """Slice a packed (P, 2) point buffer into per-curve zero-copy views."""
    offsets_list = np.asarray(curve_offsets, dtype=np.intp).tolist()
    return [
        points[offsets_list[idx] : offsets_list[idx + 1]]
        for idx in range(len(offsets_list) - 1)
    ]


def _repack_selected_packed_arrays(curve_offsets, keep_mask, *point_arrays):
    """Compact packed curve buffers where ``keep_mask`` is True."""
    kept_indices = np.flatnonzero(keep_mask)
    if kept_indices.size == 0:
        empty_arrays = tuple(np.empty((0, 2), dtype=float) for _ in point_arrays)
        return (*empty_arrays, np.zeros(1, dtype=np.intp))
    lengths = np.diff(curve_offsets)[kept_indices]
    new_offsets = np.empty(kept_indices.size + 1, dtype=np.intp)
    new_offsets[0] = 0
    np.cumsum(lengths, out=new_offsets[1:])
    total_pts = int(new_offsets[-1])
    outputs = tuple(np.empty((total_pts, 2), dtype=float) for _ in point_arrays)
    old_offs = curve_offsets.tolist()
    new_offs = new_offsets.tolist()
    for out_idx, src_idx in enumerate(kept_indices.tolist()):
        s0, s1 = old_offs[src_idx], old_offs[src_idx + 1]
        d0, d1 = new_offs[out_idx], new_offs[out_idx + 1]
        for src, dst in zip(point_arrays, outputs):
            dst[d0:d1] = src[s0:s1]
    return (*outputs, new_offsets)


def _repack_selected_packed_curves(points_a, points_b, curve_offsets, keep_mask):
    """Compact packed curve buffers to retain only curves where ``keep_mask`` is True."""
    return _repack_selected_packed_arrays(
        curve_offsets, keep_mask, points_a, points_b
    )


def _bake_packed_display_curves(
    display_points,
    curve_offsets,
    artist_transform,
    artist_inverse_transform,
    display_points_to_data_fn,
):
    """Transform packed display curves into artist data coordinates in one batch."""
    n_curves = len(curve_offsets) - 1
    if n_curves <= 0:
        return (
            np.empty((0, 2), dtype=float),
            np.empty((0, 2), dtype=float),
            np.zeros(1, dtype=np.intp),
            np.empty(0, dtype=bool),
        )

    lengths = np.diff(curve_offsets)
    use_batched_inverse = artist_inverse_transform is not None and (
        display_points_to_data_fn is None
        or display_points_to_data_fn is _display_points_to_data
    )
    if use_batched_inverse:
        try:
            baked_points = np.asarray(
                artist_inverse_transform.transform(display_points), dtype=float
            )
        except Exception:
            baked_points = None

        if baked_points is not None and baked_points.shape == display_points.shape:
            pt_bad = ~(
                np.isfinite(display_points).all(axis=1)
                & np.isfinite(baked_points).all(axis=1)
            )
            if not np.any(pt_bad) and np.all(lengths >= 2):
                return (
                    baked_points,
                    display_points,
                    curve_offsets,
                    np.ones(n_curves, dtype=bool),
                )
            bad_prefix = np.empty(len(pt_bad) + 1, dtype=np.intp)
            bad_prefix[0] = 0
            np.cumsum(pt_bad, out=bad_prefix[1:])
            keep = (lengths >= 2) & (
                (bad_prefix[curve_offsets[1:]] - bad_prefix[curve_offsets[:-1]]) == 0
            )
            out_baked, out_display, out_offsets = _repack_selected_packed_curves(
                baked_points, display_points, curve_offsets, keep
            )
            return out_baked, out_display, out_offsets, keep

    # Fallback path for custom display_points_to_data_fn or failing batched inverse.
    display_slices = _slice_packed_curves(display_points, curve_offsets)
    kept_baked = []
    kept_display = []
    keep = np.zeros(n_curves, dtype=bool)
    for idx, display_curve in enumerate(display_slices):
        baked_curve = display_points_to_data_fn(
            artist_transform,
            display_curve,
            inverse_transform=artist_inverse_transform,
        )
        if baked_curve is None or len(baked_curve) < 2:
            continue
        keep[idx] = True
        kept_baked.append(np.asarray(baked_curve, dtype=float))
        kept_display.append(display_curve)

    if not kept_baked:
        return (
            np.empty((0, 2), dtype=float),
            np.empty((0, 2), dtype=float),
            np.zeros(1, dtype=np.intp),
            keep,
        )
    out_baked, out_offsets = _artist_helpers._pack_display_curves(kept_baked)
    out_display, _ = _artist_helpers._pack_display_curves(kept_display)
    return out_baked, out_display, out_offsets, keep


_resolve_cmap = _artist_helpers._resolve_cmap
_finite_plot_field_values = _artist_helpers._finite_plot_field_values


def _warn_legacy_streamline_controls(grains, broken_streamlines):
    """Warn when compatibility-only legacy integrator controls are requested."""
    try:
        grains_is_default = np.ndim(grains) == 0 and float(grains) == 15.0
    except (TypeError, ValueError):
        grains_is_default = False

    if grains_is_default and bool(broken_streamlines):
        return

    warnings.warn(
        "'grains' and 'broken_streamlines' are compatibility-only parameters "
        "for the NCL-like curly-vector renderer and do not alter its geometry. "
        "Use 'density', 'min_distance', and 'ref_length' to control glyph "
        "placement and length.",
        FutureWarning,
        stacklevel=3,
    )


def _transform_is_nonlinear(axes, transform):
    """Return whether the axes scales or coordinate transform distort data linearly."""
    for getter_name in ("get_xscale", "get_yscale"):
        getter = getattr(axes, getter_name, None)
        if callable(getter):
            try:
                if getter() != "linear":
                    return True
            except (AttributeError, RuntimeError, TypeError, ValueError):
                pass
    if transform is not None and getattr(transform, "is_affine", True) is False:
        return True
    return False


def _resolve_artist_coordinate_context(axes, transform):
    """Choose the final artist transform for rendered vector/streamline geometry."""
    is_projected_transform = bool(
        hasattr(axes, "projection")
        and transform is not None
        and transform is not axes.transData
    )
    is_nonlinear = _transform_is_nonlinear(axes, transform)
    if not (is_projected_transform or is_nonlinear):
        return transform, None, False

    target_transform = (
        axes.transData if (is_projected_transform or transform is None) else transform
    )
    try:
        artist_inverse_transform = target_transform.inverted()
    except (AttributeError, NotImplementedError, RuntimeError, ValueError):
        return transform, None, False

    return target_transform, artist_inverse_transform, True


def _default_ncl_max_length_px(axes_bbox, grid):
    """Return NCL's default maximum glyph length for the source grid.

    NCL derives the default length from the plotted data-grid dimensions,
    rather than from the streamline start-point density.
    """
    nx = max(float(grid.nx), 1.0)
    ny = max(float(grid.ny), 1.0)
    sx = float(axes_bbox.width) / nx
    sy = float(axes_bbox.height) / ny
    return max(np.sqrt((sx * sx + sy * sy) / 2.0), 1.0)


def _resolve_ncl_reference_length_px(
    min_mag,
    max_mag,
    ref_mag,
    requested_ref_length_px,
    min_frac_length,
    default_max_length_px,
):
    min_mag = float(min_mag)
    max_mag = float(max_mag)
    ref_mag = float(ref_mag)
    requested_ref_length_px = float(requested_ref_length_px)
    min_frac_length = float(np.clip(min_frac_length, 0.0, 1.0))
    default_max_length_px = max(float(default_max_length_px), 1.0)

    if requested_ref_length_px > 0.0:
        return requested_ref_length_px
    if max_mag - min_mag <= 1e-12:
        return default_max_length_px
    if ref_mag > 0.0 and min_frac_length > 0.0:
        ratio = np.clip((ref_mag - min_mag) / max(max_mag - min_mag, 1e-12), 0.0, 1.0)
        denominator = 1.0 - min_frac_length + min_frac_length * ratio
        if denominator > 1e-12:
            return default_max_length_px * ratio / denominator
    if ref_mag > 0.0:
        return default_max_length_px * ref_mag / max(max_mag, 1e-12)
    return default_max_length_px


def _resolve_ncl_length_scale(
    min_mag,
    max_mag,
    ref_mag,
    requested_ref_length_px,
    min_frac_length,
    default_max_length_px,
):
    uvmn = float(min_mag)
    uvmx = max(float(max_mag), 1e-12)
    rvrm = float(ref_mag)
    rvrl = float(requested_ref_length_px)
    vfr = float(np.clip(min_frac_length, 0.0, 1.0))
    rdmx = max(float(default_max_length_px), 1.0)
    rdmn = 0.0
    vrl = rdmx
    vfl = rdmn
    iav = 0

    if uvmx - uvmn <= 1e-12:
        if rvrl > 0.0 and rvrm > 0.0:
            vrl = rvrl
            rdmx = vrl * uvmx / max(rvrm, 1e-12)
        elif rvrm > 0.0:
            vrl = rdmx * rvrm / uvmx
        elif rvrl > 0.0:
            rdmx = rvrl
            vrl = rdmx
        vfl = vrl
        rdmn = vfl
    elif rvrm <= 0.0:
        if rvrl > 0.0:
            rdmx = rvrl
        vrl = rdmx
        if vfr > 0.0:
            iav = 1
            vfl = vfr * rdmx
            rdmn = vfl
        else:
            rdmn = rdmx * (uvmn / uvmx)
            vfl = rdmn
    elif rvrm <= uvmn:
        iav = 1
        if rvrl > 0.0:
            vrl = rvrl
            rdmx = vrl * uvmx / max(rvrm, 1e-12)
        elif vfr > 0.0:
            vrl = rdmx * vfr
        else:
            vrl = rdmx * rvrm / uvmx
        rdmn = vrl * uvmn / max(rvrm, 1e-12)
        vfl = rdmn
    elif vfr > 0.0:
        iav = 1
        if rvrl > 0.0:
            vrl = rvrl
            vfl = vfr * vrl
            rdmn = vfl
            rdmx = rdmn + (vrl - rdmn) * (uvmx - uvmn) / max(rvrm - uvmn, 1e-12)
        else:
            ratio = (rvrm - uvmn) / max(uvmx - uvmn, 1e-12)
            denominator = 1.0 - vfr + vfr * ratio
            if denominator > 1e-12:
                vrl = rdmx * ratio / denominator
            vfl = vfr * vrl
            rdmn = vfl
    else:
        if rvrl > 0.0:
            vrl = rvrl
            rdmx = vrl * uvmx / max(rvrm, 1e-12)
            vfl = vrl * uvmn / max(rvrm, 1e-12)
            rdmn = vfl
        else:
            vrl = rdmx * rvrm / uvmx
            vfl = rdmx * uvmn / uvmx
            rdmn = vfl

    return {
        "min_mag": uvmn,
        "max_mag": uvmx,
        "ref_mag": rvrm,
        "ref_length_px": vrl,
        "min_length_px": rdmn,
        "max_length_px": rdmx,
        "adjust_min": bool(iav),
        "min_frac_length": vfr,
    }


def _curve_length_from_magnitude(magnitude_value, length_scale):
    magnitude_value = float(magnitude_value)
    min_mag = length_scale["min_mag"]
    max_mag = length_scale["max_mag"]
    max_length_px = length_scale["max_length_px"]
    min_length_px = length_scale["min_length_px"]

    if not length_scale["adjust_min"] and max_mag > 1e-12:
        return max(magnitude_value, 0.0) / max_mag * max_length_px

    if max_mag - min_mag <= 1e-12:
        return max(float(max_length_px), 0.0)

    scale = (magnitude_value - min_mag) / max(max_mag - min_mag, 1e-12)
    return max(min_length_px + (max_length_px - min_length_px) * scale, 0.0)


def _curve_lengths_from_magnitudes(magnitude_values, length_scale):
    mags = np.asarray(magnitude_values, dtype=float)
    min_mag = float(length_scale["min_mag"])
    max_mag = float(length_scale["max_mag"])
    max_length_px = float(length_scale["max_length_px"])
    min_length_px = float(length_scale["min_length_px"])

    if not length_scale["adjust_min"] and max_mag > 1e-12:
        return np.maximum(mags, 0.0) * (max_length_px / max_mag)

    if max_mag - min_mag <= 1e-12:
        return np.full(mags.shape, max(max_length_px, 0.0), dtype=float)

    scale = (mags - min_mag) / max(max_mag - min_mag, 1e-12)
    return np.maximum(min_length_px + (max_length_px - min_length_px) * scale, 0.0)


class Grid:
    """Grid of data."""

    def __init__(self, x, y, allow_non_uniform=False, cyclic_x=False):
        x_in = np.asarray(x)
        y_in = np.asarray(y)

        if np.ndim(x_in) == 1:
            x = x_in
        elif np.ndim(x_in) == 2:
            x_row = x_in[0]
            if not np.allclose(x_row, x_in):
                raise ValueError("The rows of 'x' must be equal")
            x = x_row
        else:
            raise ValueError("'x' can have at maximum 2 dimensions")

        if np.ndim(y_in) == 1:
            y = y_in
        elif np.ndim(y_in) == 2:
            yt = np.transpose(y_in)
            y_col = yt[0]
            if not np.allclose(y_col, yt):
                raise ValueError("The columns of 'y' must be equal")
            y = y_col
        else:
            raise ValueError("'y' can have at maximum 2 dimensions")

        x_f64 = np.asarray(x, dtype=float)
        y_f64 = np.asarray(y, dtype=float)

        if not (np.diff(x_f64) > 0).all():
            raise ValueError("'x' must be strictly increasing")
        if not (np.diff(y_f64) > 0).all():
            raise ValueError("'y' must be strictly increasing")

        self.nx = len(x_f64)
        self.ny = len(y_f64)

        if self.nx < 2 or self.ny < 2:
            raise ValueError("'x' and 'y' must each contain at least 2 points")

        self.dx = float(x_f64[1] - x_f64[0])
        self.dy = float(y_f64[1] - y_f64[0])

        self.x_origin = float(x_f64[0])
        self.y_origin = float(y_f64[0])

        self.width = float(x_f64[-1] - x_f64[0])
        self.height = float(y_f64[-1] - y_f64[0])

        if not allow_non_uniform:
            x_atol = (
                max(
                    1e-8,
                    4.0
                    * float(np.finfo(x.dtype).eps)
                    * max(abs(self.x_origin), abs(float(x_f64[-1])), 1.0),
                )
                if np.issubdtype(x.dtype, np.floating)
                else 1e-8
            )
            y_atol = (
                max(
                    1e-8,
                    4.0
                    * float(np.finfo(y.dtype).eps)
                    * max(abs(self.y_origin), abs(float(y_f64[-1])), 1.0),
                )
                if np.issubdtype(y.dtype, np.floating)
                else 1e-8
            )
            if not np.allclose(
                np.diff(x_f64), self.width / (self.nx - 1), rtol=1e-5, atol=x_atol
            ):
                raise ValueError("'x' values must be equally spaced")
            if not np.allclose(
                np.diff(y_f64), self.height / (self.ny - 1), rtol=1e-5, atol=y_atol
            ):
                raise ValueError("'y' values must be equally spaced")
            self.dx = self.width / (self.nx - 1)
            self.dy = self.height / (self.ny - 1)
        else:
            self.dx = self.width / (self.nx - 1)
            self.dy = self.height / (self.ny - 1)

        self.inv_dx = 1.0 / max(float(self.dx), 1e-12)
        self.inv_dy = 1.0 / max(float(self.dy), 1e-12)
        self.cyclic_x = bool(cyclic_x)
        has_closed_endpoint, _ = _resolve_cyclic_x_axis(x_f64, self.cyclic_x)
        self.has_closed_cyclic_endpoint = bool(has_closed_endpoint)
        if self.cyclic_x:
            self.period_x = (
                float(self.width)
                if self.has_closed_cyclic_endpoint
                else float(self.nx) * float(self.dx)
            )
        else:
            self.period_x = None

    @property
    def shape(self):
        return self.ny, self.nx

    def within_grid(self, xi, yi):
        x_ok = True if self.cyclic_x else (0 <= xi <= self.nx - 1)
        return x_ok and 0 <= yi <= self.ny - 1


def _resolve_curly_anchor(anchor, integration_direction):
    valid_directions = ("forward", "backward", "both")
    if integration_direction not in valid_directions:
        raise ValueError(
            f"{integration_direction!r} is not a valid value for "
            f"integration_direction; supported values are "
            f"{', '.join(valid_directions)}"
        )
    if anchor is None:
        anchor = {
            "forward": "tail",
            "backward": "head",
            "both": "center",
        }[integration_direction]
    valid_anchors = ("tail", "center", "head")
    if anchor not in valid_anchors:
        raise ValueError(
            f"{anchor!r} is not a valid value for anchor; "
            f"supported values are {', '.join(valid_anchors)}"
        )
    return anchor


def _corrected_ncl_display_origin(current_display, previous_display):
    if previous_display is None:
        return np.asarray(current_display, dtype=float)
    current_display = np.asarray(current_display, dtype=float)
    previous_display = np.asarray(previous_display, dtype=float)
    return current_display - (current_display - previous_display) / 3.0


def _clip_display_step_to_viewport(start_display, end_display, viewport):
    start_display = np.asarray(start_display, dtype=float)
    end_display = np.asarray(end_display, dtype=float)
    if np.all(np.isfinite(end_display)) and viewport.contains(*end_display):
        return end_display, False

    delta = end_display - start_display
    if not np.all(np.isfinite(delta)):
        return start_display, True

    factors = [1.0]
    if delta[0] < -1e-12:
        factors.append((viewport.x0 - start_display[0]) / delta[0])
    elif delta[0] > 1e-12:
        factors.append((viewport.x1 - start_display[0]) / delta[0])

    if delta[1] < -1e-12:
        factors.append((viewport.y0 - start_display[1]) / delta[1])
    elif delta[1] > 1e-12:
        factors.append((viewport.y1 - start_display[1]) / delta[1])

    factor = float(np.clip(min(factors), 0.0, 1.0))
    return start_display + delta * factor, True


def _sample_local_vector_state(
    grid,
    u,
    v,
    transform,
    point,
    display_sampler=None,
    sample_grid_field_fn=None,
    local_display_jacobian_fn=None,
    *,
    geographic_cos_lat: bool = False,
    polar_lat_limit_deg: float = 89.5,
):
    point = np.asarray(point, dtype=float)
    u_value = sample_grid_field_fn(grid, u, point[0], point[1])
    v_value = sample_grid_field_fn(grid, v, point[0], point[1])
    if u_value is None or v_value is None:
        return None

    dx_vel = float(u_value)
    dy_vel = float(v_value)
    if geographic_cos_lat:
        lat_deg = float(point[1])
        if not np.isfinite(lat_deg) or abs(lat_deg) >= float(polar_lat_limit_deg):
            return None
        cos_lat = float(np.cos(np.deg2rad(lat_deg)))
        if not np.isfinite(cos_lat) or cos_lat <= 1e-12:
            return None
        dx_vel = dx_vel / cos_lat

    if display_sampler is not None:
        sampled_mapping = display_sampler.sample(point)
        if sampled_mapping is None:
            return None
        origin_display, jacobian = sampled_mapping
    else:
        jacobian = local_display_jacobian_fn(transform, point, grid)
        if jacobian is None:
            return None

        origin_display = transform.transform(np.asarray([point]))[0]
        if not np.all(np.isfinite(origin_display)):
            return None

    display_vector = jacobian @ np.array([dx_vel, dy_vel], dtype=float)
    display_norm = np.hypot(*display_vector)
    if not np.isfinite(display_norm) or display_norm <= 1e-12:
        return None

    return (
        origin_display,
        jacobian,
        display_vector / display_norm,
        np.hypot(u_value, v_value),
    )


def _density_xy(density):
    dx, dy = _normalize_density_pair(density)
    return np.maximum(np.array([dx, dy], dtype=float), 0.1)


def _select_ncl_centers(
    grid,
    magnitude,
    transform,
    axes,
    density,
    start_points,
    min_distance,
    display_sampler=None,
    ncl_preset=None,
    sample_grid_field_array=None,
    thin_ncl_mapped_candidates=None,
    thin_ncl_display_candidates=None,
    min_magnitude=None,
    max_magnitude=None,
    *,
    return_arrays: bool = False,
):
    candidates, candidate_magnitudes = _prepare_ncl_center_candidates(
        grid=grid,
        magnitude=magnitude,
        density=density,
        start_points=start_points,
        ncl_preset=ncl_preset,
        sample_grid_field_array=sample_grid_field_array,
    )
    if display_sampler is not None:
        display_points = display_sampler.sample_display_points(candidates)
    else:
        display_points = transform.transform(candidates)
    viewport = getattr(axes, "bbox", None)
    valid = _valid_ncl_center_candidates(
        grid=grid,
        candidates=candidates,
        candidate_magnitudes=candidate_magnitudes,
        display_points=display_points,
        start_points=start_points,
        viewport=viewport,
        min_magnitude=min_magnitude,
        max_magnitude=max_magnitude,
    )

    candidates = candidates[valid]
    display_points = display_points[valid]
    candidate_magnitudes = candidate_magnitudes[valid]
    if candidates.size == 0:
        if return_arrays:
            return np.empty((0, 2), dtype=float), np.empty(0, dtype=float)
        return []

    spacing_frac = _resolve_ncl_min_distance_fraction(
        density=density,
        min_distance=min_distance,
        ncl_preset=ncl_preset,
    )
    selected_indices = None
    if thin_ncl_display_candidates is not None:
        selected_indices = thin_ncl_display_candidates(
            display_points,
            axes.bbox,
            spacing_frac,
        )
    if selected_indices is None:
        mapped_points = _map_ncl_display_points_to_viewport(display_points, axes.bbox)
        selected_indices = thin_ncl_mapped_candidates(mapped_points, spacing_frac)

    selected_idx_arr = np.asarray(selected_indices, dtype=np.intp)
    selected_candidates = candidates[selected_idx_arr]
    selected_magnitudes = candidate_magnitudes[selected_idx_arr]
    if return_arrays:
        return selected_candidates, selected_magnitudes
    return list(zip(selected_candidates, selected_magnitudes))


def _prepare_ncl_center_candidates(
    grid,
    magnitude,
    density,
    start_points,
    ncl_preset,
    sample_grid_field_array,
):
    if start_points is None:
        candidates = _default_ncl_box_center_candidates(
            grid,
            density=density,
            ncl_preset=ncl_preset,
        )
        candidate_magnitudes = sample_grid_field_array(grid, magnitude, candidates)
        return candidates, candidate_magnitudes

    candidates = np.array(start_points, dtype=float, copy=True)
    if candidates.ndim != 2 or candidates.shape[1] != 2:
        raise ValueError("'start_points' must be an (N, 2) array")
    period_x = getattr(grid, "period_x", None)
    if period_x:
        finite_x = np.isfinite(candidates[:, 0])
        if np.any(finite_x):
            candidates[finite_x, 0] = grid.x_origin + np.mod(
                candidates[finite_x, 0] - grid.x_origin, float(period_x)
            )
    candidate_magnitudes = sample_grid_field_array(grid, magnitude, candidates)
    return candidates, candidate_magnitudes


def _default_ncl_candidate_shape(grid, density):
    density_xy = _density_xy(density)
    cyclic_open = bool(
        getattr(grid, "cyclic_x", False)
        and not getattr(grid, "has_closed_cyclic_endpoint", False)
    )
    x_cells = grid.nx if cyclic_open else (grid.nx - 1)
    candidate_nx = min(x_cells, max(int(np.ceil(30.0 * density_xy[0])), 1))
    candidate_ny = min(grid.ny - 1, max(int(np.ceil(30.0 * density_xy[1])), 1))
    return candidate_nx, candidate_ny


def _default_ncl_box_center_candidates(grid, density=1, ncl_preset=None):
    del ncl_preset
    if grid.nx < 2 or grid.ny < 2:
        return np.empty((0, 2), dtype=float)

    candidate_nx, candidate_ny = _default_ncl_candidate_shape(grid, density)
    cyclic_open = bool(
        getattr(grid, "cyclic_x", False)
        and not getattr(grid, "has_closed_cyclic_endpoint", False)
    )
    x_cells = grid.nx if cyclic_open else (grid.nx - 1)
    x_span = float(grid.nx) * float(grid.dx) if cyclic_open else float(grid.width)
    if candidate_nx == x_cells and candidate_ny == grid.ny - 1:
        xs = grid.x_origin + (np.arange(x_cells) + 0.5) * grid.dx
        ys = grid.y_origin + (np.arange(grid.ny - 1) + 0.5) * grid.dy
    else:
        x_edges = np.linspace(
            grid.x_origin, grid.x_origin + x_span, candidate_nx + 1
        )
        y_edges = np.linspace(
            grid.y_origin, grid.y_origin + grid.height, candidate_ny + 1
        )
        xs = 0.5 * (x_edges[:-1] + x_edges[1:])
        ys = 0.5 * (y_edges[:-1] + y_edges[1:])
    grid_x, grid_y = np.meshgrid(xs, ys, indexing="xy")
    return np.column_stack([grid_x.ravel(), grid_y.ravel()])


def _valid_ncl_center_candidates(
    grid,
    candidates,
    candidate_magnitudes,
    display_points,
    start_points,
    viewport=None,
    viewport_margin_px=1e-3,
    min_magnitude=None,
    max_magnitude=None,
):
    candidates = np.asarray(candidates, dtype=float)
    display_points = np.asarray(display_points, dtype=float)
    candidate_magnitudes = np.asarray(candidate_magnitudes, dtype=float)
    if candidates.shape[0] == 0:
        return np.empty(0, dtype=bool)

    x_min = float(grid.x_origin)
    x_max = x_min + float(grid.width)
    y_min = float(grid.y_origin)
    y_max = y_min + float(grid.height)
    cyclic_x = bool(getattr(grid, "cyclic_x", False))
    if cyclic_x:
        in_grid = (
            np.isfinite(candidates[:, 0])
            & (candidates[:, 1] >= y_min)
            & (candidates[:, 1] <= y_max)
        )
    else:
        in_grid = (
            (candidates[:, 0] >= x_min)
            & (candidates[:, 0] <= x_max)
            & (candidates[:, 1] >= y_min)
            & (candidates[:, 1] <= y_max)
        )
    if start_points is not None and not np.all(in_grid):
        bad_idx = int(np.flatnonzero(~in_grid)[0])
        xd, yd = candidates[bad_idx]
        raise ValueError(f"Starting point ({xd}, {yd}) outside of data boundaries")

    valid = (
        in_grid
        & np.isfinite(display_points).all(axis=1)
        & np.isfinite(candidate_magnitudes)
    )
    if min_magnitude is not None:
        valid &= candidate_magnitudes >= float(min_magnitude)
    if max_magnitude is not None:
        valid &= candidate_magnitudes <= float(max_magnitude)

    if viewport is not None:
        vx0 = float(viewport.x0)
        vy0 = float(viewport.y0)
        vx1 = float(viewport.x1)
        vy1 = float(viewport.y1)
        if (
            np.isfinite(vx0)
            and np.isfinite(vy0)
            and np.isfinite(vx1)
            and np.isfinite(vy1)
            and vx1 > vx0
            and vy1 > vy0
        ):
            margin = max(float(viewport_margin_px), 0.0)
            valid &= (
                (display_points[:, 0] >= vx0 - margin)
                & (display_points[:, 0] <= vx1 + margin)
                & (display_points[:, 1] >= vy0 - margin)
                & (display_points[:, 1] <= vy1 + margin)
            )

    return valid


def _trace_ncl_curve(
    start_point,
    total_length_px,
    anchor,
    grid,
    u,
    v,
    transform,
    step_px,
    speed_scale,
    viewport,
    display_sampler=None,
    native_trace_context=None,
    trace_ncl_direction_fn=None,
):
    if total_length_px <= 0:
        return None

    if anchor == "center":
        backward = trace_ncl_direction_fn(
            start_point,
            total_length_px / 2.0,
            -1.0,
            grid,
            u,
            v,
            transform,
            step_px,
            speed_scale,
            viewport,
            display_sampler=display_sampler,
            native_trace_context=native_trace_context,
        )
        forward = trace_ncl_direction_fn(
            start_point,
            total_length_px / 2.0,
            1.0,
            grid,
            u,
            v,
            transform,
            step_px,
            speed_scale,
            viewport,
            display_sampler=display_sampler,
            native_trace_context=native_trace_context,
        )
        if backward is None and forward is None:
            return None
        if backward is None:
            return forward
        if forward is None:
            return backward[::-1]
        return np.vstack([backward[::-1], forward[1:]])

    if anchor == "tail":
        return trace_ncl_direction_fn(
            start_point,
            total_length_px,
            1.0,
            grid,
            u,
            v,
            transform,
            step_px,
            speed_scale,
            viewport,
            display_sampler=display_sampler,
            native_trace_context=native_trace_context,
        )

    backward = trace_ncl_direction_fn(
        start_point,
        total_length_px,
        -1.0,
        grid,
        u,
        v,
        transform,
        step_px,
        speed_scale,
        viewport,
        display_sampler=display_sampler,
        native_trace_context=native_trace_context,
    )
    if backward is None:
        return None
    return backward[::-1]


def _build_ncl_curve(
    start_point,
    total_length_px,
    anchor,
    grid,
    u,
    v,
    transform,
    step_px,
    speed_scale,
    viewport,
    display_sampler=None,
    native_trace_context=None,
    trace_ncl_curve_fn=None,
    evaluate_ncl_display_curve_fn=None,
):
    current_length_px = float(total_length_px)

    for _ in range(4):
        traced = trace_ncl_curve_fn(
            start_point=start_point,
            total_length_px=current_length_px,
            anchor=anchor,
            grid=grid,
            u=u,
            v=v,
            transform=transform,
            step_px=step_px,
            speed_scale=speed_scale,
            viewport=viewport,
            display_sampler=display_sampler,
            native_trace_context=native_trace_context,
        )
        if traced is None:
            current_length_px *= 0.78
            if current_length_px <= step_px:
                break
            continue

        display_curve_hint = None
        if isinstance(traced, tuple) and len(traced) == 2:
            curve, display_curve_hint = traced
        else:
            curve = traced

        if curve is not None and len(curve) >= 2:
            if display_curve_hint is None:
                display_curve, transform_failed = evaluate_ncl_display_curve_fn(
                    curve,
                    transform,
                    viewport=viewport,
                )
            else:
                try:
                    display_curve, transform_failed = evaluate_ncl_display_curve_fn(
                        curve,
                        transform,
                        viewport=viewport,
                        display_curve=display_curve_hint,
                    )
                except TypeError as err:
                    if "display_curve" not in str(err):
                        raise
                    display_curve, transform_failed = evaluate_ncl_display_curve_fn(
                        curve,
                        transform,
                        viewport=viewport,
                    )
            if display_curve is not None:
                return curve, display_curve
            if transform_failed:
                return curve, None

        current_length_px *= 0.78
        if current_length_px <= step_px:
            break

    return None


_VectorGeometry = _artist_helpers._DynamicGeometry
_VectorGeometryOnDraw = _artist_helpers._DynamicGeometryOnDraw
_VectorLines = _artist_helpers._DynamicLineCollection
_VectorHeads = _artist_helpers._DynamicPolyCollection


def _curly_vector_ncl_impl(
    axes,
    x,
    y,
    u,
    v,
    density=1,
    linewidth=None,
    color=None,
    vmin=None,
    vmax=None,
    cmap=None,
    norm=None,
    alpha=None,
    facecolor=None,
    edgecolor=None,
    rasterized=None,
    arrowsize=1,
    arrowstyle="->",
    transform=None,
    zorder=None,
    start_points=None,
    integration_direction="both",
    grains=15,
    broken_streamlines=True,
    anchor=None,
    ref_magnitude=None,
    ref_length=None,
    ref_length_px=None,
    min_frac_length=0.0,
    min_distance=None,
    avoid_overlap=False,
    min_path_distance=None,
    allow_non_uniform_grid=False,
    ncl_preset=None,
    min_magnitude=None,
    max_magnitude=None,
    cyclic=False,
    polar=False,
    zero_field_label=None,
    color_along_curve=False,
    *,
    grid_cls=Grid,
    prepare_ncl_display_sampler_fn=None,
    prepare_ncl_native_trace_context_fn=None,
    select_ncl_centers_fn=None,
    build_ncl_curve_fn=None,
    sample_grid_field_fn=None,
    sample_grid_field_array_fn=None,
    build_open_arrow_segments_batch_fn=None,
    build_filled_arrow_polygons_batch_fn=None,
    display_points_to_data_fn=None,
    trace_ncl_glyphs_batch_fn=None,
    filter_non_overlapping_curves_fn=None,
    result_cls=None,
    existing_result=None,
    rebuild=None,
    regridded=False,
):
    _normalize_density_pair(density)
    arrowsize = _validate_required_positive_finite(arrowsize, "arrowsize")
    min_mag_bound, max_mag_bound = _validate_magnitude_bounds(
        min_magnitude, max_magnitude
    )
    resolved_zero_label = _resolve_zero_field_label(zero_field_label)
    if existing_result is None:
        if polar:
            u, v = _convert_polar_to_cartesian(u, v)
        if cyclic:
            x, y, u, v, color, linewidth, cyclic_x = _strip_closed_cyclic_column(
                x, y, u, v, color=color, linewidth=linewidth
            )
        else:
            cyclic_x = False
    else:
        cyclic_x = bool(cyclic)

    if cyclic_x:
        grid = grid_cls(
            x, y, allow_non_uniform=allow_non_uniform_grid, cyclic_x=True
        )
    else:
        grid = grid_cls(x, y, allow_non_uniform=allow_non_uniform_grid)
    if existing_result is None:
        _warn_legacy_streamline_controls(grains, broken_streamlines)

    ref_magnitude_value = _validate_positive_finite_optional(
        ref_magnitude, "ref_magnitude"
    )
    ref_length_value = _validate_positive_finite_optional(ref_length, "ref_length")
    ref_length_px_value = _validate_positive_finite_optional(
        ref_length_px, "ref_length_px"
    )
    collision_clearance_frac = _resolve_collision_clearance_fraction(
        avoid_overlap=avoid_overlap,
        min_path_distance=min_path_distance,
        density=density,
        min_distance=min_distance,
        ncl_preset=ncl_preset,
    )

    if zorder is None:
        zorder = mlines.Line2D.zorder
    if transform is None:
        transform = axes.transData
    if color is None:
        color = axes._get_lines.get_next_color()
    if linewidth is None:
        linewidth = mpl.rcParams["lines.linewidth"]

    x_extent_max = (
        grid.x_origin + float(grid.period_x)
        if getattr(grid, "cyclic_x", False) and getattr(grid, "period_x", None)
        else grid.x_origin + grid.width
    )
    x_nodes = grid.x_origin + np.arange(grid.nx, dtype=float) * grid.dx
    y_nodes = grid.y_origin + np.arange(grid.ny, dtype=float) * grid.dy
    _artist_helpers._update_axes_datalim_for_grid(
        axes,
        grid.x_origin,
        grid.y_origin,
        x_extent_max,
        grid.y_origin + grid.height,
        transform,
        existing_result=existing_result,
        x_minpos=_artist_helpers._min_positive_finite(x_nodes),
        y_minpos=_artist_helpers._min_positive_finite(y_nodes),
    )
    artist_transform, artist_inverse_transform, bake_display_geometry = (
        _resolve_artist_coordinate_context(axes, transform)
    )
    is_polar_axes = _is_matplotlib_polar_axes(axes)
    effective_target_crs = (
        getattr(axes, "projection", None) if regridded else transform
    )
    geographic_cos_lat = bool(_is_geographic_transform(axes, effective_target_crs))

    if u.shape != grid.shape or v.shape != grid.shape:
        raise ValueError("'u' and 'v' must match the shape of the (x, y) grid")

    if existing_result is None:
        u = _as_finite_or_nan_float64(u)
        v = _as_finite_or_nan_float64(v)
        magnitude = np.hypot(u, v)
    else:
        magnitude = existing_result.magnitude
    valid_magnitude = magnitude[np.isfinite(magnitude)]

    resolved_anchor = _resolve_curly_anchor(anchor, integration_direction)

    if valid_magnitude.size == 0:
        use_empty_colormapping = _artist_helpers._should_use_empty_colormapping(
            color,
            grid.shape,
            cmap=cmap,
            norm=norm,
            vmin=vmin,
            vmax=vmax,
        )
        return _artist_helpers._handle_empty_magnitude_result(
            axes,
            existing_result=existing_result,
            artist_transform=artist_transform,
            zorder=zorder,
            alpha=alpha,
            rasterized=rasterized,
            resolved_zero_label=resolved_zero_label,
            cmap=cmap,
            norm=norm,
            vmin=vmin,
            vmax=vmax,
            use_colormapping=use_empty_colormapping,
            build_result_fn=lambda lc, zero_field_text: result_cls(
                lc,
                (),
                0.0,
                magnitude,
                zorder,
                artist_transform,
                axes,
                linewidth,
                color,
                lc.cmap
                if use_empty_colormapping
                else _resolve_cmap(cmap, allow_none=True),
                arrowsize,
                arrowstyle,
                start_points,
                integration_direction,
                grains,
                broken_streamlines,
                allow_non_uniform_grid,
                density=density,
                anchor=resolved_anchor,
                ncl_preset=ncl_preset,
                length_scale=None,
                rasterized=rasterized,
                max_magnitude=None,
                min_magnitude=min_mag_bound,
                zero_field_text=zero_field_text,
            ),
        )

    (
        color_field,
        line_width_field,
        use_multicolor_lines,
        color_default,
        line_width_default,
        cmap,
        norm,
    ) = _artist_helpers._coerce_style_fields(
        color,
        linewidth,
        grid.shape,
        existing_result=existing_result,
        cmap=cmap,
        norm=norm,
        vmin=vmin,
        vmax=vmax,
    )
    use_segment_colors = bool(color_along_curve) and use_multicolor_lines

    default_max_length_px = _default_ncl_max_length_px(axes.bbox, grid)
    axes_width_px = max(float(axes.bbox.width), 1.0)

    # Priority: ref_length_px (absolute) > ref_length (relative to axes width)
    requested_ref_length_px = (
        max(ref_length_px_value, 1.0)
        if ref_length_px_value is not None
        else (
            max(axes_width_px * ref_length_value, 1.0)
            if ref_length_value is not None
            else 0.0
        )
    )

    ref_mag = 0.0 if ref_magnitude_value is None else ref_magnitude_value
    min_frac_length = float(np.clip(min_frac_length, 0.0, 1.0))
    in_range_mask = np.isfinite(magnitude)
    if min_mag_bound is not None:
        in_range_mask = in_range_mask & (magnitude >= min_mag_bound)
    if max_mag_bound is not None:
        in_range_mask = in_range_mask & (magnitude <= max_mag_bound)
    in_range_magnitude = magnitude[in_range_mask]
    if in_range_magnitude.size > 0:
        min_mag = float(np.min(in_range_magnitude))
        max_mag = float(np.max(in_range_magnitude))
        max_mag_for_result = max_mag
        if max_mag > 0.0:
            length_scale = _resolve_ncl_length_scale(
                min_mag=min_mag,
                max_mag=max_mag,
                ref_mag=ref_mag,
                requested_ref_length_px=requested_ref_length_px,
                min_frac_length=min_frac_length,
                default_max_length_px=default_max_length_px,
            )
            length_scale["axes_width_px"] = axes_width_px
            ref_length_frac = float(length_scale["ref_length_px"]) / axes_width_px
        else:
            length_scale = None
            ref_length_frac = 0.0
    else:
        min_mag = 0.0
        max_mag = 0.0
        max_mag_for_result = None
        length_scale = None
        ref_length_frac = 0.0
    step_px = max(1.5, axes_width_px * 0.0045)
    arrow_min_edge_px = max(axes_width_px * 0.003 * max(float(arrowsize), 0.1), 1.2)
    arrow_max_edge_px = max(
        axes_width_px * 0.012 * max(float(arrowsize), 0.1), arrow_min_edge_px
    )
    trace_grid = grid
    trace_u = u
    trace_v = v
    trace_magnitude = magnitude
    trace_color_field = color_field
    trace_line_width_field = line_width_field

    if getattr(grid, "has_closed_cyclic_endpoint", False):
        trace_grid = grid_cls(x, y, allow_non_uniform=allow_non_uniform_grid)
        trace_grid.period_x = grid.period_x
        display_sampler = prepare_ncl_display_sampler_fn(trace_grid, transform)
    else:
        display_sampler = prepare_ncl_display_sampler_fn(grid, transform)
        if getattr(grid, "cyclic_x", False) and display_sampler is not None:
            cell_valid = getattr(display_sampler, "cell_valid", None)
            if (
                isinstance(cell_valid, np.ndarray)
                and cell_valid.ndim == 2
                and cell_valid.shape[1] == grid.nx
                and not np.any(cell_valid[:, -1])
            ):
                xs_base = grid.x_origin + np.arange(grid.nx, dtype=float) * grid.dx
                ys_ext = grid.y_origin + np.arange(grid.ny, dtype=float) * grid.dy
                xs_ext, _ = _extend_open_cyclic_fields(xs_base, float(grid.period_x))
                ext_grid = grid_cls(
                    xs_ext, ys_ext, allow_non_uniform=allow_non_uniform_grid
                )
                ext_sampler = prepare_ncl_display_sampler_fn(ext_grid, transform)
                ext_valid = getattr(ext_sampler, "cell_valid", None)
                if (
                    ext_sampler is not None
                    and isinstance(ext_valid, np.ndarray)
                    and ext_valid.ndim == 2
                    and ext_valid.shape[1] == ext_grid.nx - 1
                    and np.any(ext_valid[:, -1])
                ):
                    ext_grid.period_x = grid.period_x
                    trace_grid = ext_grid
                    display_sampler = ext_sampler
                    _, (
                        trace_u,
                        trace_v,
                        trace_magnitude,
                        trace_color_field,
                        trace_line_width_field,
                    ) = _extend_open_cyclic_fields(
                        xs_base,
                        float(grid.period_x),
                        u,
                        v,
                        magnitude,
                        color_field,
                        line_width_field,
                    )

    native_trace_context = prepare_ncl_native_trace_context_fn(
        grid=trace_grid,
        u=trace_u,
        v=trace_v,
        viewport=axes.bbox,
        display_sampler=display_sampler,
    )
    if native_trace_context is not None:
        native_trace_context.geographic_cos_lat = geographic_cos_lat

    supports_array_centers = (
        isinstance(select_ncl_centers_fn, partial)
        and select_ncl_centers_fn.func is _select_ncl_centers
    ) or (select_ncl_centers_fn is _select_ncl_centers)
    center_bound_kwargs = {}
    if min_mag_bound is not None:
        center_bound_kwargs["min_magnitude"] = min_mag_bound
    if max_mag_bound is not None:
        center_bound_kwargs["max_magnitude"] = max_mag_bound
    if supports_array_centers:
        selected_centers_arr, selected_mags_arr = select_ncl_centers_fn(
            grid=trace_grid,
            magnitude=trace_magnitude,
            transform=transform,
            axes=axes,
            density=density,
            start_points=start_points,
            min_distance=min_distance,
            display_sampler=display_sampler,
            ncl_preset=ncl_preset,
            return_arrays=True,
            **center_bound_kwargs,
        )
    else:
        selected_centers = select_ncl_centers_fn(
            grid=trace_grid,
            magnitude=trace_magnitude,
            transform=transform,
            axes=axes,
            density=density,
            start_points=start_points,
            min_distance=min_distance,
            display_sampler=display_sampler,
            ncl_preset=ncl_preset,
            **center_bound_kwargs,
        )
        if len(selected_centers) > 0:
            selected_centers_arr = np.asarray(
                [center for center, _ in selected_centers], dtype=float
            )
            selected_mags_arr = np.asarray(
                [center_mag for _, center_mag in selected_centers], dtype=float
            )
        else:
            selected_centers_arr = np.empty((0, 2), dtype=float)
            selected_mags_arr = np.empty(0, dtype=float)

    normalized_arrowstyle = str(arrowstyle).strip()
    use_batched_open_heads = normalized_arrowstyle == "->"
    use_batched_filled_heads = normalized_arrowstyle == "-|>"
    if use_batched_open_heads:
        if build_open_arrow_segments_batch_fn is None:
            raise RuntimeError(
                "Open-arrow rendering requires build_open_arrow_segments_batch_fn"
            )
    elif use_batched_filled_heads:
        if build_filled_arrow_polygons_batch_fn is None:
            raise RuntimeError(
                "Filled-arrow rendering requires "
                "build_filled_arrow_polygons_batch_fn"
            )
    else:
        raise ValueError(f"Unsupported arrowstyle {arrowstyle!r}")
    if isinstance(edgecolor, str) and edgecolor.strip().lower() == "face":
        edgecolor = "face"

    supports_packed_trace = (
        isinstance(trace_ncl_glyphs_batch_fn, partial)
        and trace_ncl_glyphs_batch_fn.func
        is _native_helpers._call_native_trace_ncl_glyphs_batch
    ) or (
        trace_ncl_glyphs_batch_fn is _native_helpers._call_native_trace_ncl_glyphs_batch
    )
    supports_packed_open = (
        isinstance(build_open_arrow_segments_batch_fn, partial)
        and build_open_arrow_segments_batch_fn.func
        is _artist_helpers._build_open_arrow_segments_batch
    ) or (
        build_open_arrow_segments_batch_fn
        is _artist_helpers._build_open_arrow_segments_batch
    )
    supports_packed_filled = (
        isinstance(build_filled_arrow_polygons_batch_fn, partial)
        and build_filled_arrow_polygons_batch_fn.func
        is _artist_helpers._build_filled_arrow_polygons_batch
    ) or (
        build_filled_arrow_polygons_batch_fn
        is _artist_helpers._build_filled_arrow_polygons_batch
    )

    valid_centers = np.empty((0, 2), dtype=float)
    valid_mags = np.empty(0, dtype=float)
    packed_mode = False
    shaft_points = np.empty((0, 2), dtype=float)
    packed_data_points = np.empty((0, 2), dtype=float)
    packed_display_points = np.empty((0, 2), dtype=float)
    packed_curve_offsets = np.zeros(1, dtype=np.intp)
    shaft_list = []
    data_curve_list = []
    display_curve_list = []

    if (
        length_scale is not None
        and trace_ncl_glyphs_batch_fn is not None
        and native_trace_context is not None
        and len(selected_centers_arr) > 0
    ):
        target_lengths_arr = _curve_lengths_from_magnitudes(
            selected_mags_arr, length_scale
        )
        if supports_packed_trace:
            valid_indices, data_points, display_points, curve_offsets = (
                trace_ncl_glyphs_batch_fn(
                    native_trace_context=native_trace_context,
                    centers=selected_centers_arr,
                    target_lengths_px=target_lengths_arr,
                    anchor=resolved_anchor,
                    step_px=step_px,
                    speed_scale=max_mag,
                    return_packed=True,
                )
            )
            if valid_indices.size > 0:
                lengths = np.diff(curve_offsets)
                if not np.all(lengths >= 2):
                    keep_len = lengths >= 2
                    data_points, display_points, curve_offsets = (
                        _repack_selected_packed_curves(
                            data_points, display_points, curve_offsets, keep_len
                        )
                    )
                    valid_indices = valid_indices[keep_len]
                if valid_indices.size > 0:
                    valid_centers = selected_centers_arr[valid_indices]
                    valid_mags = selected_mags_arr[valid_indices]
                    if bake_display_geometry:
                        (
                            shaft_points,
                            packed_display_points,
                            packed_curve_offsets,
                            keep,
                        ) = _bake_packed_display_curves(
                            display_points,
                            curve_offsets,
                            artist_transform,
                            artist_inverse_transform,
                            display_points_to_data_fn,
                        )
                        if is_polar_axes and len(shaft_points) > 0:
                            shaft_points = _unwrap_polar_packed_curves(
                                shaft_points, packed_curve_offsets
                            )
                        if not np.all(keep):
                            valid_centers = valid_centers[keep]
                            valid_mags = valid_mags[keep]
                        if use_segment_colors and valid_centers.size > 0:
                            if np.all(keep):
                                packed_data_points = data_points
                            else:
                                packed_data_points, _ = (
                                    _repack_selected_packed_arrays(
                                        curve_offsets, keep, data_points
                                    )
                                )
                    else:
                        shaft_points = data_points
                        if use_segment_colors:
                            packed_data_points = data_points
                        packed_display_points = display_points
                        packed_curve_offsets = curve_offsets
                    packed_mode = True
        else:
            valid_indices, traced_curves, traced_display_curves = (
                trace_ncl_glyphs_batch_fn(
                    native_trace_context=native_trace_context,
                    centers=selected_centers_arr,
                    target_lengths_px=target_lengths_arr,
                    anchor=resolved_anchor,
                    step_px=step_px,
                    speed_scale=max_mag,
                )
            )
            kept_idx = []
            for idx, curve, display_curve in zip(
                valid_indices, traced_curves, traced_display_curves
            ):
                if len(curve) < 2:
                    continue
                artist_curve = curve
                if bake_display_geometry:
                    baked_curve = display_points_to_data_fn(
                        artist_transform,
                        display_curve,
                        inverse_transform=artist_inverse_transform,
                    )
                    if baked_curve is None or len(baked_curve) < 2:
                        continue
                    if is_polar_axes:
                        baked_curve = np.array(baked_curve, dtype=float, copy=True)
                        baked_curve[:, 0] = np.unwrap(baked_curve[:, 0])
                    artist_curve = baked_curve
                kept_idx.append(int(idx))
                shaft_list.append(artist_curve)
                if use_segment_colors and bake_display_geometry:
                    data_curve_list.append(curve)
                display_curve_list.append(display_curve)
            if kept_idx:
                idx_arr = np.asarray(kept_idx, dtype=np.intp)
                valid_centers = selected_centers_arr[idx_arr]
                valid_mags = selected_mags_arr[idx_arr]
    elif length_scale is not None and len(selected_centers_arr) > 0:
        target_lengths_arr = _curve_lengths_from_magnitudes(
            selected_mags_arr, length_scale
        )
        kept_idx = []
        for idx in range(len(selected_centers_arr)):
            curve_result = build_ncl_curve_fn(
                start_point=selected_centers_arr[idx],
                total_length_px=float(target_lengths_arr[idx]),
                anchor=resolved_anchor,
                grid=trace_grid,
                u=trace_u,
                v=trace_v,
                transform=transform,
                step_px=step_px,
                speed_scale=max_mag,
                viewport=axes.bbox,
                display_sampler=display_sampler,
                native_trace_context=native_trace_context,
            )
            if curve_result is None:
                continue
            curve, display_curve = curve_result
            if len(curve) < 2:
                continue
            artist_curve = curve
            if bake_display_geometry:
                baked_curve = display_points_to_data_fn(
                    artist_transform,
                    display_curve,
                    inverse_transform=artist_inverse_transform,
                )
                if baked_curve is None or len(baked_curve) < 2:
                    continue
                if is_polar_axes:
                    baked_curve = np.array(baked_curve, dtype=float, copy=True)
                    baked_curve[:, 0] = np.unwrap(baked_curve[:, 0])
                artist_curve = baked_curve
            kept_idx.append(idx)
            shaft_list.append(artist_curve)
            if use_segment_colors and bake_display_geometry:
                data_curve_list.append(curve)
            display_curve_list.append(display_curve)
        if kept_idx:
            idx_arr = np.asarray(kept_idx, dtype=np.intp)
            valid_centers = selected_centers_arr[idx_arr]
            valid_mags = selected_mags_arr[idx_arr]

    if collision_clearance_frac is not None and len(valid_centers) > 1:
        active_filter = filter_non_overlapping_curves_fn
        if active_filter is None:
            active_filter = partial(
                _native_helpers._call_native_filter_non_overlapping_curves,
                _native_helpers._rs_filter_non_overlapping_curves,
            )
        if packed_mode:
            collision_display_points = packed_display_points
            collision_offsets = packed_curve_offsets
        else:
            collision_display_points, collision_offsets = (
                _artist_helpers._pack_display_curves(display_curve_list)
            )
        selected_curve_indices = active_filter(
            display_points=collision_display_points,
            curve_offsets=collision_offsets,
            viewport=axes.bbox,
            min_clearance_frac=collision_clearance_frac,
        )
        if selected_curve_indices is not None:
            selected_curve_indices = np.asarray(selected_curve_indices, dtype=np.intp)
            n_curves = len(valid_centers)
            if selected_curve_indices.size < n_curves:
                keep_collision = np.zeros(n_curves, dtype=bool)
                keep_collision[selected_curve_indices] = True
                valid_centers = valid_centers[keep_collision]
                valid_mags = valid_mags[keep_collision]
                if packed_mode:
                    if use_segment_colors and bake_display_geometry:
                        (
                            shaft_points,
                            packed_display_points,
                            packed_data_points,
                            packed_curve_offsets,
                        ) = _repack_selected_packed_arrays(
                            packed_curve_offsets,
                            keep_collision,
                            shaft_points,
                            packed_display_points,
                            packed_data_points,
                        )
                    else:
                        shaft_points, packed_display_points, packed_curve_offsets = (
                            _repack_selected_packed_curves(
                                shaft_points,
                                packed_display_points,
                                packed_curve_offsets,
                                keep_collision,
                            )
                        )
                        if use_segment_colors:
                            packed_data_points = shaft_points
                else:
                    keep_list = np.flatnonzero(keep_collision).tolist()
                    shaft_list = [shaft_list[idx] for idx in keep_list]
                    display_curve_list = [display_curve_list[idx] for idx in keep_list]
                    if use_segment_colors and bake_display_geometry:
                        data_curve_list = [data_curve_list[idx] for idx in keep_list]

    n_valid = len(valid_centers)
    if use_segment_colors and not packed_mode and n_valid > 0:
        shaft_points, packed_curve_offsets = _artist_helpers._pack_display_curves(
            shaft_list
        )
        if bake_display_geometry:
            packed_data_points, _ = _artist_helpers._pack_display_curves(
                data_curve_list
            )
        else:
            packed_data_points = shaft_points

    glyph_linewidths = None
    glyph_scalars = None
    vertex_scalars = None
    if n_valid > 0 and (line_width_field is not None or use_multicolor_lines):
        use_batch_field_sampler = sample_grid_field_array_fn is not None or (
            sample_grid_field_fn is None
            or (
                isinstance(sample_grid_field_fn, partial)
                and sample_grid_field_fn.func
                is _native_helpers._call_native_sample_grid_field
                and sample_grid_field_fn.args == (_rs_sample_grid_field,)
            )
        )
        if use_batch_field_sampler:

            def _batch_sample_field(field, points=valid_centers):
                if sample_grid_field_array_fn is not None:
                    return sample_grid_field_array_fn(trace_grid, field, points)
                return _native_helpers._call_native_sample_grid_field_array(
                    _rs_sample_grid_field_array,
                    trace_grid,
                    field,
                    points,
                    (len(points),),
                )

            if trace_line_width_field is not None:
                raw_widths = _batch_sample_field(trace_line_width_field)
                if raw_widths is not None:
                    raw_widths = np.asarray(raw_widths, dtype=float)
                    glyph_linewidths = np.where(
                        np.isfinite(raw_widths), raw_widths, line_width_default
                    )

            if use_segment_colors:
                raw_colors = _batch_sample_field(trace_color_field, packed_data_points)
                if raw_colors is not None:
                    raw_colors = np.asarray(raw_colors, dtype=float)
                    vertex_scalars = np.where(
                        np.isfinite(raw_colors), raw_colors, np.nan
                    )
            elif use_multicolor_lines:
                raw_colors = _batch_sample_field(trace_color_field)
                if raw_colors is not None:
                    raw_colors = np.asarray(raw_colors, dtype=float)
                    glyph_scalars = np.where(
                        np.isfinite(raw_colors), raw_colors, color_default
                    )

        if trace_line_width_field is not None and glyph_linewidths is None:
            glyph_linewidths = np.empty(n_valid, dtype=float)
            for idx in range(n_valid):
                sampled_width = sample_grid_field_fn(
                    trace_grid,
                    trace_line_width_field,
                    valid_centers[idx, 0],
                    valid_centers[idx, 1],
                )
                glyph_linewidths[idx] = (
                    float(sampled_width)
                    if sampled_width is not None
                    else line_width_default
                )

        if use_segment_colors and vertex_scalars is None:
            n_pts = len(packed_data_points)
            vertex_scalars = np.full(n_pts, np.nan, dtype=float)
            for idx in range(n_pts):
                sampled_color = sample_grid_field_fn(
                    trace_grid,
                    trace_color_field,
                    packed_data_points[idx, 0],
                    packed_data_points[idx, 1],
                )
                if sampled_color is not None:
                    val = float(sampled_color)
                    if np.isfinite(val):
                        vertex_scalars[idx] = val
        elif use_multicolor_lines and not use_segment_colors and glyph_scalars is None:
            glyph_scalars = np.empty(n_valid, dtype=float)
            for idx in range(n_valid):
                sampled_color = sample_grid_field_fn(
                    trace_grid,
                    trace_color_field,
                    valid_centers[idx, 0],
                    valid_centers[idx, 1],
                )
                glyph_scalars[idx] = (
                    float(sampled_color) if sampled_color is not None else color_default
                )

    streamlines = []
    line_scalars = np.empty(0, dtype=float) if use_multicolor_lines else None
    line_widths = None
    arrows = []
    filled_polygons = []
    polygon_facecolors = []
    polygon_edgecolors = []
    polygon_linewidths = []
    polygon_scalars = None

    if n_valid > 0:
        head_lengths_px, head_widths_px = _resolve_open_arrow_sizes_vectorized(
            valid_mags,
            max_mag=max_mag,
            min_edge_px=arrow_min_edge_px,
            max_edge_px=arrow_max_edge_px,
        )
        shaft_linewidths_arg = (
            glyph_linewidths if line_width_field is not None else float(linewidth)
        )
        if use_segment_colors:
            shaft_segments, seg_scalars, tip_scalars, seg_linewidths = (
                _artist_helpers._expand_curves_to_colored_segments(
                    shaft_points=shaft_points,
                    curve_offsets=packed_curve_offsets,
                    vertex_scalars=vertex_scalars,
                    color_default=color_default,
                    glyph_linewidths=(
                        glyph_linewidths if line_width_field is not None else None
                    ),
                )
            )
        else:
            shafts = (
                _slice_packed_curves(shaft_points, packed_curve_offsets)
                if packed_mode
                else shaft_list
            )

        if use_batched_open_heads:
            if packed_mode and supports_packed_open:
                open_head_segments, source_positions = (
                    build_open_arrow_segments_batch_fn(
                        transform=artist_transform,
                        display_points=packed_display_points,
                        curve_offsets=packed_curve_offsets,
                        head_lengths_px=head_lengths_px,
                        head_widths_px=head_widths_px,
                        inverse_transform=artist_inverse_transform,
                    )
                )
            else:
                open_display = (
                    _slice_packed_curves(packed_display_points, packed_curve_offsets)
                    if packed_mode
                    else display_curve_list
                )
                open_head_segments, source_positions = (
                    build_open_arrow_segments_batch_fn(
                        transform=artist_transform,
                        display_curves=open_display,
                        head_lengths_px=head_lengths_px,
                        head_widths_px=head_widths_px,
                        inverse_transform=artist_inverse_transform,
                    )
                )
            if bake_display_geometry and is_polar_axes and len(open_head_segments) > 0:
                open_head_segments = _unwrap_polar_arrow_vertices(
                    open_head_segments, tip_index=1
                )
            if use_segment_colors:
                streamlines, line_scalars, line_widths = (
                    _artist_helpers._assemble_colored_open_head_segments(
                        shaft_segments=shaft_segments,
                        seg_scalars=seg_scalars,
                        seg_linewidths=seg_linewidths,
                        tip_scalars=tip_scalars,
                        glyph_linewidths=glyph_linewidths,
                        head_segments=open_head_segments,
                        source_positions=source_positions,
                        use_linewidth_field=line_width_field is not None,
                    )
                )
            else:
                streamlines, line_scalars, line_widths = (
                    _artist_helpers._assemble_open_head_streamlines(
                        shafts=shafts,
                        shaft_colors=glyph_scalars if use_multicolor_lines else None,
                        shaft_linewidths=shaft_linewidths_arg,
                        head_segments=open_head_segments,
                        source_positions=source_positions,
                        use_multicolor_lines=use_multicolor_lines,
                        use_linewidth_field=line_width_field is not None,
                    )
                )
        else:
            if packed_mode and supports_packed_filled:
                filled_polygons, polygon_sources = build_filled_arrow_polygons_batch_fn(
                    transform=artist_transform,
                    display_points=packed_display_points,
                    curve_offsets=packed_curve_offsets,
                    head_lengths_px=head_lengths_px,
                    head_widths_px=head_widths_px,
                    inverse_transform=artist_inverse_transform,
                )
            else:
                filled_display = (
                    _slice_packed_curves(packed_display_points, packed_curve_offsets)
                    if packed_mode
                    else display_curve_list
                )
                filled_polygons, polygon_sources = build_filled_arrow_polygons_batch_fn(
                    transform=artist_transform,
                    display_curves=filled_display,
                    head_lengths_px=head_lengths_px,
                    head_widths_px=head_widths_px,
                    inverse_transform=artist_inverse_transform,
                )

            if bake_display_geometry and is_polar_axes and len(filled_polygons) > 0:
                filled_polygons = _unwrap_polar_arrow_vertices(
                    filled_polygons, tip_index=0
                )

            head_scalar_source = tip_scalars if use_segment_colors else glyph_scalars
            if use_multicolor_lines:
                if len(filled_polygons) > 0 and head_scalar_source is not None:
                    polygon_scalars = np.asarray(head_scalar_source, dtype=float)[
                        np.asarray(polygon_sources, dtype=np.intp)
                    ]
                else:
                    polygon_scalars = np.empty(0, dtype=float)

            (
                streamlines,
                line_scalars,
                line_widths,
                polygon_facecolors,
                polygon_edgecolors,
                polygon_linewidths,
            ) = _artist_helpers._prepare_filled_head_artists_with_style(
                shafts=shaft_segments if use_segment_colors else shafts,
                shaft_colors=(
                    seg_scalars
                    if use_segment_colors
                    else (glyph_scalars if use_multicolor_lines else None)
                ),
                shaft_linewidths=(
                    seg_linewidths if use_segment_colors else shaft_linewidths_arg
                ),
                filled_polygons=filled_polygons,
                polygon_sources=polygon_sources,
                head_scalars=head_scalar_source,
                facecolor=facecolor,
                edgecolor=edgecolor,
                cmap=cmap,
                norm=norm,
                use_multicolor_lines=use_multicolor_lines,
                use_linewidth_field=line_width_field is not None,
                color=color,
                head_source_count=n_valid,
                head_linewidths=shaft_linewidths_arg,
            )

    synced = _artist_helpers._sync_or_create_stream_artists(
        axes,
        existing_result=existing_result,
        streamlines=streamlines,
        line_scalars=line_scalars,
        line_widths=line_widths,
        filled_polygons=filled_polygons,
        polygon_facecolors=polygon_facecolors,
        polygon_edgecolors=polygon_edgecolors,
        polygon_linewidths=polygon_linewidths,
        use_multicolor_lines=use_multicolor_lines,
        use_filled_heads=use_batched_filled_heads,
        use_linewidth_field=line_width_field is not None,
        color=color,
        linewidth=linewidth,
        cmap=cmap,
        norm=norm,
        alpha=alpha,
        facecolor=facecolor,
        edgecolor=edgecolor,
        zorder=zorder,
        rasterized=rasterized,
        artist_transform=artist_transform,
        resolved_zero_label=resolved_zero_label,
        has_vectors=(n_valid > 0),
        polygon_scalars=polygon_scalars,
    )
    if synced is None:
        existing_result.resolution = ref_length_frac
        existing_result.ref_length_fraction = ref_length_frac
        existing_result.length_scale = length_scale
        existing_result.max_magnitude = max_mag_for_result
        existing_result.min_magnitude = min_mag_bound
        return existing_result

    lc, arrows, zero_field_text = synced

    result = result_cls(
        lc,
        arrows,
        ref_length_frac,
        magnitude,
        zorder,
        artist_transform,
        axes,
        linewidth,
        color,
        cmap,
        arrowsize,
        arrowstyle,
        start_points,
        integration_direction,
        grains,
        broken_streamlines,
        allow_non_uniform_grid,
        density=density,
        anchor=resolved_anchor,
        ncl_preset=ncl_preset,
        length_scale=length_scale,
        rasterized=rasterized,
        max_magnitude=max_mag_for_result,
        min_magnitude=min_mag_bound,
        zero_field_text=zero_field_text,
    )

    if rebuild is not None:
        # Retain the validated inputs and the original color-cycle selection.
        rebuild.keywords.update(
            u=u,
            v=v,
            color=color,
            linewidth=linewidth,
            polar=False,
            cyclic=cyclic_x,
        )
        geometry = _VectorGeometry(result, transform, rebuild)
        for artist in (lc, *arrows):
            artist.geometry = geometry
    return result
