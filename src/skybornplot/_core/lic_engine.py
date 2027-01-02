"""Pure-Rust parallel Line Integral Convolution (LIC) engine."""

from __future__ import annotations

from functools import partial
from typing import Any

import matplotlib.cm as mcm
import matplotlib.colors as mcolors
import numpy as np

from .._adapters.geo_grid import (
    _compute_lonlat_grid_cartopy,
    _extract_projection_spec,
    _float_no_bool,
    _int_no_bool,
)
from .._adapters.grid_prepare import _resolve_cyclic_x_axis
from .._artists.dynamic import _DynamicGeometry
from .._artists.image_artists import _DynamicAxesImage, _resolve_axes_raster_shape
from .._artists.vector_artists import _resolve_cmap
from .._plot_rs.lic import (
    blend_lic_rgba as _rs_blend_lic_rgba,
)
from .._plot_rs.lic import (
    compute_lic_projected as _rs_compute_lic_projected,
)
from .._plot_rs.lic import (
    compute_lic_rectilinear as _rs_compute_lic_rectilinear,
)
from .._shared.axes import _is_cartopy_crs_like
from .._shared.coords import (
    _align_dataarray_fields,
    _extract_meshgrid_axes,
    _filled_float_array,
    _normalize_regular_grid_orientation,
    _warn_if_assumed_plate_carree_transform,
)
from .._shared.style import _is_bool_like, _normalize_artist_alpha, _normalize_choice
from .raster_engine import (
    _apply_initial_cartesian_bounds,
    _resolve_zorder,
    _validate_vmin_vmax,
)
from .result import LicPlotSet

_SUPPORTED_BLEND_MODES = ("luminance", "soft_light", "multiply")
_SUPPORTED_INTERPOLATIONS = ("bessel", "linear")
_DEFAULT_LUT_SIZE = 256


def _validate_int_bound(value: Any, name: str, *, min_value: int) -> int:
    ival = _int_no_bool(value, name)
    if ival < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value!r}")
    return ival


def _validate_contrast(contrast: Any) -> tuple[float, float]:
    if not isinstance(contrast, (tuple, list, np.ndarray)) or len(contrast) != 2:
        raise ValueError("contrast must be a 2-tuple (low_pct, high_pct)")
    lo = _float_no_bool(contrast[0], "contrast[0]")
    hi = _float_no_bool(contrast[1], "contrast[1]")
    if not (0.0 <= lo < hi <= 100.0):
        raise ValueError("contrast must satisfy 0 <= low_pct < high_pct <= 100")
    return lo, hi


def _build_pixel_axis_coords(
    lo: float,
    hi: float,
    n: int,
    scale: str,
    axis_obj: Any = None,
) -> np.ndarray:
    if scale == "log" and lo > 0.0 and hi > 0.0:
        edges = np.geomspace(lo, hi, n + 1, dtype=np.float64)
        return np.ascontiguousarray(np.sqrt(edges[:-1] * edges[1:]), dtype=np.float64)
    if scale != "linear" and axis_obj is not None and hasattr(axis_obj, "get_transform"):
        tr = axis_obj.get_transform()
        s_bounds = np.asarray(tr.transform(np.array([lo, hi], dtype=np.float64)), dtype=np.float64)
        if np.all(np.isfinite(s_bounds)):
            s_edges = np.linspace(float(s_bounds[0]), float(s_bounds[1]), n + 1, dtype=np.float64)
            s_mid = 0.5 * (s_edges[:-1] + s_edges[1:])
            coords = np.asarray(tr.inverted().transform(s_mid), dtype=np.float64)
            if np.all(np.isfinite(coords)):
                return np.ascontiguousarray(coords, dtype=np.float64)
    edges = np.linspace(lo, hi, n + 1, dtype=np.float64)
    return np.ascontiguousarray(0.5 * (edges[:-1] + edges[1:]), dtype=np.float64)


def _extract_cmap_lut_u8(cmap: Any) -> np.ndarray:
    resolved_cmap = _resolve_cmap(cmap)
    rgba = resolved_cmap(np.linspace(0.0, 1.0, _DEFAULT_LUT_SIZE, dtype=np.float64))
    return np.ascontiguousarray(np.round(np.clip(rgba, 0.0, 1.0) * 255.0), dtype=np.uint8)


def _resolve_scalar_clim(
    scalar: np.ndarray | None,
    norm: Any,
    vmin: float | None,
    vmax: float | None,
) -> tuple[float, float]:
    if scalar is None:
        return 0.0, 1.0
    if norm is not None:
        n_min = getattr(norm, "vmin", None)
        n_max = getattr(norm, "vmax", None)
        if n_min is not None and n_max is not None and np.isfinite(n_min) and np.isfinite(n_max):
            return float(n_min), float(n_max)
    lo = vmin
    hi = vmax
    if lo is None or hi is None:
        finite = scalar[np.isfinite(scalar)]
        if finite.size == 0:
            return 0.0, 1.0
        if lo is None:
            lo = float(np.min(finite))
        if hi is None:
            hi = float(np.max(finite))
    if hi < lo:
        hi = lo
    return float(lo), float(hi)


def _blend_from_plotset(plotset: LicPlotSet) -> np.ndarray:
    sm = plotset._scalar_mappable
    if plotset.grayscale or plotset.scalar_field is None:
        return _rs_blend_lic_rgba(
            plotset.lic_field,
            0.0,
            1.0,
            scalar=None,
            lut=None,
            alpha=plotset._alpha_value,
            contrast_low_pct=plotset.contrast[0],
            contrast_high_pct=plotset.contrast[1],
            blend_mode=plotset.blend_mode,
            blend_strength=plotset.blend_strength,
        )
    scalar = plotset.scalar_field
    norm = sm.norm
    vmin_raw, vmax_raw = sm.get_clim()
    vmin, vmax = _resolve_scalar_clim(scalar, norm, vmin_raw, vmax_raw)
    lut = _extract_cmap_lut_u8(sm.cmap)
    if norm is not None and type(norm) is not mcolors.Normalize:
        normed = norm(scalar)
        if np.ma.isMaskedArray(normed):
            mapped = np.ma.filled(normed.astype(np.float64), np.nan)
        else:
            mapped = np.asarray(normed, dtype=np.float64)
        if isinstance(norm, mcolors.BoundaryNorm):
            denom = max(1, int(norm.Ncmap) - 1)
            mapped = np.where(
                np.isfinite(mapped),
                np.clip(mapped, 0.0, float(denom)) / float(denom),
                np.nan,
            )
        return _rs_blend_lic_rgba(
            plotset.lic_field,
            0.0,
            1.0,
            scalar=np.ascontiguousarray(mapped, dtype=np.float64),
            lut=lut,
            alpha=plotset._alpha_value,
            contrast_low_pct=plotset.contrast[0],
            contrast_high_pct=plotset.contrast[1],
            blend_mode=plotset.blend_mode,
            blend_strength=plotset.blend_strength,
        )
    return _rs_blend_lic_rgba(
        plotset.lic_field,
        vmin,
        vmax,
        scalar=scalar,
        lut=lut,
        alpha=plotset._alpha_value,
        contrast_low_pct=plotset.contrast[0],
        contrast_high_pct=plotset.contrast[1],
        blend_mode=plotset.blend_mode,
        blend_strength=plotset.blend_strength,
    )


def _prepare_lic_fields(
    x: Any,
    y: Any,
    u: Any,
    v: Any,
    scalar: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, bool]:
    is_bool_scalar = _is_bool_like(scalar)
    grayscale = is_bool_scalar and not bool(scalar)
    if is_bool_scalar and bool(scalar):
        raise ValueError("scalar must be None, False, or a 2D array matching u and v")
    scalar_in = None if (scalar is None or is_bool_scalar) else scalar

    u, v, scalar_in = _align_dataarray_fields(x, y, u, v, scalar_in)
    x_norm, y_norm, u_norm, v_norm, scalar_norm, _ = _normalize_regular_grid_orientation(
        x, y, u, v, color=scalar_in
    )
    x_axis, y_axis = _extract_meshgrid_axes(x_norm, y_norm)
    x_coords = np.ascontiguousarray(_filled_float_array(x_axis), dtype=np.float64)
    y_coords = np.ascontiguousarray(_filled_float_array(y_axis), dtype=np.float64)
    u_arr = np.ascontiguousarray(_filled_float_array(u_norm), dtype=np.float64)
    v_arr = np.ascontiguousarray(_filled_float_array(v_norm), dtype=np.float64)
    if x_coords.ndim != 1 or y_coords.ndim != 1 or x_coords.size < 2 or y_coords.size < 2:
        raise ValueError("x and y must be 1D coordinate arrays with length >= 2")
    if u_arr.shape != (y_coords.size, x_coords.size) or v_arr.shape != u_arr.shape:
        raise ValueError(
            f"u and v must have shape {(y_coords.size, x_coords.size)}, got {u_arr.shape} and {v_arr.shape}"
        )
    sc_arr: np.ndarray | None = None
    if scalar_norm is not None:
        sc_arr = np.ascontiguousarray(_filled_float_array(scalar_norm), dtype=np.float64)
        if sc_arr.shape != u_arr.shape:
            raise ValueError(f"scalar must have shape {u_arr.shape}, got {sc_arr.shape}")
    return x_coords, y_coords, u_arr, v_arr, sc_arr, grayscale


def _resolve_lic_extent(
    axes: Any,
    x_coords: np.ndarray,
    y_coords: np.ndarray,
    *,
    has_closed_cyclic: bool,
    cyclic_x: bool,
    period_x: float,
    initial_setup: bool,
) -> tuple[float, float, float, float]:
    if initial_setup and not hasattr(axes, "projection"):
        x_max = (
            float(x_coords[-1])
            if has_closed_cyclic
            else (
                float(x_coords[0]) + float(period_x)
                if cyclic_x and x_coords.size >= 2
                else float(x_coords[-1])
            )
        )
        _apply_initial_cartesian_bounds(
            axes, float(x_coords[0]), float(y_coords[0]), x_max, float(y_coords[-1])
        )
    x0, x1 = (float(val) for val in axes.get_xlim())
    y0, y1 = (float(val) for val in axes.get_ylim())
    return (x0, y0, x1, y1)


def _render_lic(
    axes: Any,
    x_coords: np.ndarray,
    y_coords: np.ndarray,
    u_arr: np.ndarray,
    v_arr: np.ndarray,
    scalar_arr: np.ndarray | None,
    *,
    grayscale: bool,
    cmap: Any,
    norm: Any,
    vmin: float | None,
    vmax: float | None,
    transform: Any,
    kernel_length: int,
    step_px: float,
    contrast: tuple[float, float],
    blend_mode: str,
    blend_strength: float,
    interpolation: str,
    map_direction: bool,
    cyclic_x: bool,
    period_x: float | None,
    resolution: int | tuple[int, int] | None,
    oversample: float,
    seed: int,
    alpha: float,
    zorder: float,
    stagnation_eps: float | None,
    pole_cos_floor: float | None,
    jacobian_det_eps: float | None,
    dynamic: bool,
    existing_result: LicPlotSet | None = None,
) -> LicPlotSet:
    if not hasattr(axes, "transData") or not hasattr(axes, "add_image"):
        raise TypeError("Target axes must be a Matplotlib Axes or Cartopy GeoAxes")
    if hasattr(axes, "apply_aspect"):
        axes.apply_aspect()

    has_closed_cyclic, resolved_period = _resolve_cyclic_x_axis(x_coords, cyclic_x)
    eff_period = float(period_x) if (cyclic_x and period_x is not None) else float(resolved_period)
    is_geo = hasattr(axes, "projection")
    proj_spec = _extract_projection_spec(axes)
    if is_geo and _is_cartopy_crs_like(axes.projection):
        img_transform = axes.projection._as_mpl_transform(axes)
    else:
        img_transform = axes.transData

    extent = _resolve_lic_extent(
        axes,
        x_coords,
        y_coords,
        has_closed_cyclic=has_closed_cyclic,
        cyclic_x=cyclic_x,
        period_x=eff_period,
        initial_setup=(existing_result is None),
    )
    width, height = _resolve_axes_raster_shape(axes, resolution=resolution, oversample=oversample)

    common_kw: dict[str, Any] = dict(
        scalar=scalar_arr,
        kernel_length=kernel_length,
        step_px=step_px,
        stagnation_eps=stagnation_eps,
        contrast_low_pct=contrast[0],
        contrast_high_pct=contrast[1],
        blend_mode=blend_mode,
        blend_strength=blend_strength,
        seed=seed,
        interpolation=interpolation,
        cyclic_x=bool(cyclic_x),
        period_x=eff_period,
        map_direction=bool(map_direction),
        pole_cos_floor=pole_cos_floor,
        jacobian_det_eps=jacobian_det_eps,
    )

    if is_geo:
        if transform is not None and not _is_cartopy_crs_like(transform):
            raise TypeError("transform must be a Cartopy CRS when plotting on GeoAxes")
        is_plate_carree_src = transform is None or type(transform).__name__ == "PlateCarree"
        if not is_plate_carree_src:
            raise NotImplementedError(
                "lic_plot on GeoAxes currently requires geographic PlateCarree source coordinates"
            )
        is_default_plate_carree = transform is None or (
            float(getattr(transform, "proj4_params", {}).get("lon_0", 0.0)) == 0.0
        )
        if proj_spec is not None and is_default_plate_carree:
            proj_name, proj_params, proj_label = proj_spec
            lic_field, sampled_scalar = _rs_compute_lic_projected(
                x_coords,
                y_coords,
                u_arr,
                v_arr,
                width,
                height,
                extent=extent,
                proj_name=proj_name,
                proj_params=proj_params,
                **common_kw,
            )
            uses_builtin = True
        else:
            proj_label = type(axes.projection).__name__
            lon_grid, lat_grid = _compute_lonlat_grid_cartopy(
                axes,
                extent,
                width,
                height,
                target_crs=(None if is_default_plate_carree else transform),
            )
            lic_field, sampled_scalar = _rs_compute_lic_projected(
                x_coords,
                y_coords,
                u_arr,
                v_arr,
                width,
                height,
                lon_grid=lon_grid,
                lat_grid=lat_grid,
                **common_kw,
            )
            uses_builtin = False
    else:
        if transform is not None and transform is not axes.transData:
            raise NotImplementedError("lic_plot on Cartesian Axes does not yet support a custom transform")
        xscale = str(axes.get_xscale()).lower() if hasattr(axes, "get_xscale") else "linear"
        yscale = str(axes.get_yscale()).lower() if hasattr(axes, "get_yscale") else "linear"
        x_px = _build_pixel_axis_coords(extent[0], extent[2], width, xscale, getattr(axes, "xaxis", None))
        y_px = _build_pixel_axis_coords(extent[1], extent[3], height, yscale, getattr(axes, "yaxis", None))
        lic_field, sampled_scalar = _rs_compute_lic_rectilinear(
            x_coords,
            y_coords,
            u_arr,
            v_arr,
            x_px,
            y_px,
            **common_kw,
        )
        uses_builtin = True
        proj_label = "cartesian"

    eff_scalar = None if grayscale else sampled_scalar
    resolved_cmap = _resolve_cmap(cmap)
    if norm is not None:
        resolved_norm = norm
    else:
        cmin, cmax = _resolve_scalar_clim(eff_scalar, None, vmin, vmax)
        resolved_norm = mcolors.Normalize(vmin=cmin, vmax=cmax)
    sm = mcm.ScalarMappable(norm=resolved_norm, cmap=resolved_cmap)
    sm.set_array(eff_scalar if eff_scalar is not None else lic_field)
    if norm is None:
        sm.autoscale_None()

    mpl_extent = (extent[0], extent[2], extent[1], extent[3])
    if existing_result is not None:
        existing_result.lic_field = lic_field
        existing_result.scalar_field = eff_scalar
        existing_result.resolution = (width, height)
        existing_result._scalar_mappable.set_array(eff_scalar if eff_scalar is not None else lic_field)
        rgba = _blend_from_plotset(existing_result)
        existing_result.image.set_data(rgba)
        existing_result.image.set_extent(mpl_extent)
        return existing_result

    img = _DynamicAxesImage(
        axes,
        interpolation="nearest",
        origin="lower",
        extent=mpl_extent,
        transform=img_transform,
        zorder=zorder,
    )
    result = LicPlotSet(
        axes,
        img,
        scalar_mappable=sm,
        lic_field=lic_field,
        scalar_field=eff_scalar,
        grayscale=grayscale,
        blend_mode=blend_mode,
        blend_strength=blend_strength,
        contrast=contrast,
        alpha=alpha,
        resolution=(width, height),
        uses_builtin_projection=uses_builtin,
        projection_name=proj_label,
        reblend_fn=_blend_from_plotset,
    )
    img.set_data(_blend_from_plotset(result))
    axes.add_image(img)
    if is_geo and getattr(axes, "patch", None) is not None:
        img.set_clip_on(True)
        img.set_clip_path(axes.patch)

    if dynamic:
        rebuild = partial(
            _render_lic,
            axes,
            x_coords,
            y_coords,
            u_arr,
            v_arr,
            scalar_arr,
            grayscale=grayscale,
            cmap=resolved_cmap,
            norm=resolved_norm,
            vmin=vmin,
            vmax=vmax,
            transform=transform,
            kernel_length=kernel_length,
            step_px=step_px,
            contrast=contrast,
            blend_mode=blend_mode,
            blend_strength=blend_strength,
            interpolation=interpolation,
            map_direction=map_direction,
            cyclic_x=cyclic_x,
            period_x=period_x,
            resolution=resolution,
            oversample=oversample,
            seed=seed,
            alpha=alpha,
            zorder=zorder,
            stagnation_eps=stagnation_eps,
            pole_cos_floor=pole_cos_floor,
            jacobian_det_eps=jacobian_det_eps,
            dynamic=False,
        )
        geom = _DynamicGeometry(result, axes.transData, rebuild, pass_renderer=False)
        img.geometry = geom
        result._geometry = geom

    return result


def _lic_plot_impl(
    axes: Any,
    x: Any,
    y: Any,
    u: Any,
    v: Any,
    *,
    scalar: Any = None,
    cmap: Any = "viridis",
    norm: Any = None,
    vmin: float | None = None,
    vmax: float | None = None,
    transform: Any = None,
    kernel_length: int = 31,
    step_px: float = 0.85,
    contrast: tuple[float, float] = (2.0, 98.0),
    blend_mode: str = "luminance",
    blend_strength: float = 0.72,
    interpolation: str = "bessel",
    map_direction: bool = True,
    cyclic: bool = False,
    period_x: float | None = None,
    resolution: int | tuple[int, int] | None = None,
    oversample: float = 1.0,
    seed: int = 0,
    alpha: float = 1.0,
    zorder: float = 1.0,
    stagnation_eps: float | None = None,
    pole_cos_floor: float | None = None,
    jacobian_det_eps: float | None = None,
    dynamic: bool = True,
) -> LicPlotSet:
    kl = _validate_int_bound(kernel_length, "kernel_length", min_value=3)
    step_val = _float_no_bool(step_px, "step_px")
    if step_val <= 0.0:
        raise ValueError("step_px must be > 0")
    contrast_pair = _validate_contrast(contrast)
    mode = _normalize_choice(blend_mode, "blend_mode", _SUPPORTED_BLEND_MODES)
    interp = "linear" if str(interpolation).strip().lower() == "bilinear" else interpolation
    interp = _normalize_choice(interp, "interpolation", _SUPPORTED_INTERPOLATIONS)
    strength = _float_no_bool(blend_strength, "blend_strength")
    if not (0.0 <= strength <= 1.0):
        raise ValueError("blend_strength must be in [0, 1]")
    seed_val = _validate_int_bound(seed, "seed", min_value=0)
    alpha_val = _normalize_artist_alpha(alpha)
    eff_alpha = 1.0 if alpha_val is None else alpha_val
    zorder_val = _resolve_zorder(zorder)
    vmin_val, vmax_val = _validate_vmin_vmax(vmin, vmax)
    eff_period_arg = None if period_x is None else _float_no_bool(period_x, "period_x")

    x_coords, y_coords, u_arr, v_arr, scalar_arr, grayscale = _prepare_lic_fields(x, y, u, v, scalar)

    if transform is not None and (
        isinstance(transform, (bool, np.bool_, int, float, np.number, str, bytes))
        or (not _is_cartopy_crs_like(transform) and not hasattr(transform, "transform"))
    ):
        raise TypeError("transform must be a Matplotlib Transform or Cartopy CRS")

    if hasattr(axes, "transData") and hasattr(axes, "add_image"):
        _warn_if_assumed_plate_carree_transform(
            axes,
            transform,
            func_name="lic_plot",
            stacklevel=4,
        )

    return _render_lic(
        axes,
        x_coords,
        y_coords,
        u_arr,
        v_arr,
        scalar_arr,
        grayscale=grayscale,
        cmap=cmap,
        norm=norm,
        vmin=vmin_val,
        vmax=vmax_val,
        transform=transform,
        kernel_length=kl,
        step_px=step_val,
        contrast=contrast_pair,
        blend_mode=mode,
        blend_strength=strength,
        interpolation=interp,
        map_direction=bool(map_direction),
        cyclic_x=bool(cyclic),
        period_x=eff_period_arg,
        resolution=resolution,
        oversample=oversample,
        seed=seed_val,
        alpha=eff_alpha,
        zorder=zorder_val,
        stagnation_eps=stagnation_eps,
        pole_cos_floor=pole_cos_floor,
        jacobian_det_eps=jacobian_det_eps,
        dynamic=bool(dynamic),
    )
