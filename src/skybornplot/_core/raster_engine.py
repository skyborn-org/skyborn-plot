"""Screen-space inverse-projection rasterization engine for high-resolution geographic grids."""

from __future__ import annotations

from collections.abc import Mapping
from functools import partial
from typing import Any

import matplotlib.colors as mcolors
import numpy as np

from .._adapters.geo_grid import (
    _coerce_healpix_inputs,
    _coerce_rectilinear_inputs,
    _coerce_reduced_gg_inputs,
    _compute_lonlat_grid_cartopy,
    _detect_geo_grid_kind,
    _extract_projection_spec,
)
from .._artists.dynamic import _DynamicGeometry
from .._artists.image_artists import _DynamicAxesImage, _resolve_axes_raster_shape
from .._plot_rs.raster import (
    build_cell_edge_rgba as _rs_build_cell_edge_rgba,
)
from .._plot_rs.raster import (
    rasterize_healpix as _rs_rasterize_healpix,
)
from .._plot_rs.raster import (
    rasterize_rectilinear as _rs_rasterize_rectilinear,
)
from .._plot_rs.raster import (
    rasterize_reduced_gg as _rs_rasterize_reduced_gg,
)
from .._shared.axes import _is_cartopy_crs_like
from .._shared.coords import _is_geographic_crs, _warn_if_assumed_plate_carree_transform
from .._shared.style import _is_bool_like, _normalize_artist_alpha
from .result import ProjectedRasterPlotSet


def _resolve_zorder(zorder: Any) -> float:
    if _is_bool_like(zorder):
        raise ValueError("zorder must be a finite number, not bool")
    val = float(zorder)
    if not np.isfinite(val):
        raise ValueError("zorder must be a finite number")
    return val


def _apply_initial_cartesian_bounds(
    axes: Any,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
) -> None:
    """Set uncustomized Cartesian x/y limits directly from domain bounds."""
    if hasattr(axes, "projection"):
        return
    xmin, xmax = min(float(x0), float(x1)), max(float(x0), float(x1))
    ymin, ymax = min(float(y0), float(y1)), max(float(y0), float(y1))
    if getattr(axes, "get_autoscalex_on", lambda: False)():
        if getattr(axes, "xaxis_inverted", lambda: False)():
            axes.set_xlim(xmax, xmin)
        else:
            axes.set_xlim(xmin, xmax)
    if getattr(axes, "get_autoscaley_on", lambda: False)():
        if getattr(axes, "yaxis_inverted", lambda: False)():
            axes.set_ylim(ymax, ymin)
        else:
            axes.set_ylim(ymin, ymax)


def _initial_cartesian_bounds(
    grid_kind: str,
    lon: np.ndarray | None = None,
    lat: np.ndarray | None = None,
    lon_first_deg: float = 0.0,
    lon_span_deg: float = 360.0,
) -> tuple[float, float, float, float]:
    if grid_kind == "rectilinear" and lon is not None and lat is not None:
        return (
            float(np.min(lon)),
            float(np.min(lat)),
            float(np.max(lon)),
            float(np.max(lat)),
        )
    if grid_kind == "reduced_gg" and lon_span_deg < 359.0:
        return (lon_first_deg, -90.0, lon_first_deg + lon_span_deg, 90.0)
    return (-180.0, -90.0, 180.0, 90.0)


def _resolve_extent(
    axes: Any,
    grid_kind: str,
    *,
    lon: np.ndarray | None = None,
    lat: np.ndarray | None = None,
    lon_first_deg: float = 0.0,
    lon_span_deg: float = 360.0,
    initial_setup: bool = False,
) -> tuple[float, float, float, float]:
    if initial_setup and not hasattr(axes, "projection"):
        x0, y0, x1, y1 = _initial_cartesian_bounds(
            grid_kind, lon, lat, lon_first_deg=lon_first_deg, lon_span_deg=lon_span_deg
        )
        _apply_initial_cartesian_bounds(axes, x0, y0, x1, y1)
    x0, x1 = (float(v) for v in axes.get_xlim())
    y0, y1 = (float(v) for v in axes.get_ylim())
    return (x0, y0, x1, y1)


def _parse_edge_color_rgba(edge_color: Any, edge_alpha: float) -> tuple[int, int, int, int]:
    rgba = mcolors.to_rgba(edge_color, alpha=edge_alpha)
    return (
        int(round(rgba[0] * 255.0)),
        int(round(rgba[1] * 255.0)),
        int(round(rgba[2] * 255.0)),
        int(round(rgba[3] * 255.0)),
    )


def _validate_vmin_vmax(vmin: Any, vmax: Any) -> tuple[float | None, float | None]:
    for val, name in ((vmin, "vmin"), (vmax, "vmax")):
        if val is not None:
            if _is_bool_like(val):
                raise ValueError(f"{name} must be numeric, not bool")
            fval = float(val)
            if not np.isfinite(fval):
                raise ValueError(f"{name} must be finite")
    out_min = None if vmin is None else float(vmin)
    out_max = None if vmax is None else float(vmax)
    if out_min is not None and out_max is not None and out_max < out_min:
        raise ValueError("vmax must be >= vmin")
    return out_min, out_max


def _validate_sampling(sampling: str) -> str:
    mode = str(sampling).strip().lower()
    if mode not in {"nearest", "bilinear"}:
        raise ValueError(f"Unsupported sampling {sampling!r}; expected 'nearest' or 'bilinear'")
    return mode


def _validate_raster_transform(axes: Any, transform: Any, *, grid_kind: str) -> bool:
    """Validate *transform* for *axes* and return whether the default PlateCarree fast path applies."""
    if transform is not None and (
        isinstance(transform, (bool, np.bool_, int, float, np.number, str, bytes))
        or (not _is_cartopy_crs_like(transform) and not hasattr(transform, "transform"))
    ):
        raise TypeError("transform must be a Matplotlib Transform or Cartopy CRS")

    is_geo = getattr(axes, "projection", None) is not None
    if is_geo:
        if transform is None:
            return True
        if not _is_cartopy_crs_like(transform):
            raise TypeError("transform must be a Cartopy CRS when plotting on GeoAxes")
        is_plate_carree_src = type(transform).__name__ == "PlateCarree"
        if grid_kind in {"reduced_gg", "healpix"} and not is_plate_carree_src:
            raise ValueError(
                f"{grid_kind} rasterization only supports geographic PlateCarree transforms, "
                f"got {type(transform).__name__}"
            )
        params = getattr(transform, "proj4_params", None)
        if not (is_plate_carree_src and isinstance(params, Mapping)):
            return False
        return float(params.get("lon_0", 0.0)) == 0.0 and float(params.get("pm", 0.0)) == 0.0

    if transform is None or transform is axes.transData:
        return True
    if _is_cartopy_crs_like(transform):
        raise ValueError("Cartopy CRS transform requires a Cartopy GeoAxes, not a Cartesian Axes")
    raise NotImplementedError(
        "Raster plotting on Cartesian Axes only supports transform=None or transform=ax.transData"
    )


def _render_projected_raster(
    axes: Any,
    *,
    grid_kind: str,
    raster_fn: Any,
    init_bounds_args: tuple[Any, ...],
    sampling: str,
    cmap: Any,
    norm: Any,
    vmin: float | None,
    vmax: float | None,
    alpha: float | None,
    zorder: float,
    resolution: int | tuple[int, int] | None,
    oversample: float,
    show_edges: bool,
    edge_rgba: tuple[int, int, int, int],
    dynamic: bool,
    transform: Any = None,
    existing_result: ProjectedRasterPlotSet | None = None,
) -> ProjectedRasterPlotSet:
    if not hasattr(axes, "transData") or not hasattr(axes, "add_image"):
        raise TypeError("Target axes must be a Matplotlib Axes or Cartopy GeoAxes")
    if hasattr(axes, "apply_aspect"):
        axes.apply_aspect()

    is_default_plate_carree = _validate_raster_transform(axes, transform, grid_kind=grid_kind)
    proj_spec = _extract_projection_spec(axes)
    is_geo = getattr(axes, "projection", None) is not None
    if is_geo and _is_cartopy_crs_like(axes.projection):
        img_transform = axes.projection._as_mpl_transform(axes)
    else:
        img_transform = axes.transData

    extent = _resolve_extent(
        axes,
        grid_kind,
        lon=init_bounds_args[0],
        lat=init_bounds_args[1],
        lon_first_deg=init_bounds_args[2],
        lon_span_deg=init_bounds_args[3],
        initial_setup=(existing_result is None),
    )
    width, height = _resolve_axes_raster_shape(axes, resolution=resolution, oversample=oversample)

    use_builtin = proj_spec is not None and is_default_plate_carree
    if use_builtin and proj_spec is not None:
        proj_name, proj_params, proj_label = proj_spec
        values_2d, cell_ids_2d = raster_fn(
            width,
            height,
            extent=extent,
            proj_name=proj_name,
            proj_params=proj_params,
            lon_grid=None,
            lat_grid=None,
            return_cell_ids=show_edges,
        )
    else:
        proj_label = type(axes.projection).__name__
        lon_grid, lat_grid = _compute_lonlat_grid_cartopy(
            axes,
            extent,
            width,
            height,
            target_crs=(None if is_default_plate_carree else transform),
        )
        values_2d, cell_ids_2d = raster_fn(
            width,
            height,
            extent=None,
            proj_name=None,
            proj_params=None,
            lon_grid=lon_grid,
            lat_grid=lat_grid,
            return_cell_ids=show_edges,
        )

    edge_rgba_img = None
    if show_edges and cell_ids_2d is not None:
        edge_rgba_img = _rs_build_cell_edge_rgba(cell_ids_2d, width, height, edge_rgba=edge_rgba)

    mpl_extent = (extent[0], extent[2], extent[1], extent[3])
    if existing_result is not None:
        existing_result.image.set_data(values_2d)
        existing_result.image.set_extent(mpl_extent)
        existing_result.resolution = (width, height)
        if existing_result.edge_image is not None and edge_rgba_img is not None:
            existing_result.edge_image.set_data(edge_rgba_img)
            existing_result.edge_image.set_extent(mpl_extent)
        return existing_result

    img = _DynamicAxesImage(
        axes,
        cmap=cmap,
        norm=norm,
        alpha=alpha,
        interpolation="nearest",
        origin="lower",
        extent=mpl_extent,
        transform=img_transform,
        zorder=zorder,
    )
    img.set_data(values_2d)
    if norm is None and (vmin is not None or vmax is not None):
        img.set_clim(vmin, vmax)
    if norm is not None or vmin is None or vmax is None:
        img.autoscale_None()
    axes.add_image(img)
    if is_geo and getattr(axes, "patch", None) is not None:
        img.set_clip_on(True)
        img.set_clip_path(axes.patch)

    edge_artist = None
    if edge_rgba_img is not None:
        edge_artist = _DynamicAxesImage(
            axes,
            interpolation="nearest",
            origin="lower",
            extent=mpl_extent,
            transform=img_transform,
            zorder=float(zorder) + 0.01,
        )
        edge_artist.set_data(edge_rgba_img)
        axes.add_image(edge_artist)
        if is_geo and getattr(axes, "patch", None) is not None:
            edge_artist.set_clip_on(True)
            edge_artist.set_clip_path(axes.patch)

    result = ProjectedRasterPlotSet(
        axes,
        img,
        grid_kind=grid_kind,
        sampling=sampling,
        resolution=(width, height),
        uses_builtin_projection=use_builtin,
        projection_name=proj_label,
        edge_image=edge_artist,
    )

    if dynamic:
        rebuild = partial(
            _render_projected_raster,
            axes,
            grid_kind=grid_kind,
            raster_fn=raster_fn,
            init_bounds_args=init_bounds_args,
            sampling=sampling,
            cmap=cmap,
            norm=norm,
            vmin=vmin,
            vmax=vmax,
            alpha=alpha,
            zorder=zorder,
            resolution=resolution,
            oversample=oversample,
            show_edges=show_edges,
            edge_rgba=edge_rgba,
            dynamic=False,
            transform=transform,
        )
        geom = _DynamicGeometry(result, axes.transData, rebuild, pass_renderer=False)
        img.geometry = geom
        if edge_artist is not None:
            edge_artist.geometry = geom
        result._geometry = geom

    return result


def _raster_pcolormesh_impl(
    axes: Any,
    lon: Any,
    lat: Any,
    data: Any,
    *,
    cmap: Any = "viridis",
    norm: Any = None,
    vmin: float | None = None,
    vmax: float | None = None,
    sampling: str = "nearest",
    cyclic: bool | None = None,
    period_x: float = 360.0,
    resolution: int | tuple[int, int] | None = None,
    oversample: float = 1.0,
    alpha: float | None = None,
    zorder: float = 1.0,
    dynamic: bool = True,
    transform: Any = None,
    _caller_name: str = "raster_pcolormesh",
    _warn_stacklevel: int = 4,
) -> ProjectedRasterPlotSet:
    sampling_mode = _validate_sampling(sampling)
    alpha_val = _normalize_artist_alpha(alpha)
    zorder_val = _resolve_zorder(zorder)
    vmin_val, vmax_val = _validate_vmin_vmax(vmin, vmax)
    if _is_bool_like(period_x):
        raise ValueError("period_x must be positive finite float, not bool")
    period_val = float(period_x)
    lon_arr, lat_arr, vals_2d = _coerce_rectilinear_inputs(data, lon=lon, lat=lat)

    if hasattr(axes, "transData") and hasattr(axes, "add_image"):
        _warn_if_assumed_plate_carree_transform(
            axes,
            transform,
            func_name=_caller_name,
            stacklevel=_warn_stacklevel,
        )

    is_geo = getattr(axes, "projection", None) is not None
    if cyclic is None:
        cyclic_x = _is_geographic_crs(transform) if (is_geo and _is_cartopy_crs_like(transform)) else True
    else:
        cyclic_x = bool(cyclic)

    def _run(width, height, *, extent, proj_name, proj_params, lon_grid, lat_grid, return_cell_ids):
        return _rs_rasterize_rectilinear(
            lon_arr,
            lat_arr,
            vals_2d,
            width,
            height,
            extent=extent,
            proj_name=proj_name,
            proj_params=proj_params,
            lon_grid=lon_grid,
            lat_grid=lat_grid,
            sampling=sampling_mode,
            cyclic_x=cyclic_x,
            period_x=period_val,
            return_cell_ids=return_cell_ids,
        )

    return _render_projected_raster(
        axes,
        grid_kind="rectilinear",
        raster_fn=_run,
        init_bounds_args=(lon_arr, lat_arr, 0.0, 360.0),
        sampling=sampling_mode,
        cmap=cmap,
        norm=norm,
        vmin=vmin_val,
        vmax=vmax_val,
        alpha=alpha_val,
        zorder=zorder_val,
        resolution=resolution,
        oversample=oversample,
        show_edges=False,
        edge_rgba=(0, 0, 0, 0),
        dynamic=bool(dynamic),
        transform=transform,
    )


def _reduced_gg_plot_impl(
    axes: Any,
    values: Any,
    *,
    pl: Any = None,
    latitudes: Any = None,
    grid_spec: Any = None,
    lon_first_deg: float | None = None,
    lon_span_deg: float | None = None,
    cmap: Any = "viridis",
    norm: Any = None,
    vmin: float | None = None,
    vmax: float | None = None,
    sampling: str = "nearest",
    resolution: int | tuple[int, int] | None = None,
    oversample: float = 1.0,
    alpha: float | None = None,
    zorder: float = 1.0,
    dynamic: bool = True,
    transform: Any = None,
) -> ProjectedRasterPlotSet:
    sampling_mode = _validate_sampling(sampling)
    alpha_val = _normalize_artist_alpha(alpha)
    zorder_val = _resolve_zorder(zorder)
    vmin_val, vmax_val = _validate_vmin_vmax(vmin, vmax)
    vals_1d, pl_arr, lat_arr, lon_first, lon_span = _coerce_reduced_gg_inputs(
        values,
        pl=pl,
        latitudes=latitudes,
        grid_spec=grid_spec,
        lon_first_deg=lon_first_deg,
        lon_span_deg=lon_span_deg,
    )

    def _run(width, height, *, extent, proj_name, proj_params, lon_grid, lat_grid, return_cell_ids):
        return _rs_rasterize_reduced_gg(
            vals_1d,
            pl_arr,
            lat_arr,
            width,
            height,
            lon_first_deg=lon_first,
            lon_span_deg=lon_span,
            extent=extent,
            proj_name=proj_name,
            proj_params=proj_params,
            lon_grid=lon_grid,
            lat_grid=lat_grid,
            sampling=sampling_mode,
            return_cell_ids=return_cell_ids,
        )

    return _render_projected_raster(
        axes,
        grid_kind="reduced_gg",
        raster_fn=_run,
        init_bounds_args=(None, None, lon_first, lon_span),
        sampling=sampling_mode,
        cmap=cmap,
        norm=norm,
        vmin=vmin_val,
        vmax=vmax_val,
        alpha=alpha_val,
        zorder=zorder_val,
        resolution=resolution,
        oversample=oversample,
        show_edges=False,
        edge_rgba=(0, 0, 0, 0),
        dynamic=bool(dynamic),
        transform=transform,
    )


def _healpix_plot_impl(
    axes: Any,
    values: Any,
    *,
    nside: int | None = None,
    ordering: str | None = None,
    grid_spec: Any = None,
    cmap: Any = "viridis",
    norm: Any = None,
    vmin: float | None = None,
    vmax: float | None = None,
    show_edges: bool = False,
    edge_color: Any = "#222222",
    edge_alpha: float = 0.55,
    resolution: int | tuple[int, int] | None = None,
    oversample: float = 1.0,
    alpha: float | None = None,
    zorder: float = 1.0,
    dynamic: bool = True,
    transform: Any = None,
) -> ProjectedRasterPlotSet:
    alpha_val = _normalize_artist_alpha(alpha)
    zorder_val = _resolve_zorder(zorder)
    edge_alpha_val = _normalize_artist_alpha(edge_alpha)
    edge_rgba = _parse_edge_color_rgba(edge_color, 0.55 if edge_alpha_val is None else edge_alpha_val)
    vmin_val, vmax_val = _validate_vmin_vmax(vmin, vmax)
    vals_1d, nside_val, ord_str = _coerce_healpix_inputs(
        values, nside=nside, ordering=ordering, grid_spec=grid_spec
    )

    def _run(width, height, *, extent, proj_name, proj_params, lon_grid, lat_grid, return_cell_ids):
        return _rs_rasterize_healpix(
            vals_1d,
            nside_val,
            ord_str,
            width,
            height,
            extent=extent,
            proj_name=proj_name,
            proj_params=proj_params,
            lon_grid=lon_grid,
            lat_grid=lat_grid,
            return_cell_ids=return_cell_ids,
        )

    return _render_projected_raster(
        axes,
        grid_kind="healpix",
        raster_fn=_run,
        init_bounds_args=(None, None, 0.0, 360.0),
        sampling="nearest",
        cmap=cmap,
        norm=norm,
        vmin=vmin_val,
        vmax=vmax_val,
        alpha=alpha_val,
        zorder=zorder_val,
        resolution=resolution,
        oversample=oversample,
        show_edges=bool(show_edges),
        edge_rgba=edge_rgba,
        dynamic=bool(dynamic),
        transform=transform,
    )


def _geo_raster_impl(
    axes: Any,
    data: Any,
    *,
    lon: Any = None,
    lat: Any = None,
    pl: Any = None,
    latitudes: Any = None,
    nside: int | None = None,
    ordering: str | None = None,
    grid_spec: Any = None,
    sampling: str = "nearest",
    transform: Any = None,
    **kwargs: Any,
) -> ProjectedRasterPlotSet:
    kind = _detect_geo_grid_kind(
        data,
        lon=lon,
        lat=lat,
        pl=pl,
        nside=nside,
        grid_spec=grid_spec,
    )
    if kind == "rectilinear":
        return _raster_pcolormesh_impl(
            axes,
            lon,
            lat,
            data,
            sampling=sampling,
            transform=transform,
            _caller_name="geo_raster",
            _warn_stacklevel=5,
            **kwargs,
        )
    if kind == "reduced_gg":
        return _reduced_gg_plot_impl(
            axes,
            data,
            pl=pl,
            latitudes=latitudes,
            grid_spec=grid_spec,
            sampling=sampling,
            transform=transform,
            **kwargs,
        )
    if _validate_sampling(sampling) != "nearest":
        raise ValueError("HEALPix rasterization only supports sampling='nearest'")
    return _healpix_plot_impl(
        axes,
        data,
        nside=nside,
        ordering=ordering,
        grid_spec=grid_spec,
        transform=transform,
        **kwargs,
    )
