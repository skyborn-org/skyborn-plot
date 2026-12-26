"""Public screen-space inverse-projection rasterization APIs for Skyborn plots."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import matplotlib.pyplot as plt

from ._core import raster_engine as _raster_engine
from ._core.result import ProjectedRasterPlotSet
from ._shared.axes import _looks_like_axes

__all__ = [
    "ProjectedRasterPlotSet",
    "geo_raster",
    "healpix_plot",
    "raster_pcolormesh",
    "reduced_gg_plot",
]


def _resolve_axes_and_args(
    args: tuple[Any, ...], ax: Any, *, name: str, min_rest: int, max_rest: int
) -> tuple[Any, tuple[Any, ...]]:
    axes = ax
    rest = args
    if args and _looks_like_axes(args[0]):
        if axes is not None:
            raise TypeError(f"{name}() received axes both positionally and via ax=")
        axes = args[0]
        rest = args[1:]
    if len(rest) < min_rest or len(rest) > max_rest:
        raise TypeError(
            f"{name}() expects {min_rest}..={max_rest} positional data arguments after optional ax, "
            f"got {len(rest)}"
        )
    if axes is None:
        axes = plt.gca()
    return axes, rest


def raster_pcolormesh(
    *args: Any,
    ax: Any = None,
    cmap: Any = "viridis",
    norm: Any = None,
    vmin: float | None = None,
    vmax: float | None = None,
    sampling: str = "nearest",
    cyclic: bool = True,
    period_x: float = 360.0,
    resolution: int | tuple[int, int] | None = None,
    oversample: float = 1.0,
    alpha: float | None = None,
    zorder: float = 1.0,
    dynamic: bool = True,
) -> ProjectedRasterPlotSet:
    """Render a rectilinear lat-lon field via Pure-Rust inverse screen-space lookup.

    Supported call styles
    ---------------------
    - ``raster_pcolormesh(ax, lon, lat, data, ...)``
    - ``raster_pcolormesh(lon, lat, data, ax=ax, ...)``
    """
    axes, rest = _resolve_axes_and_args(
        args, ax, name="raster_pcolormesh", min_rest=3, max_rest=3
    )
    lon, lat, data = rest
    return _raster_engine._raster_pcolormesh_impl(
        axes,
        lon,
        lat,
        data,
        cmap=cmap,
        norm=norm,
        vmin=vmin,
        vmax=vmax,
        sampling=sampling,
        cyclic=cyclic,
        period_x=period_x,
        resolution=resolution,
        oversample=oversample,
        alpha=alpha,
        zorder=zorder,
        dynamic=dynamic,
    )


def reduced_gg_plot(
    *args: Any,
    ax: Any = None,
    pl: Any = None,
    latitudes: Any = None,
    grid_spec: Mapping[str, Any] | None = None,
    lon_first_deg: float = 0.0,
    lon_span_deg: float = 360.0,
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
) -> ProjectedRasterPlotSet:
    """Render an ECMWF reduced or octahedral Gaussian grid directly via inverse screen-space lookup.

    Supported call styles
    ---------------------
    - ``reduced_gg_plot(ax, values, pl=pl, latitudes=latitudes, ...)``
    - ``reduced_gg_plot(ax, values, pl, latitudes, ...)``
    - ``reduced_gg_plot(ax, values, grid_spec=gribx.grid_spec(...), ...)``
    """
    axes, rest = _resolve_axes_and_args(
        args, ax, name="reduced_gg_plot", min_rest=1, max_rest=3
    )
    values = rest[0]
    if len(rest) >= 2:
        if pl is not None:
            raise TypeError("reduced_gg_plot() received pl both positionally and as keyword")
        pl = rest[1]
    if len(rest) == 3:
        if latitudes is not None:
            raise TypeError(
                "reduced_gg_plot() received latitudes both positionally and as keyword"
            )
        latitudes = rest[2]

    return _raster_engine._reduced_gg_plot_impl(
        axes,
        values,
        pl=pl,
        latitudes=latitudes,
        grid_spec=grid_spec,
        lon_first_deg=lon_first_deg,
        lon_span_deg=lon_span_deg,
        cmap=cmap,
        norm=norm,
        vmin=vmin,
        vmax=vmax,
        sampling=sampling,
        resolution=resolution,
        oversample=oversample,
        alpha=alpha,
        zorder=zorder,
        dynamic=dynamic,
    )


def healpix_plot(
    *args: Any,
    ax: Any = None,
    nside: int | None = None,
    ordering: str | None = None,
    grid_spec: Mapping[str, Any] | None = None,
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
) -> ProjectedRasterPlotSet:
    """Render a HEALPix (``ring`` or ``nested``) grid directly via Pure-Rust inverse lookup.

    Supported call styles
    ---------------------
    - ``healpix_plot(ax, values, nside=..., ordering='ring', ...)``
    - ``healpix_plot(ax, values, nside, ordering, ...)``
    - ``healpix_plot(ax, values, grid_spec=gribx.grid_spec(...), ...)``
    """
    axes, rest = _resolve_axes_and_args(
        args, ax, name="healpix_plot", min_rest=1, max_rest=3
    )
    values = rest[0]
    if len(rest) >= 2:
        if nside is not None:
            raise TypeError("healpix_plot() received nside both positionally and as keyword")
        nside = rest[1]
    if len(rest) == 3:
        if ordering is not None:
            raise TypeError(
                "healpix_plot() received ordering both positionally and as keyword"
            )
        ordering = rest[2]

    return _raster_engine._healpix_plot_impl(
        axes,
        values,
        nside=nside,
        ordering=ordering,
        grid_spec=grid_spec,
        cmap=cmap,
        norm=norm,
        vmin=vmin,
        vmax=vmax,
        show_edges=show_edges,
        edge_color=edge_color,
        edge_alpha=edge_alpha,
        resolution=resolution,
        oversample=oversample,
        alpha=alpha,
        zorder=zorder,
        dynamic=dynamic,
    )


def geo_raster(
    *args: Any,
    ax: Any = None,
    lon: Any = None,
    lat: Any = None,
    pl: Any = None,
    latitudes: Any = None,
    nside: int | None = None,
    ordering: str | None = None,
    grid_spec: Mapping[str, Any] | None = None,
    sampling: str = "nearest",
    **kwargs: Any,
) -> ProjectedRasterPlotSet:
    """Unified screen-space rasterizer auto-dispatching rectilinear, reduced Gaussian, and HEALPix."""
    axes, rest = _resolve_axes_and_args(
        args, ax, name="geo_raster", min_rest=1, max_rest=3
    )
    if len(rest) == 3 and lon is None and lat is None:
        lon, lat, data = rest
    elif len(rest) == 1:
        data = rest[0]
    else:
        raise TypeError(
            "geo_raster() expects (ax, data, ...) or (ax, lon, lat, data, ...)"
        )
    return _raster_engine._geo_raster_impl(
        axes,
        data,
        lon=lon,
        lat=lat,
        pl=pl,
        latitudes=latitudes,
        nside=nside,
        ordering=ordering,
        grid_spec=grid_spec,
        sampling=sampling,
        **kwargs,
    )
