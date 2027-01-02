"""Public screen-space inverse-projection rasterization APIs for Skyborn plots."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, TypedDict, overload

from ._core import raster_engine as _raster_engine
from ._core.result import ProjectedRasterPlotSet
from ._shared.axes import _resolve_axes_and_args

if TYPE_CHECKING:  # pragma: no cover
    import xarray as xr  # pragma: no cover
    from matplotlib.axes import Axes  # pragma: no cover
    from typing_extensions import Unpack  # pragma: no cover

    class _RasterPcolormeshOptions(TypedDict, total=False):
        cmap: Any
        norm: Any
        vmin: float | None
        vmax: float | None
        sampling: str
        cyclic: bool | None
        period_x: float
        resolution: int | tuple[int, int] | None
        oversample: float
        alpha: float | None
        zorder: float
        dynamic: bool
        transform: Any


__all__ = [
    "ProjectedRasterPlotSet",
    "geo_raster",
    "healpix_plot",
    "raster_pcolormesh",
    "reduced_gg_plot",
]


@overload
def raster_pcolormesh(
    ax: Axes,
    data: xr.DataArray,
    /,
    **kwargs: Unpack[_RasterPcolormeshOptions],
) -> ProjectedRasterPlotSet: ...


@overload
def raster_pcolormesh(
    data: xr.DataArray,
    /,
    *,
    ax: Axes | None = None,
    **kwargs: Unpack[_RasterPcolormeshOptions],
) -> ProjectedRasterPlotSet: ...


@overload
def raster_pcolormesh(
    ax: Axes,
    lon: Any,
    lat: Any,
    data: Any,
    /,
    **kwargs: Unpack[_RasterPcolormeshOptions],
) -> ProjectedRasterPlotSet: ...


@overload
def raster_pcolormesh(
    lon: Any,
    lat: Any,
    data: Any,
    /,
    *,
    ax: Axes | None = None,
    **kwargs: Unpack[_RasterPcolormeshOptions],
) -> ProjectedRasterPlotSet: ...


def raster_pcolormesh(
    *args: Any,
    ax: Any = None,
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
) -> ProjectedRasterPlotSet:
    """Render a rectilinear lat-lon field via Pure-Rust inverse screen-space lookup.

    On projected Cartopy ``GeoAxes``, pass ``transform=ccrs.PlateCarree()``
    explicitly for geographic lon/lat degree grids (or pass the source projected
    Cartopy CRS for projected rectilinear grids). Omitting ``transform`` on a
    projected ``GeoAxes`` currently assumes ``ccrs.PlateCarree()`` for backward
    compatibility and emits a ``UserWarning``.

    Supported call styles
    ---------------------
    - ``raster_pcolormesh(ax, data, transform=ccrs.PlateCarree(), ...)`` (2D ``xarray.DataArray`` with CF ``lon``/``lat`` coords)
    - ``raster_pcolormesh(data, ax=ax, transform=ccrs.PlateCarree(), ...)``
    - ``raster_pcolormesh(data, ...)``
    - ``raster_pcolormesh(ax, lon, lat, data, transform=ccrs.PlateCarree(), ...)``
    - ``raster_pcolormesh(lon, lat, data, ax=ax, transform=ccrs.PlateCarree(), ...)``
    """
    axes, rest = _resolve_axes_and_args(args, ax, name="raster_pcolormesh", min_rest=1, max_rest=3)
    if len(rest) == 1:
        lon: Any = None
        lat: Any = None
        data: Any = rest[0]
    elif len(rest) == 3:
        lon, lat, data = rest
    else:
        raise TypeError("raster_pcolormesh() expects (ax, data, ...) or (ax, lon, lat, data, ...)")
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
        transform=transform,
    )


def reduced_gg_plot(
    *args: Any,
    ax: Any = None,
    pl: Any = None,
    latitudes: Any = None,
    grid_spec: Mapping[str, Any] | None = None,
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
    """Render an ECMWF reduced or octahedral Gaussian grid directly via inverse screen-space lookup.

    Reduced and octahedral Gaussian grids are defined on an inherently spherical
    geographic latitude-longitude tessellation, so they do not require projected
    ``x``/``y`` coordinate transforms on Cartopy ``GeoAxes`` (an optional
    ``PlateCarree`` CRS may still be passed via ``transform`` for shifted
    central longitudes).

    Supported call styles
    ---------------------
    - ``reduced_gg_plot(ax, values, pl=pl, latitudes=latitudes, ...)``
    - ``reduced_gg_plot(ax, values, pl, latitudes, ...)``
    - ``reduced_gg_plot(ax, values, grid_spec=gribx.grid_spec(...), ...)``
    """
    axes, rest = _resolve_axes_and_args(args, ax, name="reduced_gg_plot", min_rest=1, max_rest=3)
    values = rest[0]
    if len(rest) >= 2:
        if pl is not None:
            raise TypeError("reduced_gg_plot() received pl both positionally and as keyword")
        pl = rest[1]
    if len(rest) == 3:
        if latitudes is not None:
            raise TypeError("reduced_gg_plot() received latitudes both positionally and as keyword")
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
        transform=transform,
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
    transform: Any = None,
) -> ProjectedRasterPlotSet:
    """Render a HEALPix (``ring`` or ``nested``) grid directly via Pure-Rust inverse lookup.

    HEALPix grids partition the unit sphere directly into equal-area spherical
    geographic cells, so they do not require projected ``x``/``y`` coordinate
    transforms on Cartopy ``GeoAxes`` (an optional ``PlateCarree`` CRS may still
    be passed via ``transform`` for shifted central longitudes).

    Supported call styles
    ---------------------
    - ``healpix_plot(ax, values, nside=..., ordering='ring', ...)``
    - ``healpix_plot(ax, values, nside, ordering, ...)``
    - ``healpix_plot(ax, values, grid_spec=gribx.grid_spec(...), ...)``
    """
    axes, rest = _resolve_axes_and_args(args, ax, name="healpix_plot", min_rest=1, max_rest=3)
    values = rest[0]
    if len(rest) >= 2:
        if nside is not None:
            raise TypeError("healpix_plot() received nside both positionally and as keyword")
        nside = rest[1]
    if len(rest) == 3:
        if ordering is not None:
            raise TypeError("healpix_plot() received ordering both positionally and as keyword")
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
        transform=transform,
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
    transform: Any = None,
    **kwargs: Any,
) -> ProjectedRasterPlotSet:
    """Unified screen-space rasterizer auto-dispatching rectilinear, reduced Gaussian, and HEALPix.

    For rectilinear grids on projected Cartopy ``GeoAxes``, pass
    ``transform=ccrs.PlateCarree()`` explicitly (omitting ``transform`` currently
    assumes ``ccrs.PlateCarree()`` for compatibility and emits a ``UserWarning``).
    Reduced Gaussian and HEALPix inputs operate on inherently spherical
    geographic grids and do not require projected ``x``/``y`` transforms.
    """
    axes, rest = _resolve_axes_and_args(args, ax, name="geo_raster", min_rest=1, max_rest=3)
    if len(rest) == 3 and lon is None and lat is None:
        lon, lat, data = rest
    elif len(rest) == 1:
        data = rest[0]
    else:
        raise TypeError("geo_raster() expects (ax, data, ...) or (ax, lon, lat, data, ...)")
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
        transform=transform,
        **kwargs,
    )
