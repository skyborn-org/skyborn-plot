"""Public Line Integral Convolution (LIC) visualization API."""

from __future__ import annotations

import sys
from collections.abc import Hashable
from typing import TYPE_CHECKING, Any, Literal, TypedDict, overload

from ._adapters import dataset_vector as _dataset_adapter
from ._core.lic_engine import _lic_plot_impl
from ._core.result import LicPlotSet
from ._shared.axes import _looks_like_axes
from ._shared.coords import (
    _extract_meshgrid_axes,
    _is_xarray_dataarray,
    _resolve_vector_dataarray_pair,
)

if TYPE_CHECKING:  # pragma: no cover
    import xarray as xr  # pragma: no cover
    from matplotlib.axes import Axes  # pragma: no cover
    from typing_extensions import Unpack  # pragma: no cover

    class _LicPlotOptions(TypedDict, total=False):
        scalar: Any
        cmap: Any
        norm: Any
        vmin: float | None
        vmax: float | None
        transform: Any
        kernel_length: int
        step_px: float
        contrast: tuple[float, float]
        blend_mode: Literal["luminance", "soft_light", "multiply"]
        blend_strength: float
        interpolation: Literal["bessel", "linear"]
        map_direction: bool
        cyclic: bool
        period_x: float | None
        resolution: int | tuple[int, int] | None
        oversample: float
        seed: int
        alpha: float
        zorder: float
        stagnation_eps: float | None
        pole_cos_floor: float | None
        jacobian_det_eps: float | None
        dynamic: bool


__all__ = [
    "LicPlotSet",
    "lic_plot",
]


def _is_dataset_object(value: Any) -> bool:
    xr_mod = sys.modules.get("xarray")
    dataset_cls = getattr(xr_mod, "Dataset", None)
    return dataset_cls is not None and isinstance(value, dataset_cls)


def _validate_lic_rectilinear_coords(x: Any, y: Any) -> None:
    """Reject 2D curvilinear coordinates with a clear message for ``lic_plot``."""
    if getattr(x, "ndim", None) == 1 and getattr(y, "ndim", None) == 1:
        return
    try:
        _extract_meshgrid_axes(x, y)
    except ValueError as exc:
        raise ValueError(
            "lic_plot() requires 1D rectilinear coordinates; 2D curvilinear coordinates are not supported"
        ) from exc


def _resolve_lic_dataset_inputs(
    dataset: Any,
    ds_rest: tuple[Any, ...],
    *,
    x: Any,
    y: Any,
    u: Any,
    v: Any,
    isel: Any,
    scalar: Any,
) -> tuple[Any, Any, Any, Any, Any]:
    if len(ds_rest) > 4:
        raise TypeError(
            f"lic_plot() received too many positional arguments after Dataset (expected at most 4, got {len(ds_rest)})"
        )
    coord_slots = [("x", x), ("y", y), ("u", u), ("v", v)]
    resolved: dict[str, Any] = {name: val for name, val in coord_slots}
    for (name, current), pos_val in zip(coord_slots, ds_rest):
        if current is not None:
            raise TypeError(f"lic_plot() received {name} both positionally and as keyword")
        resolved[name] = pos_val

    x_arr, y_arr, u_arr, v_arr, metadata = _dataset_adapter._extract_curly_vector_dataset_source(
        dataset,
        resolved["x"],
        resolved["y"],
        resolved["u"],
        resolved["v"],
        isel=isel,
        return_metadata=True,
    )
    _validate_lic_rectilinear_coords(x_arr, y_arr)

    scalar_source = scalar
    if isinstance(scalar_source, str):
        if scalar_source not in dataset:
            raise KeyError(f"scalar variable {scalar_source!r} not found in Dataset")
        scalar_source = dataset[scalar_source]

    resolved_scalar = _dataset_adapter._prepare_dataset_style_field(
        scalar_source,
        isel=isel,
        expected_shape=u_arr.shape,
        vector_dims=metadata["vector_dims"],
        x_descending=bool(metadata["x_descending"]),
        y_descending=bool(metadata["y_descending"]),
        role="scalar",
    )
    return x_arr, y_arr, u_arr, v_arr, resolved_scalar


def _resolve_lic_inputs(
    args: tuple[Any, ...],
    *,
    ds: Any,
    x: Any,
    y: Any,
    u: Any,
    v: Any,
    ax: Any,
    isel: Any,
    scalar: Any,
) -> tuple[Any, Any, Any, Any, Any, Any]:
    axes = ax
    rest = args
    if rest and _looks_like_axes(rest[0]):
        if axes is not None:
            raise TypeError("lic_plot() received axes both positionally and via ax=")
        axes = rest[0]
        rest = rest[1:]

    is_ds_first = bool(rest) and _is_dataset_object(rest[0])
    if ds is not None or is_ds_first:
        if ds is not None and is_ds_first:
            raise TypeError("lic_plot() received ds both positionally and via ds=")
        dataset = rest[0] if is_ds_first else ds
        ds_rest = rest[1:] if is_ds_first else rest
        x_in, y_in, u_in, v_in, scalar_in = _resolve_lic_dataset_inputs(
            dataset,
            ds_rest,
            x=x,
            y=y,
            u=u,
            v=v,
            isel=isel,
            scalar=scalar,
        )
    else:
        if isel is not None:
            raise TypeError("lic_plot() only accepts isel when plotting from an xarray.Dataset")

        if len(rest) == 4 and x is None and y is None and u is None and v is None:
            x_in, y_in, u_in, v_in = rest
            scalar_in = scalar
        elif len(rest) == 0 and x is not None and y is not None and u is not None and v is not None:
            x_in, y_in, u_in, v_in = x, y, u, v
            scalar_in = scalar
        elif len(rest) == 2 and x is None and y is None and u is None and v is None:
            if not (_is_xarray_dataarray(rest[0]) and _is_xarray_dataarray(rest[1])):
                raise TypeError("lic_plot() requires xarray.DataArray u and v when x and y are omitted")
            x_in, y_in, u_in, v_in, companions = _resolve_vector_dataarray_pair(
                rest[0],
                rest[1],
                companion_fields={"scalar": scalar},
            )
            _validate_lic_rectilinear_coords(x_in, y_in)
            scalar_in = companions.get("scalar", scalar)
        elif len(rest) == 0 and u is not None and v is not None and x is None and y is None:
            if not (_is_xarray_dataarray(u) and _is_xarray_dataarray(v)):
                raise TypeError("lic_plot() requires xarray.DataArray u and v when x and y are omitted")
            x_in, y_in, u_in, v_in, companions = _resolve_vector_dataarray_pair(
                u,
                v,
                companion_fields={"scalar": scalar},
            )
            _validate_lic_rectilinear_coords(x_in, y_in)
            scalar_in = companions.get("scalar", scalar)
        else:
            raise TypeError(
                "lic_plot() expects (ax, x, y, u, v, ...), (x, y, u, v, ...), "
                "(ax, u_da, v_da, ...), (u_da, v_da, ...), or (ds, u='...', v='...', ...)"
            )

    if axes is None:
        import matplotlib.pyplot as plt

        axes = plt.gca()
    return axes, x_in, y_in, u_in, v_in, scalar_in


@overload
def lic_plot(
    ax: Axes,
    x: Any,
    y: Any,
    u: Any,
    v: Any,
    /,
    **kwargs: Unpack[_LicPlotOptions],
) -> LicPlotSet: ...


@overload
def lic_plot(
    x: Any,
    y: Any,
    u: Any,
    v: Any,
    /,
    *,
    ax: Axes | None = None,
    **kwargs: Unpack[_LicPlotOptions],
) -> LicPlotSet: ...


@overload
def lic_plot(
    ax: Axes,
    u: xr.DataArray,
    v: xr.DataArray,
    /,
    **kwargs: Unpack[_LicPlotOptions],
) -> LicPlotSet: ...


@overload
def lic_plot(
    u: xr.DataArray,
    v: xr.DataArray,
    /,
    *,
    ax: Axes | None = None,
    **kwargs: Unpack[_LicPlotOptions],
) -> LicPlotSet: ...


@overload
def lic_plot(
    ds: xr.Dataset,
    x: Hashable | None = None,
    y: Hashable | None = None,
    u: Hashable | None = None,
    v: Hashable | None = None,
    /,
    *,
    ax: Axes | None = None,
    isel: Any = None,
    **kwargs: Unpack[_LicPlotOptions],
) -> LicPlotSet: ...


@overload
def lic_plot(
    *,
    ds: xr.Dataset,
    x: Hashable | None = None,
    y: Hashable | None = None,
    u: Hashable | None = None,
    v: Hashable | None = None,
    ax: Axes | None = None,
    isel: Any = None,
    **kwargs: Unpack[_LicPlotOptions],
) -> LicPlotSet: ...


@overload
def lic_plot(
    *,
    x: Any,
    y: Any,
    u: Any,
    v: Any,
    ax: Axes | None = None,
    **kwargs: Unpack[_LicPlotOptions],
) -> LicPlotSet: ...


@overload
def lic_plot(
    *,
    u: xr.DataArray,
    v: xr.DataArray,
    ax: Axes | None = None,
    **kwargs: Unpack[_LicPlotOptions],
) -> LicPlotSet: ...


def lic_plot(
    *args: Any,
    ds: xr.Dataset | None = None,
    x: Any = None,
    y: Any = None,
    u: Any = None,
    v: Any = None,
    ax: Axes | None = None,
    isel: Any = None,
    scalar: Any = None,
    cmap: Any = "viridis",
    norm: Any = None,
    vmin: float | None = None,
    vmax: float | None = None,
    transform: Any = None,
    kernel_length: int = 31,
    step_px: float = 0.85,
    contrast: tuple[float, float] = (2.0, 98.0),
    blend_mode: Literal["luminance", "soft_light", "multiply"] = "luminance",
    blend_strength: float = 0.72,
    interpolation: Literal["bessel", "linear"] = "bessel",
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
    """Render a parallel Line Integral Convolution (LIC) flow texture on *ax*.

    Supports regular Matplotlib ``Axes`` (including log-pressure / inverted
    vertical sections) and Cartopy ``GeoAxes`` (using analytical inverse
    projections with automatic fallback to ``transform_points``).

    Supported call styles
    ---------------------
    - ``lic_plot(ax, x, y, u, v, ...)``
    - ``lic_plot(x, y, u, v, ..., ax=ax)``
    - ``lic_plot(x, y, u, v, ...)``
    - ``lic_plot(ax, u_da, v_da, ...)``
    - ``lic_plot(u_da, v_da, ..., ax=ax)``
    - ``lic_plot(u_da, v_da, ...)``
    - ``lic_plot(ds, u="u", v="v", ...)``
    - ``lic_plot(ds, x="lon", y="lat", u="u", v="v", isel={"time": 0}, ax=ax, ...)``

    Parameters
    ----------
    ds : xarray.Dataset, optional
        Dataset source for dataset-style calls.
    ax : matplotlib.axes.Axes or cartopy.mpl.geoaxes.GeoAxes, optional
        Target axes. Defaults to ``matplotlib.pyplot.gca()`` when omitted.
    x, y : array-like or hashable, optional
        1D rectilinear coordinates (or coordinate names inside ``ds``) matching
        ``u`` and ``v``. Omitted when plotting from ``xarray.DataArray`` pairs
        or inferred from ``ds[u]``.
    u, v : array-like, xarray.DataArray, or hashable
        2D horizontal (or cross-section) velocity components (or variable names
        inside ``ds``). ``NaN`` and masked values remain transparent with zero
        bleeding across boundaries.
    isel : mapping, optional
        Dataset-only index selection forwarded before extracting variables.
    scalar : array-like, xarray.DataArray, str, False, or None, default: None
        Optional 2D scalar field (or variable name in ``ds``) to color-map
        under the LIC texture. Pass ``None`` to color by speed ``hypot(u, v)``,
        or ``False`` for a grayscale-only flow texture.
    cmap, norm, vmin, vmax : optional
        Colormap and normalization applied to ``scalar``.
    transform : optional
        Cartopy CRS of ``x, y, u, v`` when plotting on a ``GeoAxes``. On
        projected ``GeoAxes``, pass ``transform=ccrs.PlateCarree()`` explicitly
        for geographic lon/lat degree grids; omitting ``transform`` currently
        assumes ``ccrs.PlateCarree()`` for backward compatibility and emits a
        ``UserWarning``.
    kernel_length : int, default: 31
        Total forward + backward RK2 convolution kernel length (``>= 3``).
    step_px : float, default: 0.85
        RK2 integration step size in screen pixels.
    contrast : tuple[float, float], default: (2.0, 98.0)
        Lower and upper percentiles used for contrast stretching.
    blend_mode : {"luminance", "soft_light", "multiply"}, default: "luminance"
        Compositing mode combining LIC texture with scalar colors.
    blend_strength : float, default: 0.72
        Texture modulation strength in ``[0, 1]``.
    interpolation : {"bessel", "linear"}, default: "bessel"
        Vector interpolation scheme reused from ``ncl_stream``.
    map_direction : bool, default: True
        Adjust screen-space tangent direction by local axis aspect / ``cos(lat)``.
    cyclic : bool, default: False
        Treat ``x`` as periodic (wrapping across ``period_x``).
    period_x : float, optional
        Explicit period when ``cyclic=True`` (defaults to auto-detected span).
    resolution : int or tuple[int, int], optional
        Explicit output pixel ``(width, height)``; defaults to axes box pixels.
    oversample : float, default: 1.0
        Pixel density multiplier when ``resolution`` is omitted.
    seed : int, default: 0
        Deterministic PRNG seed for the LIC noise texture.
    alpha : float, default: 1.0
        Overall image opacity in ``[0, 1]``.
    zorder : float, default: 1.0
        Artist draw order.
    dynamic : bool, default: True
        Re-render automatically on zoom, pan, or figure resize.

    Returns
    -------
    LicPlotSet
        Image-backed result container supporting ``colorbar``, ``set_cmap``,
        ``set_clim``, ``set_norm``, ``set_alpha``, ``set_clip_path``,
        ``set_zorder``, and ``remove``.
    """
    axes, x_in, y_in, u_in, v_in, scalar_in = _resolve_lic_inputs(
        args,
        ds=ds,
        x=x,
        y=y,
        u=u,
        v=v,
        ax=ax,
        isel=isel,
        scalar=scalar,
    )
    return _lic_plot_impl(
        axes,
        x_in,
        y_in,
        u_in,
        v_in,
        scalar=scalar_in,
        cmap=cmap,
        norm=norm,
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
        cyclic=cyclic,
        period_x=period_x,
        resolution=resolution,
        oversample=oversample,
        seed=seed,
        alpha=alpha,
        zorder=zorder,
        stagnation_eps=stagnation_eps,
        pole_cos_floor=pole_cos_floor,
        jacobian_det_eps=jacobian_det_eps,
        dynamic=dynamic,
    )
