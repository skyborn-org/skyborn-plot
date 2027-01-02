"""Internal entry orchestration for public curly-vector and streamline facades."""

from __future__ import annotations

import sys
from collections.abc import Hashable
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from .._core.vector_engine import _convert_polar_to_cartesian
from .._shared.axes import _is_cartopy_crs_like, _looks_like_axes
from .._shared.coords import (
    _align_dataarray_fields,
    _filled_array_preserving_float32,
    _is_geographic_crs,
    _is_xarray_dataarray,
    _resolve_vector_dataarray_pair,
    _warn_if_missing_geoaxes_transform,
)
from .._shared.style import _resolve_curly_style_aliases
from . import cartopy_vector as _cartopy_adapter
from . import dataset_vector as _dataset_adapter
from . import grid_prepare as _grid_prepare_adapter
from .grid_prepare import _is_curvilinear_grid


def _transform_regridded_start_points(start_points, *, src_crs, target_proj):
    """Transform source-CRS start_points into target_proj after regridding."""
    if start_points is None:
        return None
    points = np.asanyarray(start_points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("'start_points' must be an (N, 2) array")
    if points.shape[0] == 0:
        return points
    transformed = target_proj.transform_points(src_crs, points[:, 0], points[:, 1])
    return np.asarray(transformed[..., :2], dtype=float)


def _prepare_curly_vector_dataset_inputs_impl(
    ax,
    x,
    y,
    u,
    v,
    transform,
    regrid_shape,
    curvilinear_regrid_shape,
    target_extent,
    color,
    linewidth,
    density,
    *,
    is_cartopy_crs_like_fn=_is_cartopy_crs_like,
    maybe_as_scalar_field_fn=_grid_prepare_adapter._maybe_as_scalar_field,
    is_curvilinear_grid_fn=_grid_prepare_adapter._is_curvilinear_grid,
    normalize_regrid_shape_fn=_grid_prepare_adapter._normalize_regrid_shape,
    default_curvilinear_regrid_shape_fn=(_grid_prepare_adapter._default_curvilinear_regrid_shape),
    regrid_curvilinear_vectors_fn=_grid_prepare_adapter._regrid_curvilinear_vectors,
    regrid_cartopy_vectors_fn=_cartopy_adapter._regrid_cartopy_vectors,
    default_cartopy_target_extent_fn=_cartopy_adapter._default_cartopy_target_extent,
    extract_regular_grid_from_regridded_vectors_fn=(
        _cartopy_adapter._extract_regular_grid_from_regridded_vectors
    ),
    func_name: str = "curly_vector",
    x_meta: Any = None,
    y_meta: Any = None,
):
    src_crs = transform if is_cartopy_crs_like_fn(transform) else None
    color_field = maybe_as_scalar_field_fn(color, u.shape)
    linewidth_field = maybe_as_scalar_field_fn(linewidth, u.shape)
    if color_field is not None:
        color = color_field
    if linewidth_field is not None:
        linewidth = linewidth_field

    if is_curvilinear_grid_fn(x, y):
        scalar_fields = []
        scalar_keys = []
        if color_field is not None:
            scalar_fields.append(color_field)
            scalar_keys.append("color")
        if linewidth_field is not None:
            scalar_fields.append(linewidth_field)
            scalar_keys.append("linewidth")

        target_shape = (
            normalize_regrid_shape_fn(curvilinear_regrid_shape)
            if curvilinear_regrid_shape is not None
            else default_curvilinear_regrid_shape_fn(x, density)
        )
        curvilinear_kwargs: dict[str, Any] = {"target_shape": target_shape}
        effective_crs = src_crs if src_crs is not None else getattr(ax, "projection", None)
        if effective_crs is not None and (
            hasattr(effective_crs, "is_geographic")
            or hasattr(effective_crs, "is_geodetic")
            or hasattr(effective_crs, "proj4_params")
        ):
            curvilinear_kwargs["unwrap_longitudes"] = _is_geographic_crs(effective_crs)
        regrid_result = regrid_curvilinear_vectors_fn(
            x,
            y,
            u,
            v,
            *scalar_fields,
            **curvilinear_kwargs,
        )
        x, y, u, v, *scalar_grids = regrid_result
        for key, scalar_grid in zip(scalar_keys, scalar_grids):
            if key == "color":
                color = scalar_grid
            elif key == "linewidth":
                linewidth = scalar_grid

    if regrid_shape is None:
        if transform is None:
            _warn_if_missing_geoaxes_transform(
                ax,
                x_meta if x_meta is not None else x,
                y_meta if y_meta is not None else y,
                transform,
                func_name=func_name,
                stacklevel=5,
            )
        if src_crs is not None:
            transform = src_crs._as_mpl_transform(ax)
        return x, y, u, v, color, linewidth, transform

    if src_crs is None:
        raise ValueError("regrid_shape requires a Cartopy CRS passed via transform")
    if not hasattr(ax, "projection"):
        raise ValueError("regrid_shape requires a Cartopy GeoAxes with a projection")

    scalar_fields = []
    scalar_keys = []
    color_field = maybe_as_scalar_field_fn(color, u.shape)
    linewidth_field = maybe_as_scalar_field_fn(linewidth, u.shape)
    if color_field is not None:
        scalar_fields.append(color_field)
        scalar_keys.append("color")
    if linewidth_field is not None:
        scalar_fields.append(linewidth_field)
        scalar_keys.append("linewidth")

    regrid_result = regrid_cartopy_vectors_fn(
        src_crs,
        ax.projection,
        regrid_shape,
        x,
        y,
        u,
        v,
        *scalar_fields,
        target_extent=default_cartopy_target_extent_fn(ax, target_extent),
    )

    x_grid, y_grid, u_grid, v_grid, *scalar_grids = regrid_result
    x, y, u, v, scalar_grids = extract_regular_grid_from_regridded_vectors_fn(
        x_grid,
        y_grid,
        u_grid,
        v_grid,
        scalar_grids,
    )

    for key, scalar_grid in zip(scalar_keys, scalar_grids):
        if key == "color":
            color = scalar_grid
        elif key == "linewidth":
            linewidth = scalar_grid

    return x, y, u, v, color, linewidth, None


def _prepare_vector_inputs(
    ax,
    x,
    y,
    u,
    v,
    transform,
    regrid_shape,
    curvilinear_regrid_shape,
    target_extent,
    color,
    linewidth,
    density,
    **overrides,
):
    """Prepare rectilinear, curvilinear, or Cartopy-regridded grid inputs."""
    return _prepare_curly_vector_dataset_inputs_impl(
        ax,
        x,
        y,
        u,
        v,
        transform,
        regrid_shape,
        curvilinear_regrid_shape,
        target_extent,
        color,
        linewidth,
        density,
        **overrides,
    )


def _finalize_prepared_inputs(
    *,
    ax,
    x,
    y,
    u,
    v,
    color,
    linewidth,
    transform,
    regrid_shape,
    curvilinear_regrid_shape,
    target_extent,
    density,
    start_points,
    polar,
    cyclic,
    prepare_inputs_fn,
    func_name: str = "curly_vector",
    x_meta: Any = None,
    y_meta: Any = None,
):
    if polar and (regrid_shape is not None or _is_curvilinear_grid(x, y)):
        u, v = _convert_polar_to_cartesian(u, v)
        polar = False

    source_transform = transform
    x, y, u, v, color, linewidth, transform = prepare_inputs_fn(
        ax=ax,
        x=x,
        y=y,
        u=u,
        v=v,
        transform=transform,
        regrid_shape=regrid_shape,
        curvilinear_regrid_shape=curvilinear_regrid_shape,
        target_extent=target_extent,
        color=color,
        linewidth=linewidth,
        density=density,
        func_name=func_name,
        x_meta=x_meta,
        y_meta=y_meta,
    )
    if regrid_shape is not None and start_points is not None:
        start_points = _transform_regridded_start_points(
            start_points,
            src_crs=source_transform,
            target_proj=ax.projection,
        )

    return (
        x,
        y,
        u,
        v,
        color,
        linewidth,
        transform,
        start_points,
        False if regrid_shape is not None else bool(cyclic),
        bool(polar),
    )


def _finalize_and_invoke_target(
    *,
    ax: Any,
    x_arr: Any,
    y_arr: Any,
    u_arr: Any,
    v_arr: Any,
    color: Any,
    linewidth: Any,
    facecolor: Any,
    edgecolor: Any,
    vmin: Any,
    vmax: Any,
    forward_kwargs: dict[str, Any],
    target_fn: Any,
    regrid_shape: Any,
    curvilinear_regrid_shape: Any,
    target_extent: Any,
    pass_regridded: bool,
    prepare_inputs_fn: Any,
    func_name: str,
    x_meta: Any,
    y_meta: Any,
):
    (
        x_arr,
        y_arr,
        u_arr,
        v_arr,
        color,
        linewidth,
        transform,
        start_points,
        cyclic,
        polar,
    ) = _finalize_prepared_inputs(
        ax=ax,
        x=x_arr,
        y=y_arr,
        u=u_arr,
        v=v_arr,
        color=color,
        linewidth=linewidth,
        transform=forward_kwargs.get("transform"),
        regrid_shape=regrid_shape,
        curvilinear_regrid_shape=curvilinear_regrid_shape,
        target_extent=target_extent,
        density=forward_kwargs.get("density", 1),
        start_points=forward_kwargs.get("start_points"),
        polar=forward_kwargs.get("polar", False),
        cyclic=forward_kwargs.get("cyclic", False),
        prepare_inputs_fn=prepare_inputs_fn,
        func_name=func_name,
        x_meta=x_meta,
        y_meta=y_meta,
    )

    call_kwargs = dict(forward_kwargs)
    call_kwargs.update(
        linewidth=linewidth,
        color=color,
        vmin=vmin,
        vmax=vmax,
        facecolor=facecolor,
        edgecolor=edgecolor,
        transform=transform,
        start_points=start_points,
        cyclic=cyclic,
        polar=polar,
    )
    if pass_regridded:
        call_kwargs["regridded"] = regrid_shape is not None
    return target_fn(ax, x_arr, y_arr, u_arr, v_arr, **call_kwargs)


def _dispatch_plot_from_dataset(
    ds,
    x: Hashable | None = None,
    y: Hashable | None = None,
    u: Hashable | None = None,
    v: Hashable | None = None,
    *,
    ax=None,
    style_aliases: dict[str, Any],
    forward_kwargs: dict[str, Any],
    target_fn,
    regrid_shape: Any = None,
    curvilinear_regrid_shape: Any = None,
    target_extent: Any = None,
    isel: Any = None,
    pass_regridded: bool = False,
    resolve_curly_style_aliases_fn=_resolve_curly_style_aliases,
    extract_curly_vector_dataset_source_fn=(_dataset_adapter._extract_curly_vector_dataset_source),
    prepare_dataset_style_field_fn=_dataset_adapter._prepare_dataset_style_field,
    gca_fn=plt.gca,
    prepare_inputs_fn=_prepare_vector_inputs,
    func_name: str = "curly_vector",
):
    color, linewidth, facecolor, edgecolor, vmin, vmax = resolve_curly_style_aliases_fn(**style_aliases)
    hue = style_aliases.get("hue")

    x_arr, y_arr, u_arr, v_arr, source_metadata = extract_curly_vector_dataset_source_fn(
        ds,
        x,
        y,
        u,
        v,
        isel=isel,
        return_metadata=True,
    )
    if hue is not None:
        color = prepare_dataset_style_field_fn(
            hue,
            ds=ds,
            isel=isel,
            expected_shape=u_arr.shape,
            vector_dims=source_metadata["vector_dims"],
            x_descending=bool(source_metadata["x_descending"]),
            y_descending=bool(source_metadata["y_descending"]),
            role="hue",
        )
    else:
        color = prepare_dataset_style_field_fn(
            color,
            ds=ds,
            isel=isel,
            expected_shape=u_arr.shape,
            vector_dims=source_metadata["vector_dims"],
            x_descending=bool(source_metadata["x_descending"]),
            y_descending=bool(source_metadata["y_descending"]),
            role="color",
            allow_magnitude_sentinel=(func_name == "streamline"),
        )
    linewidth = prepare_dataset_style_field_fn(
        linewidth,
        ds=ds,
        isel=isel,
        expected_shape=u_arr.shape,
        vector_dims=source_metadata["vector_dims"],
        x_descending=bool(source_metadata["x_descending"]),
        y_descending=bool(source_metadata["y_descending"]),
        role="linewidth",
    )

    if ax is None:
        ax = gca_fn()

    return _finalize_and_invoke_target(
        ax=ax,
        x_arr=x_arr,
        y_arr=y_arr,
        u_arr=u_arr,
        v_arr=v_arr,
        color=color,
        linewidth=linewidth,
        facecolor=facecolor,
        edgecolor=edgecolor,
        vmin=vmin,
        vmax=vmax,
        forward_kwargs=forward_kwargs,
        target_fn=target_fn,
        regrid_shape=regrid_shape,
        curvilinear_regrid_shape=curvilinear_regrid_shape,
        target_extent=target_extent,
        pass_regridded=pass_regridded,
        prepare_inputs_fn=prepare_inputs_fn,
        func_name=func_name,
        x_meta=source_metadata.get("x_coord"),
        y_meta=source_metadata.get("y_coord"),
    )


def _align_dataarray_fields_for_axes(
    x: Any,
    y: Any,
    u: Any,
    v: Any,
    color: Any,
    linewidth: Any,
) -> tuple[Any, Any, Any, Any, Any, Any]:
    """Transpose 2D xarray.DataArray fields from ``(x_dim, y_dim)`` to ``(y_dim, x_dim)``."""
    u, v, color, linewidth = _align_dataarray_fields(x, y, u, v, color, linewidth)
    return x, y, u, v, color, linewidth


def _dispatch_plot_from_arrays(
    ax,
    x: Any,
    y: Any,
    u: Any,
    v: Any,
    *,
    style_aliases: dict[str, Any],
    forward_kwargs: dict[str, Any],
    target_fn,
    regrid_shape: Any = None,
    curvilinear_regrid_shape: Any = None,
    target_extent: Any = None,
    pass_regridded: bool = False,
    resolve_curly_style_aliases_fn=_resolve_curly_style_aliases,
    asarray_fn=_filled_array_preserving_float32,
    prepare_inputs_fn=_prepare_vector_inputs,
    func_name: str = "curly_vector",
):
    color, linewidth, facecolor, edgecolor, vmin, vmax = resolve_curly_style_aliases_fn(**style_aliases)
    if style_aliases.get("hue") is not None:
        raise ValueError(f"{func_name}() 'hue' requires an xarray.Dataset input")

    x, y, u, v, color, linewidth = _align_dataarray_fields_for_axes(x, y, u, v, color, linewidth)

    return _finalize_and_invoke_target(
        ax=ax,
        x_arr=asarray_fn(x),
        y_arr=asarray_fn(y),
        u_arr=asarray_fn(u),
        v_arr=asarray_fn(v),
        color=color,
        linewidth=linewidth,
        facecolor=facecolor,
        edgecolor=edgecolor,
        vmin=vmin,
        vmax=vmax,
        forward_kwargs=forward_kwargs,
        target_fn=target_fn,
        regrid_shape=regrid_shape,
        curvilinear_regrid_shape=curvilinear_regrid_shape,
        target_extent=target_extent,
        pass_regridded=pass_regridded,
        prepare_inputs_fn=prepare_inputs_fn,
        func_name=func_name,
        x_meta=x,
        y_meta=y,
    )


_VECTOR_COMPANION_FIELD_KEYS = ("color", "c", "linewidth", "linewidths")


def _dispatch_from_vector_dataarrays(
    ax: Any,
    u_da: Any,
    v_da: Any,
    call_kwargs: dict[str, Any],
    *,
    from_arrays_fn,
):
    """Resolve coordinates and companion fields from two DataArrays and invoke ``from_arrays_fn``."""
    companions = {key: call_kwargs[key] for key in _VECTOR_COMPANION_FIELD_KEYS if key in call_kwargs}
    x_coord, y_coord, u_aligned, v_aligned, aligned_companions = _resolve_vector_dataarray_pair(
        u_da, v_da, companion_fields=companions
    )
    call_kwargs.update(aligned_companions)
    return from_arrays_fn(ax, x_coord, y_coord, u_aligned, v_aligned, **call_kwargs)


def _dispatch_grid_plot(
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    *,
    api_name: str,
    from_arrays_fn,
    from_dataset_fn,
):
    """Route ``(ax, x, y, u, v)``, ``(ax, u_da, v_da)``, ``(u_da, v_da)``, and ``(ds, ...)`` call styles."""
    if not args:
        if "ds" in kwargs:
            call_kwargs = dict(kwargs)
            ds = call_kwargs.pop("ds")
            return from_dataset_fn(ds, **call_kwargs)
        if all(key in kwargs for key in ("x", "y", "u", "v")):
            call_kwargs = dict(kwargs)
            ax = call_kwargs.pop("ax", None)
            if ax is None:
                ax = plt.gca()
            return from_arrays_fn(ax, **call_kwargs)
        if "u" in kwargs and "v" in kwargs and "x" not in kwargs and "y" not in kwargs:
            if not (_is_xarray_dataarray(kwargs["u"]) and _is_xarray_dataarray(kwargs["v"])):
                raise TypeError(f"{api_name}() requires xarray.DataArray u and v when x and y are omitted")
            call_kwargs = dict(kwargs)
            ax = call_kwargs.pop("ax", None)
            if ax is None:
                ax = plt.gca()
            u_da = call_kwargs.pop("u")
            v_da = call_kwargs.pop("v")
            return _dispatch_from_vector_dataarrays(
                ax, u_da, v_da, call_kwargs, from_arrays_fn=from_arrays_fn
            )
        raise TypeError(
            f"{api_name}() expects either (ax, x, y, u, v, ...), "
            "(ax, u_da, v_da, ...), (u_da, v_da, ...), or "
            "(ds, u='...', v='...', ...)"
        )

    first = args[0]
    if _looks_like_axes(first):
        if (
            len(args) == 3
            and "u" not in kwargs
            and "v" not in kwargs
            and "x" not in kwargs
            and "y" not in kwargs
            and _is_xarray_dataarray(args[1])
            and _is_xarray_dataarray(args[2])
        ):
            call_kwargs = dict(kwargs)
            return _dispatch_from_vector_dataarrays(
                first, args[1], args[2], call_kwargs, from_arrays_fn=from_arrays_fn
            )
        if (
            len(args) == 1
            and "u" in kwargs
            and "v" in kwargs
            and "x" not in kwargs
            and "y" not in kwargs
            and _is_xarray_dataarray(kwargs["u"])
            and _is_xarray_dataarray(kwargs["v"])
        ):
            call_kwargs = dict(kwargs)
            u_da = call_kwargs.pop("u")
            v_da = call_kwargs.pop("v")
            return _dispatch_from_vector_dataarrays(
                first, u_da, v_da, call_kwargs, from_arrays_fn=from_arrays_fn
            )
        return from_arrays_fn(*args, **kwargs)

    xr = sys.modules.get("xarray")
    if xr is not None and isinstance(first, xr.Dataset):
        return from_dataset_fn(*args, **kwargs)

    if len(args) == 2 and _is_xarray_dataarray(args[0]) and _is_xarray_dataarray(args[1]):
        call_kwargs = dict(kwargs)
        ax = call_kwargs.pop("ax", None)
        if ax is None:
            ax = plt.gca()
        return _dispatch_from_vector_dataarrays(
            ax, args[0], args[1], call_kwargs, from_arrays_fn=from_arrays_fn
        )

    if len(args) >= 4:
        ax = kwargs.pop("ax", None)
        if ax is None:
            ax = plt.gca()
        return from_arrays_fn(ax, *args, **kwargs)

    raise TypeError(
        f"Unsupported arguments for {api_name}(). Expected either "
        "(ax, x, y, u, v, ...), (x, y, u, v, ...), (u_da, v_da, ...), "
        "(ax, u_da, v_da, ...), or (ds, u='...', v='...', ...)."
    )


_STYLE_ALIAS_NAMES = (
    "hue",
    "color",
    "c",
    "linewidth",
    "linewidths",
    "facecolor",
    "facecolors",
    "edgecolor",
    "edgecolors",
    "norm",
    "vmin",
    "vmax",
)


def _extract_curly_vector_kwargs(
    kwargs: dict[str, Any],
    *,
    array_curly_vector_kwarg_names: tuple[str, ...],
    collect_named_kwargs_fn: Any,
    func_name: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    allowed = set(array_curly_vector_kwarg_names) | set(_STYLE_ALIAS_NAMES)
    unexpected = [name for name in kwargs if name not in allowed]
    if unexpected:
        raise TypeError(f"{func_name}() got an unexpected keyword argument {unexpected[0]!r}")
    style_aliases = {name: kwargs.get(name) for name in _STYLE_ALIAS_NAMES}
    present_names = tuple(name for name in array_curly_vector_kwarg_names if name in kwargs)
    forward_kwargs = collect_named_kwargs_fn(kwargs, present_names)
    return style_aliases, forward_kwargs


def _curly_vector_from_dataset_impl(
    ds,
    x: Hashable | None = None,
    y: Hashable | None = None,
    u: Hashable | None = None,
    v: Hashable | None = None,
    ax=None,
    *,
    regrid_shape: Any = None,
    curvilinear_regrid_shape: Any = None,
    target_extent: Any = None,
    isel: Any = None,
    resolve_curly_style_aliases_fn,
    extract_curly_vector_dataset_source_fn,
    prepare_dataset_style_field_fn,
    gca_fn,
    prepare_curly_vector_dataset_inputs_fn,
    collect_named_kwargs_fn,
    array_curly_vector_kwarg_names,
    array_curly_vector_fn,
    **kwargs: Any,
):
    style_aliases, forward_kwargs = _extract_curly_vector_kwargs(
        kwargs,
        array_curly_vector_kwarg_names=array_curly_vector_kwarg_names,
        collect_named_kwargs_fn=collect_named_kwargs_fn,
        func_name="_curly_vector_from_dataset_impl",
    )
    return _dispatch_plot_from_dataset(
        ds,
        x,
        y,
        u,
        v,
        ax=ax,
        style_aliases=style_aliases,
        forward_kwargs=forward_kwargs,
        target_fn=array_curly_vector_fn,
        regrid_shape=regrid_shape,
        curvilinear_regrid_shape=curvilinear_regrid_shape,
        target_extent=target_extent,
        isel=isel,
        pass_regridded=True,
        resolve_curly_style_aliases_fn=resolve_curly_style_aliases_fn,
        extract_curly_vector_dataset_source_fn=extract_curly_vector_dataset_source_fn,
        prepare_dataset_style_field_fn=prepare_dataset_style_field_fn,
        gca_fn=gca_fn,
        prepare_inputs_fn=prepare_curly_vector_dataset_inputs_fn,
    )


def _curly_vector_from_arrays_impl(
    ax,
    x: Any,
    y: Any,
    u: Any,
    v: Any,
    *,
    regrid_shape: Any = None,
    curvilinear_regrid_shape: Any = None,
    target_extent: Any = None,
    resolve_curly_style_aliases_fn,
    asarray_fn,
    prepare_curly_vector_dataset_inputs_fn,
    collect_named_kwargs_fn,
    array_curly_vector_kwarg_names,
    array_curly_vector_fn,
    **kwargs: Any,
):
    style_aliases, forward_kwargs = _extract_curly_vector_kwargs(
        kwargs,
        array_curly_vector_kwarg_names=array_curly_vector_kwarg_names,
        collect_named_kwargs_fn=collect_named_kwargs_fn,
        func_name="_curly_vector_from_arrays_impl",
    )
    return _dispatch_plot_from_arrays(
        ax,
        x,
        y,
        u,
        v,
        style_aliases=style_aliases,
        forward_kwargs=forward_kwargs,
        target_fn=array_curly_vector_fn,
        regrid_shape=regrid_shape,
        curvilinear_regrid_shape=curvilinear_regrid_shape,
        target_extent=target_extent,
        pass_regridded=True,
        resolve_curly_style_aliases_fn=resolve_curly_style_aliases_fn,
        asarray_fn=asarray_fn,
        prepare_inputs_fn=prepare_curly_vector_dataset_inputs_fn,
    )
