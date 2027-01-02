"""Shared coordinate and field-normalization helpers for Skyborn plots."""

from __future__ import annotations

import sys
import warnings
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np

from .types import CoordinateShape, TargetDims

if TYPE_CHECKING:  # pragma: no cover
    import xarray as xr


_LON_AXIS_NAMES = frozenset({"lon", "longitude", "lons", "longitudes", "x", "glon", "nav_lon", "xlon"})
_LAT_AXIS_NAMES = frozenset({"lat", "latitude", "lats", "latitudes", "y", "glat", "nav_lat", "xlat"})
_LON_STANDARD_NAMES = frozenset({"longitude", "grid_longitude", "projection_x_coordinate"})
_LAT_STANDARD_NAMES = frozenset({"latitude", "grid_latitude", "projection_y_coordinate"})
_LON_UNIT_SUBSTRINGS = ("degrees_east", "degree_east", "degrees_e", "degree_e")
_LAT_UNIT_SUBSTRINGS = ("degrees_north", "degree_north", "degrees_n", "degree_n")
_PROJECTED_STANDARD_NAMES = frozenset({"projection_x_coordinate", "projection_y_coordinate"})
_PROJECTED_UNIT_TOKENS = frozenset(
    {
        "m",
        "meter",
        "meters",
        "metre",
        "metres",
        "km",
        "kilometer",
        "kilometers",
        "kilometre",
        "kilometres",
    }
)


def _classify_cf_axis_name_and_attrs(
    name: Any,
    attrs: Mapping[str, Any] | None = None,
) -> str | None:
    """Classify a dimension or coordinate as ``'lon'``, ``'lat'``, or ``None``."""
    text = str(name).strip().lower()
    if text in _LON_AXIS_NAMES or text.startswith(("lon", "glon")):
        return "lon"
    if text in _LAT_AXIS_NAMES or text.startswith(("lat", "glat")):
        return "lat"
    if isinstance(attrs, Mapping):
        axis = str(attrs.get("axis", "")).strip().upper()
        if axis == "X":
            return "lon"
        if axis == "Y":
            return "lat"
        std = str(attrs.get("standard_name", "")).strip().lower()
        if std in _LON_STANDARD_NAMES:
            return "lon"
        if std in _LAT_STANDARD_NAMES:
            return "lat"
        units = str(attrs.get("units", "")).strip().lower()
        if any(token in units for token in _LON_UNIT_SUBSTRINGS):
            return "lon"
        if any(token in units for token in _LAT_UNIT_SUBSTRINGS):
            return "lat"
    return None


def _resolve_da_axis_kind(da: Any, dim_name: Any) -> str | None:
    """Classify a DataArray dimension using its name and CF coordinate metadata."""
    attrs = getattr(da.coords[dim_name], "attrs", None) if dim_name in da.coords else None
    return _classify_cf_axis_name_and_attrs(dim_name, attrs)


def _find_curvilinear_aux_coords(
    da: Any,
    target_dims: tuple[Any, Any],
) -> tuple[Any, Any] | None:
    """Return matching 2D auxiliary ``(lon, lat)`` coordinates from ``da.coords`` if present."""
    target_dim_set = set(target_dims)
    lon_coord = None
    lat_coord = None
    for cname, cvar in da.coords.items():
        if getattr(cvar, "ndim", None) != 2 or set(cvar.dims) != target_dim_set:
            continue
        kind = _classify_cf_axis_name_and_attrs(cname, getattr(cvar, "attrs", None))
        if kind == "lon" and lon_coord is None:
            lon_coord = cvar
        elif kind == "lat" and lat_coord is None:
            lat_coord = cvar
        if lon_coord is not None and lat_coord is not None:
            break
    if lon_coord is None or lat_coord is None:
        return None
    lon_aligned = _transpose_dataarray_if_possible(lon_coord, target_dims)
    lat_aligned = _transpose_dataarray_if_possible(lat_coord, target_dims)
    return lon_aligned, lat_aligned


def _resolve_dataarray_2d_coords(
    da: Any,
    *,
    role: str = "data",
    allow_curvilinear: bool = True,
) -> tuple[Any, Any, Any, tuple[Any, Any], bool]:
    """Resolve 1D or 2D plotting coordinates and aligned ``(y, x)`` array from a DataArray.

    Returns ``(x_coord, y_coord, aligned_da, target_dims, is_curvilinear)``.
    """
    squeezed = _maybe_squeezed_dataarray(da)
    if squeezed is None:
        raise TypeError(f"{role} must be an xarray.DataArray")

    if squeezed.ndim != 2:
        remaining_dims = [dim for dim, size in squeezed.sizes.items() if size > 1]
        raise ValueError(
            f"{role} must resolve to a 2D DataArray after squeezing singleton dimensions; "
            f"got {squeezed.ndim}D with dims {tuple(squeezed.dims)} "
            f"(non-singleton dims: {remaining_dims})"
        )

    dim0, dim1 = squeezed.dims
    has_dim0_1d = dim0 in squeezed.coords and squeezed.coords[dim0].ndim == 1
    has_dim1_1d = dim1 in squeezed.coords and squeezed.coords[dim1].ndim == 1

    if has_dim0_1d and has_dim1_1d:
        k0 = _resolve_da_axis_kind(squeezed, dim0)
        k1 = _resolve_da_axis_kind(squeezed, dim1)
        has_cf_attrs = (
            _classify_cf_axis_name_and_attrs("", getattr(squeezed.coords[dim0], "attrs", None)) is not None
            and _classify_cf_axis_name_and_attrs("", getattr(squeezed.coords[dim1], "attrs", None))
            is not None
        )
        if allow_curvilinear and not has_cf_attrs:
            aux = _find_curvilinear_aux_coords(squeezed, (dim0, dim1))
            if aux is not None:
                lon_coord, lat_coord = aux
                return lon_coord, lat_coord, squeezed, (dim0, dim1), True
        if k0 == "lon" and k1 != "lon":
            y_dim, x_dim = dim1, dim0
            aligned = squeezed.transpose(y_dim, x_dim)
        else:
            y_dim, x_dim = dim0, dim1
            aligned = squeezed
        return (
            aligned.coords[x_dim],
            aligned.coords[y_dim],
            aligned,
            (y_dim, x_dim),
            False,
        )

    if allow_curvilinear:
        aux = _find_curvilinear_aux_coords(squeezed, (dim0, dim1))
        if aux is not None:
            lon_coord, lat_coord = aux
            return lon_coord, lat_coord, squeezed, (dim0, dim1), True

    missing_dims = [dim for dim, has_1d in ((dim0, has_dim0_1d), (dim1, has_dim1_1d)) if not has_1d]
    raise ValueError(
        f"{role} with dims {tuple(squeezed.dims)} lacks usable 1D coordinates for "
        f"{missing_dims} and has no matching 2D auxiliary lon/lat coordinates; "
        "attach coordinates to the DataArray or pass explicit x and y arrays."
    )


def _align_vector_companion_field(
    field: Any,
    *,
    role: str,
    target_dims: tuple[Any, Any],
    expected_shape: tuple[int, int],
    x_descending: bool,
    y_descending: bool,
) -> Any:
    """Align one optional companion scalar field (``color``/``linewidth``) to the vector grid."""
    if field is None or isinstance(field, str) or np.isscalar(field):
        return field

    da = _maybe_squeezed_dataarray(field)
    if da is not None:
        if da.ndim == 2:
            if set(da.dims) != set(target_dims):
                raise ValueError(f"{role} dims {tuple(da.dims)} do not match vector dims {target_dims}")
            if da.dims != target_dims:
                da = da.transpose(*target_dims)
            if da.shape != expected_shape:
                raise ValueError(f"{role} shape {da.shape} does not match vector shape {expected_shape}")
            if y_descending:
                da = da[::-1, :]
            if x_descending:
                da = da[:, ::-1]
            return da
        return da

    if not x_descending and not y_descending:
        return field

    matched, _ = _coerce_matching_plot_field(field, expected_shape)
    if matched is None:
        return field
    if y_descending:
        matched = matched[::-1, :]
    if x_descending:
        matched = matched[:, ::-1]
    return matched


def _resolve_vector_dataarray_pair(
    u: Any,
    v: Any,
    *,
    companion_fields: Mapping[str, Any] | None = None,
    role_u: str = "u",
    role_v: str = "v",
) -> tuple[Any, Any, Any, Any, dict[str, Any]]:
    """Resolve ``(x, y, u, v, aligned_companions)`` from two 2D vector DataArrays."""
    x_coord, y_coord, u_aligned, target_dims, is_curvilinear = _resolve_dataarray_2d_coords(u, role=role_u)

    v_squeezed = _maybe_squeezed_dataarray(v)
    if v_squeezed is None:
        raise TypeError(f"{role_v} must be an xarray.DataArray")
    if v_squeezed.ndim != 2:
        remaining_dims = [dim for dim, size in v_squeezed.sizes.items() if size > 1]
        raise ValueError(
            f"{role_v} must resolve to a 2D DataArray after squeezing singleton dimensions; "
            f"got {v_squeezed.ndim}D with dims {tuple(v_squeezed.dims)} "
            f"(non-singleton dims: {remaining_dims})"
        )
    if set(v_squeezed.dims) != set(target_dims):
        raise ValueError(
            f"{role_v} dims {tuple(v_squeezed.dims)} do not match {role_u} dims "
            f"{target_dims}; 2D vector inputs must live on the same grid"
        )
    v_aligned = v_squeezed if v_squeezed.dims == target_dims else v_squeezed.transpose(*target_dims)
    if u_aligned.shape != v_aligned.shape:
        raise ValueError(
            f"{role_u} shape {u_aligned.shape} and {role_v} shape {v_aligned.shape} "
            f"do not match for dims {target_dims}"
        )

    if not is_curvilinear:
        for dim in target_dims:
            if dim in v_aligned.coords and v_aligned.coords[dim].ndim == 1:
                u_c = _filled_float_array(u_aligned.coords[dim].data)
                v_c = _filled_float_array(v_aligned.coords[dim].data)
                if u_c.shape != v_c.shape or not np.allclose(u_c, v_c, equal_nan=True):
                    raise ValueError(
                        f"{role_u} and {role_v} have mismatched coordinate values along dimension {dim!r}"
                    )
    else:
        v_aux = _find_curvilinear_aux_coords(v_aligned, target_dims)
        if v_aux is not None:
            u_lon = _filled_float_array(x_coord.data)
            u_lat = _filled_float_array(y_coord.data)
            v_lon = _filled_float_array(v_aux[0].data)
            v_lat = _filled_float_array(v_aux[1].data)
            if u_lon.shape != v_lon.shape or not np.allclose(u_lon, v_lon, equal_nan=True):
                raise ValueError(
                    f"{role_u} and {role_v} have mismatched 2D longitude coordinates for dims {target_dims}"
                )
            if u_lat.shape != v_lat.shape or not np.allclose(u_lat, v_lat, equal_nan=True):
                raise ValueError(
                    f"{role_u} and {role_v} have mismatched 2D latitude coordinates for dims {target_dims}"
                )

    x_descending = False
    y_descending = False
    if not is_curvilinear:
        x_vals = _axis_as_floating_array(x_coord)
        y_vals = _axis_as_floating_array(y_coord)
        if x_vals.size > 1 and x_vals[0] > x_vals[-1]:
            x_coord = x_coord[::-1]
            u_aligned = u_aligned[:, ::-1]
            v_aligned = v_aligned[:, ::-1]
            x_descending = True
        if y_vals.size > 1 and y_vals[0] > y_vals[-1]:
            y_coord = y_coord[::-1]
            u_aligned = u_aligned[::-1, :]
            v_aligned = v_aligned[::-1, :]
            y_descending = True

    aligned_companions: dict[str, Any] = {}
    if companion_fields:
        expected_shape = (int(u_aligned.shape[0]), int(u_aligned.shape[1]))
        for key, value in companion_fields.items():
            aligned_companions[key] = _align_vector_companion_field(
                value,
                role=key,
                target_dims=target_dims,
                expected_shape=expected_shape,
                x_descending=x_descending,
                y_descending=y_descending,
            )

    return x_coord, y_coord, u_aligned, v_aligned, aligned_companions


def _is_xarray_dataarray(value: Any) -> bool:
    """Return whether *value* is an ``xarray.DataArray`` without eager import."""
    xr_mod = sys.modules.get("xarray")
    dataarray_cls = getattr(xr_mod, "DataArray", None)
    return dataarray_cls is not None and isinstance(value, dataarray_cls)


def _filled_float_array(values: Any) -> np.ndarray:
    """Return a plain float array with masked values replaced by NaN."""
    if np.ma.isMaskedArray(values):
        array = np.ma.asarray(values, dtype=float)
        return np.asarray(array.filled(np.nan), dtype=float)
    return np.asarray(values, dtype=float)


_filled_scalar_field_array = _filled_float_array


def _subset_ready_array(value: Any) -> np.ndarray:
    """Normalize one array so it can be subset safely by retained points."""
    if np.ma.isMaskedArray(value):
        array = np.ma.asarray(value)
        if np.issubdtype(array.dtype, np.bool_):
            return np.asarray(array.filled(False), dtype=bool)
        if np.issubdtype(array.dtype, np.integer):
            return np.asarray(
                np.ma.asarray(array, dtype=float).filled(np.nan),
                dtype=float,
            )
        fill_value = np.nan if np.issubdtype(array.dtype, np.number) else None
        return np.asarray(array.filled(fill_value))
    return np.asarray(value)


def _maybe_squeezed_dataarray(value: Any) -> xr.DataArray | None:
    """Return a squeezed DataArray or ``None`` for non-xarray inputs."""
    if not _is_xarray_dataarray(value):
        return None
    return value.squeeze(drop=True)


def _transpose_dataarray_if_possible(value: Any, target_dims: TargetDims) -> Any:
    """Align a DataArray to the target plotting dimension order when possible."""
    da = _maybe_squeezed_dataarray(value)
    if da is None or target_dims is None or da.ndim != len(target_dims):
        return da if da is not None else value
    if da.dims == target_dims or set(da.dims) != set(target_dims):
        return da
    return da.transpose(*target_dims)


def _align_dataarray_fields(
    x: Any,
    y: Any,
    *fields: Any,
) -> tuple[Any, ...]:
    """Transpose 2D ``xarray.DataArray`` fields from ``(x_dim, y_dim)`` to ``(y_dim, x_dim)``."""
    if _is_xarray_dataarray(x) and _is_xarray_dataarray(y) and x.ndim == 1 and y.ndim == 1:
        x_dim = x.dims[0]
        y_dim = y.dims[0]
        if x_dim != y_dim:
            source_dims = (x_dim, y_dim)
            target_dims = (y_dim, x_dim)
            return tuple(
                field.transpose(*target_dims)
                if (_is_xarray_dataarray(field) and field.ndim == 2 and field.dims == source_dims)
                else field
                for field in fields
            )
    return fields


def _normalized_field_array(value: Any, target_dims: TargetDims = None) -> np.ndarray:
    """Return one style or mask field as an ndarray in plotting dimension order."""
    value = _transpose_dataarray_if_possible(value, target_dims)
    if _is_xarray_dataarray(value):
        value = value.data
    return _subset_ready_array(value)


def _infer_grid_from_reference(
    value: Any,
    grid_shape: CoordinateShape,
    target_dims: TargetDims,
) -> bool:
    """Infer whether 1D x/y should be expanded to a grid from companion fields."""
    if value is None:
        return False
    try:
        array = _normalized_field_array(value, target_dims=target_dims)
    except ValueError:
        return False
    return array.ndim == 2 and array.shape == grid_shape


def _normalize_coordinates(
    x: Any,
    y: Any,
    *,
    reference_fields: tuple[Any, ...],
) -> tuple[np.ndarray, np.ndarray, CoordinateShape, bool, TargetDims]:
    """Normalize paired points or grid coordinates into a plotting form."""
    x_obj = _maybe_squeezed_dataarray(x)
    y_obj = _maybe_squeezed_dataarray(y)

    target_dims: TargetDims = None
    if x_obj is not None and y_obj is not None and x_obj.ndim == y_obj.ndim == 2:
        y_obj = _transpose_dataarray_if_possible(y_obj, tuple(x_obj.dims))
        target_dims = tuple(x_obj.dims)
    elif x_obj is not None and y_obj is not None and x_obj.ndim == y_obj.ndim == 1:
        target_dims = (y_obj.dims[0], x_obj.dims[0])

    x_values = _filled_float_array(x_obj.data if x_obj is not None else x)
    y_values = _filled_float_array(y_obj.data if y_obj is not None else y)

    if x_values.ndim == 2 or y_values.ndim == 2:
        if x_values.ndim != 2 or y_values.ndim != 2:
            raise ValueError("x and y must both be 1D or both be 2D")
        if x_values.shape != y_values.shape:
            raise ValueError("2D x and y coordinates must have the same shape")
        return x_values, y_values, x_values.shape, True, target_dims

    if x_values.ndim != 1 or y_values.ndim != 1:
        raise ValueError("x and y must each be 1D or 2D arrays")

    grid_shape = (int(y_values.size), int(x_values.size))
    grid_like = x_values.size != y_values.size or (
        target_dims is not None and target_dims[0] != target_dims[1]
    )
    if not grid_like:
        grid_like = any(
            _infer_grid_from_reference(field, grid_shape, target_dims) for field in reference_fields
        )

    if grid_like:
        x_grid, y_grid = np.meshgrid(x_values, y_values, indexing="xy")
        return x_grid, y_grid, grid_shape, True, target_dims

    return x_values, y_values, x_values.shape, False, target_dims


def _normalize_selection_mask(
    *,
    where: Any,
    mask: Any,
    candidate_shape: CoordinateShape,
    target_dims: TargetDims,
) -> np.ndarray:
    """Return the boolean candidate-selection mask in plotting coordinate order."""
    if where is not None and mask is not None:
        raise ValueError("Use only one of 'where' or 'mask'")

    selector = where if where is not None else mask
    if selector is None:
        return np.ones(candidate_shape, dtype=bool)

    selector = _transpose_dataarray_if_possible(selector, target_dims)
    if _is_xarray_dataarray(selector):
        selector = selector.data

    explicit_masked: np.ndarray | None = None
    if np.ma.isMaskedArray(selector):
        explicit_masked = np.asarray(np.ma.getmaskarray(selector), dtype=bool)

    selector_array = _subset_ready_array(selector)
    if selector_array.shape != candidate_shape:
        raise ValueError(
            f"Selection mask shape {selector_array.shape} must match candidate shape {candidate_shape}"
        )

    if np.issubdtype(selector_array.dtype, np.bool_):
        result = np.asarray(selector_array, dtype=bool)
    elif np.issubdtype(selector_array.dtype, np.number):
        finite = np.isfinite(selector_array)
        result = finite & (selector_array != 0)
    else:
        result = np.asarray(selector_array, dtype=bool)

    if explicit_masked is not None:
        result = result & ~explicit_masked
    return result


def _axis_as_floating_array(values: Any) -> np.ndarray:
    """Return a floating ndarray preserving sub-float64 precision (e.g. float32)."""
    if _is_xarray_dataarray(values):
        values = values.data
    if np.ma.isMaskedArray(values):
        masked = np.ma.asarray(values)
        if np.issubdtype(masked.dtype, np.floating):
            return np.asarray(masked.filled(np.nan), dtype=masked.dtype)
        return np.asarray(
            np.ma.asarray(masked, dtype=float).filled(np.nan),
            dtype=float,
        )
    raw = np.asarray(values)
    if np.issubdtype(raw.dtype, np.floating):
        return raw
    return np.asarray(raw, dtype=float)


def _axis_coordinate_1d(values: Any, axis_name: str) -> np.ndarray | None:
    values = _axis_as_floating_array(values)
    if values.ndim == 1:
        return values
    if values.ndim != 2:
        return None
    if axis_name == "x":
        return values[0, :]
    if axis_name == "y":
        return values[:, 0]
    raise ValueError(f"Unsupported axis_name {axis_name!r}")


def _axis_is_uniform(values: Any, rtol: float = 1e-6, atol: float = 1e-10) -> bool:
    raw = _axis_as_floating_array(values)
    src_dtype = raw.dtype
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 3:
        return True
    diffs = np.diff(arr)
    if not np.all(np.isfinite(diffs)):
        return False
    reference = float(np.nanmedian(diffs))
    tolerance = max(float(atol), abs(reference) * float(rtol))
    if np.issubdtype(src_dtype, np.floating):
        src_eps = float(np.finfo(src_dtype).eps)
        if src_eps > float(np.finfo(np.float64).eps):
            max_abs = float(np.max(np.abs(arr)))
            tolerance = max(tolerance, 4.0 * src_eps * max(max_abs, abs(reference)))
    return bool(np.all(np.abs(diffs - reference) <= tolerance))


def _extract_source_crs(ax: Any, transform: Any) -> Any:
    """Return the source Cartopy CRS associated with *transform* on *ax*, if any."""
    if transform is not None:
        if hasattr(transform, "source_projection"):
            return transform.source_projection
        inner_a = getattr(transform, "_a", None)
        if inner_a is not None and hasattr(inner_a, "source_projection"):
            return inner_a.source_projection
        if hasattr(transform, "proj4_params") or hasattr(transform, "is_geographic"):
            return transform
        if transform is getattr(ax, "transData", None):
            return getattr(ax, "projection", None)
        return None
    return getattr(ax, "projection", None)


def _is_geographic_crs(crs: Any) -> bool:
    """Return whether a Cartopy CRS uses geographic degree coordinates."""
    if crs is None:
        return False
    is_geo = getattr(crs, "is_geographic", None)
    if is_geo is True:
        return True
    is_geodetic = getattr(crs, "is_geodetic", None)
    if callable(is_geodetic):
        try:
            is_geodetic_flag = bool(is_geodetic())
        except (AttributeError, RuntimeError, TypeError, ValueError):
            is_geodetic_flag = False
        if is_geodetic_flag:
            return True
    proj4 = getattr(crs, "proj4_params", None)
    if isinstance(proj4, dict):
        proj = str(proj4.get("proj", "")).lower()
        if proj in {"latlong", "longlat", "lonlat", "latlon"}:
            return True
        if proj == "eqc":
            to_meter = proj4.get("to_meter")
            if to_meter is not None:
                try:
                    to_meter_val = float(to_meter)
                except (TypeError, ValueError):
                    to_meter_val = 0.0
                if to_meter_val > 1.0:
                    return True
        if proj == "ob_tran" and str(proj4.get("o_proj", "")).lower() in {
            "latlong",
            "longlat",
            "lonlat",
            "latlon",
        }:
            return True
    return False


def _is_geographic_transform(ax: Any, transform: Any) -> bool:
    """Return whether plotting coordinates represent geographic degrees."""
    return _is_geographic_crs(_extract_source_crs(ax, transform))


def _has_projected_cf_metadata(coord: Any) -> bool:
    """Return True when *coord* carries CF projected coordinate or linear unit metadata."""
    attrs = getattr(coord, "attrs", None)
    if not isinstance(attrs, Mapping):
        return False
    std = str(attrs.get("standard_name", "")).strip().lower()
    if std in _PROJECTED_STANDARD_NAMES:
        return True
    units = str(attrs.get("units", "")).strip().lower()
    return units in _PROJECTED_UNIT_TOKENS


def _has_geographic_cf_metadata(coord: Any) -> bool:
    """Return True when *coord* carries CF geographic degree metadata."""
    attrs = getattr(coord, "attrs", None)
    if not isinstance(attrs, Mapping):
        return False
    geo_attrs = {key: attrs[key] for key in ("standard_name", "units") if key in attrs}
    if not geo_attrs:
        return False
    return _classify_cf_axis_name_and_attrs("", geo_attrs) in {"lon", "lat"}


def _finite_minmax(values: Any) -> tuple[float, float] | None:
    """Return ``(min, max)`` across finite elements of *values*, or ``None`` if none exist."""
    try:
        arr = _filled_float_array(values)
    except (TypeError, ValueError):
        return None
    if arr.size == 0:
        return None
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return None
    return float(np.min(finite)), float(np.max(finite))


def _warn_if_missing_geoaxes_transform(
    ax: Any,
    x: Any,
    y: Any,
    transform: Any,
    *,
    func_name: str,
    stacklevel: int = 3,
) -> bool:
    """Emit a ``UserWarning`` when degree-like inputs omit ``transform`` on projected GeoAxes."""
    if transform is not None:
        return False
    projection = getattr(ax, "projection", None)
    if projection is None or _is_geographic_crs(projection):
        return False
    if _has_projected_cf_metadata(x) or _has_projected_cf_metadata(y):
        return False
    x_bounds = _finite_minmax(x)
    y_bounds = _finite_minmax(y)
    if x_bounds is None or y_bounds is None:
        return False
    has_geo_cf = _has_geographic_cf_metadata(x) or _has_geographic_cf_metadata(y)
    in_degree_range = (
        x_bounds[0] >= -360.0 and x_bounds[1] <= 360.0 and y_bounds[0] >= -90.0 and y_bounds[1] <= 90.0
    )
    if not (has_geo_cf or in_degree_range):
        return False
    proj_name = type(projection).__name__
    warnings.warn(
        f"{func_name}() received degree-like coordinates on a projected {proj_name} GeoAxes "
        "without a 'transform' argument; coordinates will be interpreted in axes projection units "
        "(axes.transData). Pass transform=ccrs.PlateCarree() for geographic lon/lat degrees, "
        "or pass transform=ax.projection (or transform=ax.transData) to silence this warning "
        "for projected coordinates.",
        UserWarning,
        stacklevel=stacklevel,
    )
    return True


def _warn_if_assumed_plate_carree_transform(
    ax: Any,
    transform: Any,
    *,
    func_name: str,
    stacklevel: int = 3,
) -> bool:
    """Emit a compatibility ``UserWarning`` when ``transform=None`` assumes ``PlateCarree()`` on projected GeoAxes."""
    if transform is not None:
        return False
    projection = getattr(ax, "projection", None)
    if projection is None or _is_geographic_crs(projection):
        return False
    proj_name = type(projection).__name__
    warnings.warn(
        f"{func_name}() received no 'transform' argument on a projected {proj_name} GeoAxes; "
        "transform=ccrs.PlateCarree() is currently assumed for backward compatibility. "
        "Pass transform=ccrs.PlateCarree() explicitly to silence this warning and match "
        "other Cartopy GeoAxes APIs.",
        UserWarning,
        stacklevel=stacklevel,
    )
    return True


def _unwrap_longitudes_2d(lon2d: Any) -> np.ndarray:
    """Continuously unwrap 2D geographic longitudes across columns and rows."""
    arr = np.asarray(lon2d, dtype=float)
    work = np.atleast_2d(arr).copy()
    if work.size == 0:
        return work.reshape(arr.shape)

    if np.all(np.isfinite(work)):
        if work.shape[0] > 1:
            work[:, 0] = np.unwrap(work[:, 0], period=360.0)
        if work.shape[1] > 1:
            work = np.unwrap(work, axis=1, period=360.0)
        return work.reshape(arr.shape)

    ny = work.shape[0]
    for row in range(ny):
        valid = np.isfinite(work[row])
        if np.count_nonzero(valid) > 1:
            work[row, valid] = np.unwrap(work[row, valid], period=360.0)

    last_valid_row: int | None = None
    for row in range(ny):
        valid = np.isfinite(work[row])
        if not np.any(valid):
            continue
        if last_valid_row is not None:
            ref = work[last_valid_row]
            overlap = valid & np.isfinite(ref)
            if np.any(overlap):
                delta = float(np.median(work[row, overlap] - ref[overlap]))
            else:
                delta = float(np.median(work[row, valid]) - np.median(ref[np.isfinite(ref)]))
            shift = -360.0 * np.round(delta / 360.0)
            if shift != 0.0:
                work[row, valid] += shift
        last_valid_row = row
    return work.reshape(arr.shape)


def _cell_edges_from_axis(
    values: Any,
    *,
    bounds: tuple[float, float] | None = None,
) -> np.ndarray:
    """Return inferred cell edges for one center-coordinate axis."""
    axis = np.asarray(values, dtype=float)
    if axis.ndim != 1 or axis.size == 0:
        raise ValueError("Cell edges require a non-empty 1D axis")

    edges = np.empty(axis.size + 1, dtype=float)
    if axis.size == 1:
        center = float(axis[0])
        edges[0] = center - 0.5
        edges[1] = center + 0.5
    else:
        midpoints = 0.5 * (axis[:-1] + axis[1:])
        edges[1:-1] = midpoints
        edges[0] = axis[0] - 0.5 * (axis[1] - axis[0])
        edges[-1] = axis[-1] + 0.5 * (axis[-1] - axis[-2])

    if bounds is not None:
        lower, upper = float(bounds[0]), float(bounds[1])
        edges = np.clip(edges, lower, upper)
    return edges


def _rectilinear_cell_edges(
    x: Any,
    y: Any,
    *,
    y_bounds: tuple[float, float] | None = None,
    unwrap_x: bool = False,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return cell edges for 1D or meshgrid-like rectilinear coordinates."""
    x_values = np.asarray(x, dtype=float)
    y_values = np.asarray(y, dtype=float)
    x_axis = _axis_coordinate_1d(x_values, "x")
    y_axis = _axis_coordinate_1d(y_values, "y")
    if x_axis is None or y_axis is None:
        return None

    if x_values.ndim == 2 and not np.allclose(x_values, x_axis[np.newaxis, :], equal_nan=True):
        return None
    if y_values.ndim == 2 and not np.allclose(y_values, y_axis[:, np.newaxis], equal_nan=True):
        return None

    if unwrap_x and x_axis.size >= 3:
        x_finite = np.isfinite(x_axis)
        if np.count_nonzero(x_finite) >= 3:
            x_axis = x_axis.copy()
            x_axis[x_finite] = np.unwrap(x_axis[x_finite], period=360.0)

    return (
        _cell_edges_from_axis(x_axis),
        _cell_edges_from_axis(y_axis, bounds=y_bounds),
    )


def _center_grid_to_corner_grid(values: Any) -> np.ndarray:
    """Infer cell-corner coordinates from a 2D grid of cell-center coordinates."""
    array = np.asarray(values, dtype=float)
    if array.ndim != 2 or array.size == 0:
        raise ValueError("Corner inference requires a non-empty 2D center grid")

    ny, nx = array.shape
    padded = np.empty((ny + 2, nx + 2), dtype=float)
    padded[1:-1, 1:-1] = array

    if nx > 1:
        padded[1:-1, 0] = 2.0 * array[:, 0] - array[:, 1]
        padded[1:-1, -1] = 2.0 * array[:, -1] - array[:, -2]
    else:
        padded[1:-1, 0] = array[:, 0]
        padded[1:-1, -1] = array[:, 0]

    if ny > 1:
        padded[0, 1:-1] = 2.0 * array[0, :] - array[1, :]
        padded[-1, 1:-1] = 2.0 * array[-1, :] - array[-2, :]
    else:
        padded[0, 1:-1] = array[0, :]
        padded[-1, 1:-1] = array[0, :]

    if ny > 1 and nx > 1:
        padded[0, 0] = 3.0 * array[0, 0] - array[0, 1] - array[1, 0]
        padded[0, -1] = 3.0 * array[0, -1] - array[0, -2] - array[1, -1]
        padded[-1, 0] = 3.0 * array[-1, 0] - array[-1, 1] - array[-2, 0]
        padded[-1, -1] = 3.0 * array[-1, -1] - array[-1, -2] - array[-2, -1]
    elif nx > 1:
        padded[0, 0] = 2.0 * array[0, 0] - array[0, 1]
        padded[0, -1] = 2.0 * array[0, -1] - array[0, -2]
        padded[-1, 0] = padded[0, 0]
        padded[-1, -1] = padded[0, -1]
    elif ny > 1:
        padded[0, 0] = 2.0 * array[0, 0] - array[1, 0]
        padded[-1, 0] = 2.0 * array[-1, 0] - array[-2, 0]
        padded[0, -1] = padded[0, 0]
        padded[-1, -1] = padded[-1, 0]
    else:
        padded[0, 0] = array[0, 0]
        padded[0, -1] = array[0, 0]
        padded[-1, 0] = array[0, 0]
        padded[-1, -1] = array[0, 0]

    return 0.25 * (padded[:-1, :-1] + padded[1:, :-1] + padded[:-1, 1:] + padded[1:, 1:])


def _scatter_cell_geometry(
    x: Any,
    y: Any,
    *,
    geographic: bool = False,
) -> dict[str, np.ndarray] | None:
    """Return cell geometry metadata for rectilinear or curvilinear grids."""
    lat_bounds = (-90.0, 90.0) if geographic else None
    rectilinear_edges = _rectilinear_cell_edges(
        x,
        y,
        y_bounds=lat_bounds,
        unwrap_x=geographic,
    )
    if rectilinear_edges is not None:
        x_edges, y_edges = rectilinear_edges
        return {
            "kind": np.asarray("rectilinear"),
            "x_edges": x_edges,
            "y_edges": y_edges,
        }

    x_values = np.asarray(x, dtype=float)
    y_values = np.asarray(y, dtype=float)
    if x_values.ndim != 2 or y_values.ndim != 2 or x_values.shape != y_values.shape:
        return None

    if geographic:
        x_values = _unwrap_longitudes_2d(x_values)
    x_corners = _center_grid_to_corner_grid(x_values)
    y_corners = _center_grid_to_corner_grid(y_values)
    if lat_bounds is not None:
        y_corners = np.clip(y_corners, lat_bounds[0], lat_bounds[1])

    return {
        "kind": np.asarray("curvilinear"),
        "x_corners": x_corners,
        "y_corners": y_corners,
    }


def _coerce_matching_plot_field(
    values: Any,
    expected_shape: CoordinateShape,
) -> tuple[np.ndarray | None, bool]:
    """Return a 2D scalar field when the input matches the vector-grid shape."""
    if values is None or isinstance(values, str) or np.isscalar(values):
        return None, False

    if _is_xarray_dataarray(values):
        values = values.data
    if np.ma.isMaskedArray(values):
        shape = values.shape
        ndim = values.ndim
    else:
        array = np.asarray(values)
        shape = array.shape
        ndim = array.ndim
        values = array
    if shape == expected_shape:
        return _filled_float_array(values), True
    return None, ndim >= 2


def _extract_meshgrid_axes(x: Any, y: Any) -> tuple[np.ndarray, np.ndarray]:
    x_values = _axis_as_floating_array(x)
    y_values = _axis_as_floating_array(y)

    if x_values.ndim == 1 and y_values.ndim == 1:
        return x_values, y_values

    if x_values.ndim != 2 or y_values.ndim != 2:
        raise ValueError("allow_non_uniform_grid requires 1D axes or meshgrid-like 2D x/y coordinates")
    if x_values.shape != y_values.shape:
        raise ValueError("2D x and y coordinates must have the same shape")

    x_axis = x_values[0, :]
    y_axis = y_values[:, 0]
    if not np.allclose(x_values, x_axis[np.newaxis, :], equal_nan=True):
        raise ValueError("2D x coordinates must be meshgrid-like when allow_non_uniform_grid=True")
    if not np.allclose(y_values, y_axis[:, np.newaxis], equal_nan=True):
        raise ValueError("2D y coordinates must be meshgrid-like when allow_non_uniform_grid=True")
    return x_axis, y_axis


def _normalize_regular_grid_orientation(
    x: Any,
    y: Any,
    u: Any,
    v: Any,
    color: Any = None,
    linewidth: Any = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Any, Any]:
    """Normalize descending rectilinear axes to ascending order."""
    try:
        x_axis, y_axis = _extract_meshgrid_axes(x, y)
    except ValueError:
        return x, y, u, v, color, linewidth

    u_values = _filled_float_array(u)
    v_values = _filled_float_array(v)
    expected_shape = (y_axis.size, x_axis.size)
    if u_values.shape != expected_shape or v_values.shape != expected_shape:
        return x, y, u, v, color, linewidth

    color_field, _ = _coerce_matching_plot_field(color, expected_shape)
    linewidth_field, _ = _coerce_matching_plot_field(linewidth, expected_shape)

    x_norm = x_axis
    y_norm = y_axis
    u_norm = u_values
    v_norm = v_values

    if x_norm.size > 1 and x_norm[0] > x_norm[-1]:
        x_norm = x_norm[::-1]
        u_norm = u_norm[:, ::-1]
        v_norm = v_norm[:, ::-1]
        if color_field is not None:
            color_field = color_field[:, ::-1]
        if linewidth_field is not None:
            linewidth_field = linewidth_field[:, ::-1]

    if y_norm.size > 1 and y_norm[0] > y_norm[-1]:
        y_norm = y_norm[::-1]
        u_norm = u_norm[::-1, :]
        v_norm = v_norm[::-1, :]
        if color_field is not None:
            color_field = color_field[::-1, :]
        if linewidth_field is not None:
            linewidth_field = linewidth_field[::-1, :]

    if color_field is not None:
        color = color_field
    if linewidth_field is not None:
        linewidth = linewidth_field

    return x_norm, y_norm, u_norm, v_norm, color, linewidth


def _filled_array_preserving_float32(values: Any) -> np.ndarray:
    """Return a plain float ndarray (preserving float32) with masks filled to NaN."""
    if np.ma.isMaskedArray(values):
        dtype = np.float32 if values.dtype == np.float32 else float
        return np.asarray(np.ma.asarray(values, dtype=dtype).filled(np.nan), dtype=dtype)
    arr = np.asarray(values)
    if arr.dtype in (np.float32, np.float64):
        return arr
    return np.asarray(arr, dtype=float)
