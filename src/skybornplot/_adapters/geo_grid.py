"""Adapters for geographic raster grids (rectilinear, reduced Gaussian, HEALPix) and Cartopy projections."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from .._shared.coords import (
    _filled_float_array,
    _maybe_squeezed_dataarray,
)
from .._shared.optional import GEO_INSTALL_COMMAND, import_optional_dependency
from .._shared.style import _is_bool_like

_WGS84_A = 6378137.0
_WGS84_F = 1.0 / 298.257223563
_WGS84_E = math.sqrt(_WGS84_F * (2.0 - _WGS84_F))
_GRS80_F = 1.0 / 298.257222101
_GRS80_E = math.sqrt(_GRS80_F * (2.0 - _GRS80_F))


def _float_no_bool(value: Any, name: str) -> float:
    if _is_bool_like(value):
        raise ValueError(f"{name} must be numeric, not bool")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite")
    return out


def _int_no_bool(value: Any, name: str) -> int:
    if _is_bool_like(value):
        raise ValueError(f"{name} must be a positive integer, not bool")
    if isinstance(value, (float, np.floating)) and not float(value).is_integer():
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return int(value)


def _extract_ellipsoid(
    proj4_params: Mapping[str, Any], globe: Any, *, default_wgs84: bool
) -> tuple[float, float] | None:
    """Extract semi-major axis ``a`` and first eccentricity ``e`` from Cartopy proj4/globe metadata."""
    r_raw = proj4_params.get("R")
    if r_raw is not None:
        radius = float(r_raw)
        if not math.isfinite(radius) or radius <= 0.0:
            return None
        return radius, 0.0

    a_raw = proj4_params.get("a")
    if a_raw is None and globe is not None:
        a_raw = getattr(globe, "semimajor_axis", None)
    a = float(a_raw) if a_raw is not None else _WGS84_A
    if not math.isfinite(a) or a <= 0.0:
        return None

    b_raw = proj4_params.get("b")
    if b_raw is None and globe is not None:
        b_raw = getattr(globe, "semiminor_axis", None)
    if b_raw is not None:
        b = float(b_raw)
        if not math.isfinite(b) or b <= 0.0 or b > a:
            return None
        if abs(b - a) <= 1e-9:
            return a, 0.0
        ratio = b / a
        return a, math.sqrt(max(0.0, 1.0 - ratio * ratio))

    es_raw = proj4_params.get("es")
    if es_raw is not None:
        es = float(es_raw)
        if not math.isfinite(es) or es < 0.0 or es >= 1.0:
            return None
        return a, math.sqrt(es)

    f_raw = proj4_params.get("f")
    rf_raw = proj4_params.get("rf")
    if f_raw is None and rf_raw is None and globe is not None:
        f_raw = getattr(globe, "flattening", None)
    if f_raw is not None:
        f = float(f_raw)
        if not math.isfinite(f) or f < 0.0 or f >= 1.0:
            return None
        return (a, 0.0) if f == 0.0 else (a, math.sqrt(f * (2.0 - f)))
    if rf_raw is not None:
        rf = float(rf_raw)
        if not math.isfinite(rf) or rf < 0.0:
            return None
        if rf == 0.0:
            return a, 0.0
        f = 1.0 / rf
        if f >= 1.0:
            return None
        return a, math.sqrt(f * (2.0 - f))

    ellps = str(proj4_params.get("ellps") or getattr(globe, "ellipse", "") or "").strip().upper()
    if ellps == "WGS84":
        return a, _WGS84_E
    if ellps == "GRS80":
        return a, _GRS80_E
    if ellps in {"SPHERE", "NORMAL_SPHERE"}:
        return a, 0.0
    if ellps:
        return None
    if default_wgs84:
        return a, _WGS84_E
    return a, 0.0


def _extract_projection_spec(axes: Any) -> tuple[str, list[float], str] | None:
    """Return ``(builtin_name, params, label)`` when *axes* uses a supported fast Rust projection."""
    proj = getattr(axes, "projection", None)
    if proj is None:
        return "plate_carree", [0.0], "cartesian"

    params = getattr(proj, "proj4_params", None)
    if not isinstance(params, Mapping):
        return None
    if params.get("pm") is not None:
        return None

    proj_id = str(params.get("proj", "")).strip().lower()
    globe = getattr(proj, "globe", None)
    lon_0 = float(params.get("lon_0", 0.0))
    x_0 = float(params.get("x_0", 0.0))
    y_0 = float(params.get("y_0", 0.0))

    if proj_id == "eqc" and type(proj).__name__ == "PlateCarree":
        return "plate_carree", [lon_0], "PlateCarree"

    if proj_id == "merc":
        ellip = _extract_ellipsoid(params, globe, default_wgs84=True)
        if ellip is None:
            return None
        a, e = ellip
        if "lat_ts" in params:
            phi_ts = math.radians(float(params["lat_ts"]))
            s = e * math.sin(phi_ts)
            k_0 = math.cos(phi_ts) / math.sqrt(max(1e-15, 1.0 - s * s))
        else:
            k_0 = float(params.get("k_0", 1.0))
        return "mercator", [lon_0, k_0, a, e, x_0, y_0], "Mercator"

    if proj_id == "stere":
        lat_0 = float(params.get("lat_0", 0.0))
        if abs(abs(lat_0) - 90.0) > 1e-9:
            return None
        ellip = _extract_ellipsoid(params, globe, default_wgs84=True)
        if ellip is None:
            return None
        a, e = ellip
        k_0 = float(params.get("k_0", 1.0))
        lat_ts = float(params["lat_ts"]) if "lat_ts" in params else float("nan")
        name = "north_polar_stereo" if lat_0 > 0.0 else "south_polar_stereo"
        label = "NorthPolarStereo" if lat_0 > 0.0 else "SouthPolarStereo"
        return name, [lon_0, a, e, k_0, lat_ts, x_0, y_0], label

    if proj_id == "lcc":
        if "lat_1" not in params:
            return None
        ellip = _extract_ellipsoid(params, globe, default_wgs84=True)
        if ellip is None:
            return None
        a, e = ellip
        lat_0 = float(params.get("lat_0", 0.0))
        lat_1 = float(params["lat_1"])
        lat_2 = float(params.get("lat_2", lat_1))
        return (
            "lambert_conformal",
            [lon_0, lat_0, lat_1, lat_2, a, e, x_0, y_0],
            "LambertConformal",
        )

    if proj_id == "robin":
        ellip = _extract_ellipsoid(params, globe, default_wgs84=False)
        if ellip is None:
            return None
        a, e = ellip
        if e != 0.0:
            return None
        return "robinson", [lon_0, a, x_0, y_0], "Robinson"

    if proj_id == "moll":
        ellip = _extract_ellipsoid(params, globe, default_wgs84=False)
        if ellip is None:
            return None
        a, e = ellip
        if e != 0.0:
            return None
        return "mollweide", [lon_0, a, x_0, y_0], "Mollweide"

    if proj_id == "ortho":
        alpha = float(params.get("alpha", 0.0))
        if alpha != 0.0:
            return None
        ellip = _extract_ellipsoid(params, globe, default_wgs84=False)
        if ellip is None:
            return None
        a, e = ellip
        lat_0 = float(params.get("lat_0", 0.0))
        return "orthographic", [lon_0, lat_0, a, e, x_0, y_0], "Orthographic"

    return None


def _compute_lonlat_grid_cartopy(
    axes: Any,
    extent: tuple[float, float, float, float],
    width: int,
    height: int,
    *,
    target_crs: Any = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute `(height, width)` target-CRS pixel centers using Cartopy fallback."""
    ccrs = import_optional_dependency(
        "cartopy.crs",
        feature="Cartopy coordinate grid projection support",
        install_command=GEO_INSTALL_COMMAND,
    )

    dst_crs = ccrs.PlateCarree() if target_crs is None else target_crs
    x0, y0, x1, y1 = extent
    xs = x0 + (np.arange(width, dtype=np.float64) + 0.5) * ((x1 - x0) / width)
    ys = y0 + (np.arange(height, dtype=np.float64) + 0.5) * ((y1 - y0) / height)
    xx, yy = np.meshgrid(xs, ys)
    pts = dst_crs.transform_points(axes.projection, xx, yy)
    lon_grid = np.ascontiguousarray(pts[..., 0], dtype=np.float64)
    lat_grid = np.ascontiguousarray(pts[..., 1], dtype=np.float64)
    # Mask exterior points where PROJ clamps/wraps inverse coordinates outside the projection domain.
    rt = axes.projection.transform_points(dst_crs, lon_grid, lat_grid)
    tol = 0.75 * max(abs(x1 - x0) / width, abs(y1 - y0) / height)
    invalid = (
        ~np.isfinite(lon_grid)
        | ~np.isfinite(lat_grid)
        | ~np.isfinite(rt[..., 0])
        | ~np.isfinite(rt[..., 1])
        | (np.hypot(rt[..., 0] - xx, rt[..., 1] - yy) > tol)
    )
    if np.any(invalid):
        lon_grid[invalid] = np.nan
        lat_grid[invalid] = np.nan
    return lon_grid, lat_grid


def _resolve_da_axis_kind(da: Any, dim_name: Any) -> str | None:
    text = str(dim_name).strip().lower()
    if text in {"lon", "longitude", "lons", "longitudes", "x", "glon"} or text.startswith(("lon", "glon")):
        return "lon"
    if text in {"lat", "latitude", "lats", "latitudes", "y", "glat"} or text.startswith(("lat", "glat")):
        return "lat"
    if dim_name in da.coords:
        attrs = getattr(da.coords[dim_name], "attrs", {})
        axis = str(attrs.get("axis", "")).strip().upper()
        if axis == "X":
            return "lon"
        if axis == "Y":
            return "lat"
        std = str(attrs.get("standard_name", "")).strip().lower()
        if std == "longitude":
            return "lon"
        if std == "latitude":
            return "lat"
        units = str(attrs.get("units", "")).strip().lower()
        if "degrees_east" in units:
            return "lon"
        if "degrees_north" in units:
            return "lat"
    return None


def _coerce_rectilinear_inputs(
    data: Any,
    lon: Any = None,
    lat: Any = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Normalize rectilinear `(lon, lat, data)` inputs from NumPy, MaskedArray, or xarray.DataArray."""
    transposed_by_dims = False
    da = _maybe_squeezed_dataarray(data)
    if da is not None:
        if da.ndim != 2:
            raise ValueError(f"Expected 2D DataArray after squeezing, got shape {da.shape}")
        k0 = _resolve_da_axis_kind(da, da.dims[0])
        k1 = _resolve_da_axis_kind(da, da.dims[1])
        if (k0 == "lon" and k1 != "lon") or (k1 == "lat" and k0 != "lat"):
            lon_dim, lat_dim = da.dims[0], da.dims[1]
            transposed_by_dims = True
        else:
            lat_dim, lon_dim = da.dims[0], da.dims[1]
        if lat is None and lat_dim in da.coords:
            lat = da.coords[lat_dim].values
        if lon is None and lon_dim in da.coords:
            lon = da.coords[lon_dim].values
        values = _filled_float_array(da.data)
        if transposed_by_dims:
            values = values.T
    else:
        values = _filled_float_array(data)
        if values.ndim != 2:
            raise ValueError(f"data must be 2D, got shape {values.shape}")

    if lon is None or lat is None:
        raise ValueError("lon and lat coordinates must be provided for rectilinear data")

    lon_arr = np.ascontiguousarray(_filled_float_array(lon), dtype=np.float64)
    lat_arr = np.ascontiguousarray(_filled_float_array(lat), dtype=np.float64)
    if lon_arr.ndim != 1 or lat_arr.ndim != 1:
        raise ValueError("lon and lat must be 1D coordinate arrays")

    nlat, nlon = int(lat_arr.size), int(lon_arr.size)
    if not transposed_by_dims and values.shape == (nlon, nlat) and nlon != nlat:
        values = values.T
    if values.shape != (nlat, nlon):
        raise ValueError(
            f"data shape {values.shape} does not match (len(lat), len(lon)) = ({nlat}, {nlon})"
        )
    return lon_arr, lat_arr, np.ascontiguousarray(values, dtype=np.float64)


def _gauss_legendre_latitudes_deg(n_rings: int, *, north_to_south: bool) -> np.ndarray:
    nodes, _ = np.polynomial.legendre.leggauss(n_rings)
    lats = np.degrees(np.arcsin(np.clip(nodes, -1.0, 1.0)))
    return np.ascontiguousarray(lats[::-1] if north_to_south else lats, dtype=np.float64)


def _extract_attr_or_coord(da: Any, key: str) -> Any:
    if key in getattr(da, "attrs", ()):
        return da.attrs[key]
    if key in getattr(da, "coords", ()):
        return da.coords[key].values
    return None


def _coerce_reduced_gg_inputs(
    values: Any,
    pl: Any = None,
    latitudes: Any = None,
    *,
    grid_spec: Mapping[str, Any] | None = None,
    lon_first_deg: float = 0.0,
    lon_span_deg: float = 360.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Normalize reduced Gaussian inputs from arrays, ``gribx.grid_spec()``, or CF DataArray."""
    spec = dict(grid_spec) if grid_spec is not None else {}
    if isinstance(values, Mapping) and "values" in values:
        spec = {**values, **spec}
        values = values["values"]

    da = _maybe_squeezed_dataarray(values)
    if da is not None:
        if pl is None:
            pl = _extract_attr_or_coord(da, "pl")
        if latitudes is None:
            latitudes = _extract_attr_or_coord(da, "latitudes")
        if not spec and isinstance(da.attrs.get("grid_spec"), Mapping):
            spec = dict(da.attrs["grid_spec"])
        values_arr = _filled_float_array(da.data)
    else:
        values_arr = _filled_float_array(values)

    lon_first_val = _float_no_bool(lon_first_deg, "lon_first_deg")
    lon_span_val = _float_no_bool(lon_span_deg, "lon_span_deg")

    if spec:
        family = str(spec.get("family", "")).strip().lower()
        if family and family != "reduced_gg":
            raise ValueError(f"Expected grid_spec family='reduced_gg', got {family!r}")
        if pl is None:
            pl = spec.get("pl")
        if latitudes is None:
            latitudes = spec.get("latitudes")
        if "lon_first" in spec:
            lon_first_val = _float_no_bool(spec["lon_first"], "lon_first")
        if "lon_first_deg" in spec:
            lon_first_val = _float_no_bool(spec["lon_first_deg"], "lon_first_deg")
        if "lon_last" in spec and "lon_first" in spec:
            # Handle closed-open GRIB longitude ranges cleanly when explicitly < 360 deg.
            dlon_total = abs(
                _float_no_bool(spec["lon_last"], "lon_last")
                - _float_no_bool(spec["lon_first"], "lon_first")
            )
            if 0.0 < dlon_total < 350.0:
                lon_span_val = dlon_total

    if pl is None:
        raise ValueError("pl array (points per Gaussian latitude ring) is required")
    pl_arr = np.ascontiguousarray(np.asarray(pl, dtype=np.int64))
    if pl_arr.ndim != 1 or pl_arr.size == 0:
        raise ValueError("pl must be a non-empty 1D integer array")

    if latitudes is None:
        north_to_south = True
        if "lat_first" in spec and "lat_last" in spec:
            north_to_south = _float_no_bool(spec["lat_first"], "lat_first") >= _float_no_bool(
                spec["lat_last"], "lat_last"
            )
        lat_arr = _gauss_legendre_latitudes_deg(int(pl_arr.size), north_to_south=north_to_south)
    else:
        lat_arr = np.ascontiguousarray(_filled_float_array(latitudes), dtype=np.float64)

    if values_arr.ndim != 1:
        values_arr = np.ravel(values_arr)
    return (
        np.ascontiguousarray(values_arr, dtype=np.float64),
        pl_arr,
        lat_arr,
        lon_first_val,
        lon_span_val,
    )


def _normalize_healpix_ordering(raw: Any) -> str:
    text = str(raw).strip().lower()
    if text in {"nest", "nested"}:
        return "nested"
    if text == "ring":
        return "ring"
    raise ValueError(f"Unsupported HEALPix ordering {raw!r}; expected 'ring' or 'nested'")


def _coerce_healpix_inputs(
    values: Any,
    nside: int | None = None,
    ordering: str | None = None,
    *,
    grid_spec: Mapping[str, Any] | None = None,
) -> tuple[np.ndarray, int, str]:
    """Normalize HEALPix inputs from arrays, ``gribx.grid_spec()``, or CF-1.8 DataArray."""
    spec = dict(grid_spec) if grid_spec is not None else {}
    if isinstance(values, Mapping) and "values" in values:
        spec = {**values, **spec}
        values = values["values"]

    da = _maybe_squeezed_dataarray(values)
    if da is not None:
        if not spec and isinstance(da.attrs.get("grid_spec"), Mapping):
            spec = dict(da.attrs["grid_spec"])
        crs_var = da.coords.get("crs") if "crs" in da.coords else None
        if crs_var is not None:
            attrs = getattr(crs_var, "attrs", {})
            if nside is None and "healpix_nside" in attrs:
                nside = _int_no_bool(attrs["healpix_nside"], "nside")
            if nside is None and "nside" in attrs:
                nside = _int_no_bool(attrs["nside"], "nside")
            if ordering is None and "healpix_order" in attrs:
                ordering = str(attrs["healpix_order"])
            if ordering is None and "ordering" in attrs:
                ordering = str(attrs["ordering"])
        if nside is None and "nside" in da.attrs:
            nside = _int_no_bool(da.attrs["nside"], "nside")
        if ordering is None:
            for key in ("ordering", "indexing_scheme", "healpix_order"):
                if key in da.attrs:
                    ordering = str(da.attrs[key])
                    break
        values_arr = _filled_float_array(da.data)
    else:
        values_arr = _filled_float_array(values)

    if spec:
        family = str(spec.get("family", "")).strip().lower()
        if family and family != "healpix":
            raise ValueError(f"Expected grid_spec family='healpix', got {family!r}")
        if nside is None and "nside" in spec:
            nside = _int_no_bool(spec["nside"], "nside")
        if ordering is None and "ordering" in spec:
            ordering = str(spec["ordering"])

    if values_arr.ndim != 1:
        values_arr = np.ravel(values_arr)

    if nside is None:
        n_cells = int(values_arr.size)
        if n_cells < 12 or n_cells % 12 != 0:
            raise ValueError("Unable to infer nside from HEALPix array length; pass nside explicitly")
        side_sq = n_cells // 12
        cand = math.isqrt(side_sq)
        if cand * cand != side_sq:
            raise ValueError("Unable to infer integer nside from HEALPix array length")
        nside = cand

    nside_val = _int_no_bool(nside, "nside")
    ord_str = _normalize_healpix_ordering("ring" if ordering is None else ordering)
    return np.ascontiguousarray(values_arr, dtype=np.float64), nside_val, ord_str


def _detect_geo_grid_kind(
    data: Any,
    *,
    lon: Any = None,
    lat: Any = None,
    pl: Any = None,
    nside: int | None = None,
    grid_spec: Mapping[str, Any] | None = None,
) -> str:
    """Infer ``'rectilinear'``, ``'reduced_gg'``, or ``'healpix'`` for unified ``geo_raster``."""
    if grid_spec is not None and "family" in grid_spec:
        family = str(grid_spec["family"]).strip().lower()
        if family in {"reduced_gg", "healpix"}:
            return family
    if pl is not None:
        return "reduced_gg"
    if nside is not None:
        return "healpix"
    da = _maybe_squeezed_dataarray(data)
    if da is not None:
        if "pl" in da.attrs or "pl" in da.coords:
            return "reduced_gg"
        if "healpix_nside" in da.attrs or "nside" in da.attrs:
            return "healpix"
        crs_var = da.coords.get("crs") if "crs" in da.coords else None
        if crs_var is not None:
            gname = str(getattr(crs_var, "attrs", {}).get("grid_mapping_name", "")).lower()
            if "healpix" in gname:
                return "healpix"
        if da.ndim == 2:
            return "rectilinear"
    if lon is not None and lat is not None:
        return "rectilinear"
    arr = np.asarray(data)
    if arr.ndim == 2:
        return "rectilinear"
    if arr.ndim == 1 and arr.size >= 12 and arr.size % 12 == 0:
        cand = math.isqrt(arr.size // 12)
        if cand * cand == arr.size // 12:
            return "healpix"
    raise ValueError(
        "Unable to infer geographic grid kind; pass (lon, lat), pl=, nside=, or grid_spec="
    )
