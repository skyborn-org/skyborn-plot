"""Adapters for geographic raster grids (rectilinear, reduced Gaussian, HEALPix) and Cartopy projections."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from .._shared.coords import (
    _filled_float_array,
    _maybe_squeezed_dataarray,
    _resolve_da_axis_kind,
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
    proj_id = str(params.get("proj", "")).strip().lower()
    if type(proj).__name__ == "PlateCarree":
        if proj_id == "eqc" and params.get("pm") is None:
            return "plate_carree", [float(params.get("lon_0", 0.0))], "PlateCarree"
        if proj_id == "latlong" and params.get("lon_0") is None:
            return "plate_carree", [float(params.get("pm", 0.0))], "PlateCarree"

    if params.get("pm") is not None:
        return None

    globe = getattr(proj, "globe", None)
    lon_0 = float(params.get("lon_0", 0.0))
    x_0 = float(params.get("x_0", 0.0))
    y_0 = float(params.get("y_0", 0.0))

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
        raise ValueError(f"data shape {values.shape} does not match (len(lat), len(lon)) = ({nlat}, {nlon})")
    return lon_arr, lat_arr, np.ascontiguousarray(values, dtype=np.float64)


def _gauss_legendre_latitudes_deg(n_rings: int, *, north_to_south: bool) -> np.ndarray:
    nodes, _ = np.polynomial.legendre.leggauss(n_rings)
    lats = np.degrees(np.arcsin(np.clip(nodes, -1.0, 1.0)))
    return np.ascontiguousarray(lats[::-1] if north_to_south else lats, dtype=np.float64)


def _extract_attr_or_coord(da: Any, key: str) -> Any:
    if key in getattr(da, "attrs", ()):
        val = da.attrs[key]
        if val is not None:
            return val
    if key in getattr(da, "coords", ()):
        return da.coords[key].values
    return None


def _resolve_crs_var(da: Any) -> Any:
    """Resolve the CF grid-mapping coordinate referenced by ``da.attrs['grid_mapping']``, falling back to ``crs``."""
    coords = getattr(da, "coords", None)
    if not coords:
        return None
    gm_raw = getattr(da, "attrs", {}).get("grid_mapping")
    if isinstance(gm_raw, str):
        gm_name = gm_raw.strip()
        if gm_name:
            if gm_name in coords:
                return coords[gm_name]
            first_token = gm_name.split()[0].rstrip(":")
            if first_token in coords:
                return coords[first_token]
    if "crs" in coords:
        return coords["crs"]
    return None


def _first_present(mapping: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def _extract_reduced_gg_bounds(
    *sources: Mapping[str, Any],
) -> tuple[Any, Any, Any, Any]:
    """Extract paired ``(lat_first, lat_last, lon_first, lon_last)`` from spec, GRIB attrs, and CRS attrs."""
    lat_pair: tuple[Any, Any] | None = None
    lon_pair: tuple[Any, Any] | None = None
    lon_first_only: Any = None
    for src in sources:
        if not src:
            continue
        if lat_pair is None:
            lf = _first_present(src, "lat_first", "GRIB_latitudeOfFirstGridPointInDegrees")
            ll = _first_present(src, "lat_last", "GRIB_latitudeOfLastGridPointInDegrees")
            if lf is not None and ll is not None:
                lat_pair = (lf, ll)
        if lon_pair is None:
            of = _first_present(src, "lon_first_deg", "lon_first", "GRIB_longitudeOfFirstGridPointInDegrees")
            ol = _first_present(src, "lon_last", "GRIB_longitudeOfLastGridPointInDegrees")
            if of is not None and ol is not None:
                lon_pair = (of, ol)
            elif of is not None and lon_first_only is None:
                lon_first_only = of
    lat_first, lat_last = lat_pair if lat_pair is not None else (None, None)
    if lon_pair is not None:
        lon_first, lon_last = lon_pair
        # Respect a higher-priority single-key lon_first override without borrowing a mismatched lon_last.
        if lon_first_only is not None:
            lon_first, lon_last = lon_first_only, None
    else:
        lon_first, lon_last = lon_first_only, None
    return lat_first, lat_last, lon_first, lon_last


def _coerce_reduced_gg_inputs(
    values: Any,
    pl: Any = None,
    latitudes: Any = None,
    *,
    grid_spec: Mapping[str, Any] | None = None,
    lon_first_deg: float | None = None,
    lon_span_deg: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Normalize reduced Gaussian inputs from arrays, ``gribx.grid_spec()``, or CF/GRIB DataArray."""
    explicit_spec = dict(grid_spec) if grid_spec is not None else {}
    if isinstance(values, Mapping) and "values" in values:
        explicit_spec = {**values, **explicit_spec}
        values = values["values"]

    da = _maybe_squeezed_dataarray(values)
    da_attrs: Mapping[str, Any] = {}
    crs_attrs: Mapping[str, Any] = {}
    da_spec: Mapping[str, Any] = {}
    if da is not None:
        da_attrs = getattr(da, "attrs", {}) or {}
        crs_var = _resolve_crs_var(da)
        if crs_var is not None:
            crs_attrs = getattr(crs_var, "attrs", {}) or {}
        if isinstance(da_attrs.get("grid_spec"), Mapping):
            da_spec = dict(da_attrs["grid_spec"])
        values_arr = _filled_float_array(da.data)
    else:
        values_arr = _filled_float_array(values)

    spec = explicit_spec if explicit_spec else da_spec
    if spec:
        family = str(spec.get("family", "")).strip().lower()
        if family and family != "reduced_gg":
            raise ValueError(f"Expected grid_spec family='reduced_gg', got {family!r}")

    # Precedence: explicit caller args > explicit grid_spec > da/GRIB attrs > crs attrs > da.attrs['grid_spec']
    if pl is None and explicit_spec:
        pl = explicit_spec.get("pl")
    if latitudes is None and explicit_spec:
        latitudes = explicit_spec.get("latitudes")

    if da is not None:
        if pl is None:
            pl = _extract_attr_or_coord(da, "pl")
        if pl is None:
            pl = _extract_attr_or_coord(da, "GRIB_pl")
        if pl is None and "pl" in crs_attrs and crs_attrs["pl"] is not None:
            pl = crs_attrs["pl"]
        if latitudes is None:
            latitudes = _extract_attr_or_coord(da, "latitudes")

    if pl is None and da_spec:
        pl = da_spec.get("pl")
    if latitudes is None and da_spec:
        latitudes = da_spec.get("latitudes")

    if pl is None:
        raise ValueError(
            "pl array (points per Gaussian latitude ring) is required "
            "(expected pl=, grid_spec['pl'], da.attrs['GRIB_pl'], or crs.attrs['pl'])"
        )
    pl_arr = np.ascontiguousarray(np.asarray(pl, dtype=np.int64))
    if pl_arr.ndim != 1 or pl_arr.size == 0:
        raise ValueError("pl must be a non-empty 1D integer array")

    lat_first, lat_last, lon_first, lon_last = _extract_reduced_gg_bounds(
        explicit_spec, da_attrs, crs_attrs, da_spec
    )
    if lon_first_deg is not None:
        lon_first_val = _float_no_bool(lon_first_deg, "lon_first_deg")
    elif lon_first is not None:
        lon_first_val = _float_no_bool(lon_first, "lon_first")
    else:
        lon_first_val = 0.0

    if lon_span_deg is not None:
        lon_span_val = _float_no_bool(lon_span_deg, "lon_span_deg")
    else:
        lon_span_val = 360.0
        if lon_last is not None and lon_first is not None:
            dlon_total = abs(_float_no_bool(lon_last, "lon_last") - _float_no_bool(lon_first, "lon_first"))
            min_ring_pts = max(1, int(np.min(pl_arr)))
            max_ring_step = 360.0 / float(min_ring_pts)
            # Treat grids whose closed-open span covers a full 360-degree circle as global;
            # only shrink lon_span_val when the domain is genuinely regional.
            if 0.0 < dlon_total < 350.0 and (dlon_total + max_ring_step) < 359.0:
                lon_span_val = dlon_total

    if latitudes is None:
        north_to_south = True
        if lat_first is not None and lat_last is not None:
            north_to_south = _float_no_bool(lat_first, "lat_first") >= _float_no_bool(lat_last, "lat_last")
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
    if _is_bool_like(raw):
        return "nested" if bool(raw) else "ring"
    text = str(raw).strip().lower()
    if text in {"nest", "nested"}:
        return "nested"
    if text == "ring":
        return "ring"
    raise ValueError(f"Unsupported HEALPix ordering {raw!r}; expected 'ring' or 'nested'")


def _extract_healpix_ordering_from_attrs(attrs: Mapping[str, Any]) -> str | None:
    for key in ("indexing_scheme", "healpix_order", "ordering", "order", "GRIB_orderingConvention"):
        if key in attrs and attrs[key] is not None:
            return _normalize_healpix_ordering(attrs[key])
    for key in ("nest", "nested", "healpix_nest"):
        if key in attrs and attrs[key] is not None:
            raw = attrs[key]
            if _is_bool_like(raw):
                return "nested" if bool(raw) else "ring"
            text = str(raw).strip().lower()
            if text in {"true", "1", "nest", "nested"}:
                return "nested"
            if text in {"false", "0", "ring"}:
                return "ring"
            raise ValueError(f"Unsupported HEALPix {key!r} value {raw!r}; expected bool, 'ring', or 'nested'")
    return None


def _extract_healpix_nside_from_attrs(attrs: Mapping[str, Any], *, allow_level: bool = False) -> int | None:
    for key in ("healpix_nside", "nside", "GRIB_Nside"):
        if key in attrs and attrs[key] is not None:
            return _int_no_bool(attrs[key], "nside")
    if allow_level:
        for key in ("refinement_level", "healpix_level"):
            if key in attrs and attrs[key] is not None:
                lvl = _int_no_bool(attrs[key], key)
                if lvl < 0:
                    raise ValueError(f"{key} must be non-negative, got {lvl}")
                return 1 << lvl
    return None


def _coerce_healpix_inputs(
    values: Any,
    nside: int | None = None,
    ordering: str | None = None,
    *,
    grid_spec: Mapping[str, Any] | None = None,
) -> tuple[np.ndarray, int, str]:
    """Normalize HEALPix inputs from arrays, ``gribx.grid_spec()``, or CF-1.8/GRIB DataArray."""
    explicit_spec = dict(grid_spec) if grid_spec is not None else {}
    if isinstance(values, Mapping) and "values" in values:
        explicit_spec = {**values, **explicit_spec}
        values = values["values"]

    da = _maybe_squeezed_dataarray(values)
    da_attrs: Mapping[str, Any] = {}
    crs_attrs: Mapping[str, Any] = {}
    da_spec: Mapping[str, Any] = {}
    if da is not None:
        da_attrs = getattr(da, "attrs", {}) or {}
        crs_var = _resolve_crs_var(da)
        if crs_var is not None:
            crs_attrs = getattr(crs_var, "attrs", {}) or {}
        if isinstance(da_attrs.get("grid_spec"), Mapping):
            da_spec = dict(da_attrs["grid_spec"])
        values_arr = _filled_float_array(da.data)
    else:
        values_arr = _filled_float_array(values)

    spec = explicit_spec if explicit_spec else da_spec
    if spec:
        family = str(spec.get("family", "")).strip().lower()
        if family and family != "healpix":
            raise ValueError(f"Expected grid_spec family='healpix', got {family!r}")

    # Precedence: explicit caller args > explicit grid_spec > crs attrs > da/GRIB attrs > da.attrs['grid_spec']
    if explicit_spec:
        if nside is None and explicit_spec.get("nside") is not None:
            nside = _int_no_bool(explicit_spec["nside"], "nside")
        if ordering is None:
            ordering = _extract_healpix_ordering_from_attrs(explicit_spec)

    if crs_attrs:
        if nside is None:
            gname = str(crs_attrs.get("grid_mapping_name", "")).strip().lower()
            nside = _extract_healpix_nside_from_attrs(crs_attrs, allow_level=("healpix" in gname))
        if ordering is None:
            ordering = _extract_healpix_ordering_from_attrs(crs_attrs)

    if da_attrs:
        if nside is None:
            nside = _extract_healpix_nside_from_attrs(da_attrs)
        if ordering is None:
            ordering = _extract_healpix_ordering_from_attrs(da_attrs)

    if da_spec:
        if nside is None and da_spec.get("nside") is not None:
            nside = _int_no_bool(da_spec["nside"], "nside")
        if ordering is None:
            ordering = _extract_healpix_ordering_from_attrs(da_spec)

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
    if ordering is None:
        raise ValueError(
            "HEALPix ordering could not be determined from metadata "
            "(expected 'indexing_scheme', 'healpix_order', 'ordering', 'nest'/'nested', "
            "or 'GRIB_orderingConvention'); pass ordering='ring' or ordering='nested' explicitly."
        )
    ord_str = _normalize_healpix_ordering(ordering)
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
        da_attrs = getattr(da, "attrs", {}) or {}
        crs_var = _resolve_crs_var(da)
        crs_attrs = getattr(crs_var, "attrs", {}) or {} if crs_var is not None else {}
        da_spec = da_attrs.get("grid_spec") if isinstance(da_attrs.get("grid_spec"), Mapping) else {}
        da_spec_family = str(da_spec.get("family", "")).strip().lower() if da_spec else ""

        if (
            da_attrs.get("pl") is not None
            or "pl" in da.coords
            or da_attrs.get("GRIB_pl") is not None
            or crs_attrs.get("pl") is not None
            or str(da_attrs.get("GRIB_gridType", "")).strip().lower() == "reduced_gg"
            or str(crs_attrs.get("grid_type", "")).strip().lower() == "reduced_gg"
            or da_spec_family == "reduced_gg"
        ):
            return "reduced_gg"

        if (
            da_attrs.get("healpix_nside") is not None
            or da_attrs.get("nside") is not None
            or da_attrs.get("GRIB_Nside") is not None
            or str(da_attrs.get("GRIB_gridType", "")).strip().lower() == "healpix"
            or da_spec_family == "healpix"
        ):
            return "healpix"
        if crs_attrs:
            gname = str(crs_attrs.get("grid_mapping_name", "")).strip().lower()
            if (
                "healpix" in gname
                or crs_attrs.get("healpix_nside") is not None
                or crs_attrs.get("nside") is not None
            ):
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
    raise ValueError("Unable to infer geographic grid kind; pass (lon, lat), pl=, nside=, or grid_spec=")
