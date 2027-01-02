"""Grid-preparation helpers for Skyborn curly-vector plotting."""

from __future__ import annotations

import numpy as np

from .._shared.coords import (
    _coerce_matching_plot_field,
    _filled_scalar_field_array,
)
from .._shared.optional import SKYBORN_INSTALL_COMMAND, import_optional_dependency


def _normalize_regrid_shape(regrid_shape):
    if np.isscalar(regrid_shape):
        size = max(int(np.asarray(regrid_shape).item()), 2)
        return size, size
    nx, ny = regrid_shape
    return max(int(nx), 2), max(int(ny), 2)


def _normalize_density_pair(density):
    if density is None or isinstance(density, (bool, np.bool_)):
        raise ValueError(f"density must be positive and finite, got {density!r}")
    raw = np.asarray(density)
    if raw.dtype == np.bool_:
        raise ValueError(f"density must be positive and finite, got {density!r}")
    if raw.dtype == object and any(item is None or isinstance(item, (bool, np.bool_)) for item in raw.flat):
        raise ValueError(f"density must be positive and finite, got {density!r}")
    try:
        density_pair = np.broadcast_to(np.asarray(raw, dtype=float), 2)
    except (TypeError, ValueError) as err:
        raise ValueError("density must be a scalar or a length-2 sequence") from err
    dx, dy = float(density_pair[0]), float(density_pair[1])
    if not (np.isfinite(dx) and np.isfinite(dy)) or dx <= 0.0 or dy <= 0.0:
        raise ValueError(f"density must be positive and finite, got {density!r}")
    return dx, dy


def _is_curvilinear_grid(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim != 2 or y.ndim != 2:
        return False
    if x.shape != y.shape:
        raise ValueError("2D x and y coordinates must have matching shapes")

    x_mesh = np.broadcast_to(x[0, :], x.shape)
    y_mesh = np.broadcast_to(y[:, 0][:, None], y.shape)
    return not (np.allclose(x, x_mesh, equal_nan=True) and np.allclose(y, y_mesh, equal_nan=True))


def _default_curvilinear_regrid_shape(x, density):
    density_x, density_y = _normalize_density_pair(density)
    ny_src, nx_src = np.asarray(x).shape
    nx = min(nx_src, max(24, int(np.clip(round(72.0 * density_x), 24, 144))))
    ny = min(ny_src, max(18, int(np.clip(round(56.0 * density_y), 18, 112))))
    return nx, ny


def _is_geographic_curvilinear_grid(x, y=None) -> bool:
    """Return whether curvilinear coordinates look like geographic degrees."""
    lon2d = np.asarray(x, dtype=float)
    lon_finite = np.isfinite(lon2d)
    if not np.any(lon_finite):
        return False
    lon_vals = lon2d[lon_finite]
    if float(np.min(lon_vals)) < -360.0 - 1e-6 or float(np.max(lon_vals)) > 360.0 + 1e-6:
        return False
    if y is not None:
        lat2d = np.asarray(y, dtype=float)
        lat_finite = np.isfinite(lat2d)
        if not np.any(lat_finite):
            return False
        lat_vals = lat2d[lat_finite]
        if float(np.min(lat_vals)) < -90.0 - 1e-6 or float(np.max(lat_vals)) > 90.0 + 1e-6:
            return False
    return True


def _unwrap_curvilinear_longitudes(lon2d):
    lon_arr = np.asarray(lon2d, dtype=float)
    if not _is_geographic_curvilinear_grid(lon_arr):
        return lon_arr.copy()

    lon_work = np.atleast_2d(lon_arr).copy()
    ny, nx = lon_work.shape
    finite = np.isfinite(lon_work)
    if np.all(finite):
        if nx > 1:
            lon_work = np.unwrap(lon_work, period=360.0, axis=1)
        if ny > 1:
            row_diffs = np.median(np.diff(lon_work, axis=0), axis=1)
            step_shifts = -360.0 * np.round(row_diffs / 360.0)
            if np.any(step_shifts != 0.0):
                row_shifts = np.empty(ny, dtype=float)
                row_shifts[0] = 0.0
                np.cumsum(step_shifts, out=row_shifts[1:])
                lon_work = lon_work + row_shifts[:, np.newaxis]
        return lon_work.reshape(lon_arr.shape)

    ref_row = np.full(nx, np.nan, dtype=float)
    ref_valid = np.zeros(nx, dtype=bool)
    has_ref = False
    for row in range(ny):
        row_finite = finite[row]
        finite_count = int(np.count_nonzero(row_finite))
        if finite_count == 0:
            continue
        if finite_count > 1:
            lon_work[row, row_finite] = np.unwrap(lon_work[row, row_finite], period=360.0)
        if has_ref:
            overlap = row_finite & ref_valid
            if np.any(overlap):
                delta = float(np.median(lon_work[row, overlap] - ref_row[overlap]))
            else:
                delta = float(np.median(lon_work[row, row_finite]) - np.median(ref_row[ref_valid]))
            shift = -360.0 * round(delta / 360.0)
            if shift != 0.0:
                lon_work[row, row_finite] += shift
        ref_row[row_finite] = lon_work[row, row_finite]
        ref_valid |= row_finite
        has_ref = True

    return lon_work.reshape(lon_arr.shape)


def _build_curvilinear_target_grid(x, y, target_shape, *, unwrap: bool | None = None):
    nx, ny = _normalize_regrid_shape(target_shape)
    lon2d = np.asarray(x, dtype=float)
    lat2d = np.asarray(y, dtype=float)
    finite = np.isfinite(lon2d) & np.isfinite(lat2d)
    if not np.any(finite):
        raise ValueError("Curvilinear x/y coordinates contain no finite points")

    should_unwrap = _is_geographic_curvilinear_grid(lon2d, lat2d) if unwrap is None else bool(unwrap)
    lon_work = _unwrap_curvilinear_longitudes(lon2d) if should_unwrap else lon2d
    lon1d = np.linspace(float(np.nanmin(lon_work[finite])), float(np.nanmax(lon_work[finite])), nx)
    lat1d = np.linspace(float(np.nanmin(lat2d[finite])), float(np.nanmax(lat2d[finite])), ny)
    return lon1d, lat1d


def _rcm2rgrid_fields(lat2d, lon2d, fields, lat1d, lon1d):
    rcm2rgrid = import_optional_dependency(
        "skyborn.interp",
        attr="rcm2rgrid",
        dependency="skyborn.interp.rcm2rgrid",
        reason="Curvilinear vector support requires skyborn.interp.rcm2rgrid",
        install_command=SKYBORN_INSTALL_COMMAND,
    )

    field_stack = np.asarray(
        [np.asarray(field, dtype=float) for field in fields],
        dtype=float,
    )
    regridded = rcm2rgrid(
        np.asarray(lat2d, dtype=float),
        np.asarray(lon2d, dtype=float),
        field_stack,
        np.asarray(lat1d, dtype=float),
        np.asarray(lon1d, dtype=float),
        msg=np.nan,
        meta=False,
    )
    regridded = np.asarray(regridded, dtype=float)
    if regridded.ndim == 2:
        regridded = regridded[np.newaxis, :, :]
    return [regridded[idx] for idx in range(regridded.shape[0])]


def _maybe_as_scalar_field(value, expected_shape):
    return _coerce_matching_plot_field(value, expected_shape)[0]


def _regrid_curvilinear_vectors(x, y, u, v, *scalars, target_shape, unwrap_longitudes: bool | None = None):
    lon2d = np.asarray(x, dtype=float)
    lat2d = np.asarray(y, dtype=float)
    should_unwrap = (
        _is_geographic_curvilinear_grid(lon2d, lat2d)
        if unwrap_longitudes is None
        else bool(unwrap_longitudes)
    )
    lon_work = _unwrap_curvilinear_longitudes(lon2d) if should_unwrap else lon2d
    lon1d, lat1d = _build_curvilinear_target_grid(lon_work, lat2d, target_shape, unwrap=False)
    regridded_fields = _rcm2rgrid_fields(lat2d, lon_work, (u, v, *scalars), lat1d, lon1d)
    u_reg, v_reg, *scalar_regs = regridded_fields
    return (lon1d, lat1d, u_reg, v_reg, *scalar_regs)


def _prepare_source_vector_grid(x, y, u, v, scalars=()):
    x = _filled_scalar_field_array(x)
    y = _filled_scalar_field_array(y)
    u = _filled_scalar_field_array(u)
    v = _filled_scalar_field_array(v)
    scalar_list = [_filled_scalar_field_array(s) for s in scalars]

    if x.ndim == 2:
        x = x[0, :]
    if y.ndim == 2:
        y = y[:, 0]

    if x.ndim != 1 or y.ndim != 1:
        raise ValueError("Cartopy projection regridding requires 1D or meshgrid x/y coordinates")

    if u.shape != (len(y), len(x)) or v.shape != (len(y), len(x)):
        raise ValueError("u and v must match the source y/x grid shape for projection regridding")

    if len(x) > 1 and x[0] > x[-1]:
        x = x[::-1]
        u = u[:, ::-1]
        v = v[:, ::-1]
        scalar_list = [s[:, ::-1] for s in scalar_list]

    if len(y) > 1 and y[0] > y[-1]:
        y = y[::-1]
        u = u[::-1, :]
        v = v[::-1, :]
        scalar_list = [s[::-1, :] for s in scalar_list]

    if _grid_spans_full_longitude(x) and not _has_cyclic_longitude_endpoint(x):
        x_base = x.copy()
        x, u = _append_cyclic_column(x_base, u)
        _, v = _append_cyclic_column(x_base, v)
        scalar_list = [_append_cyclic_column(x_base, s)[1] for s in scalar_list]

    return x, y, u, v, scalar_list


def _grid_spans_full_longitude(x, period=360.0):
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return False
    period_f = abs(float(period))
    spacing = float(np.nanmedian(np.diff(x)))
    span = float(x[-1] - x[0] + spacing)
    tol = max(abs(spacing) * 1.5, period_f * (5.0 / 360.0))
    return bool(np.isfinite(span) and abs(abs(span) - period_f) <= tol)


def _has_cyclic_longitude_endpoint(x, period=360.0):
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return False

    period_f = abs(float(period))
    spacing = float(np.nanmedian(np.diff(x)))
    tolerance = max(1e-6, abs(spacing) * 1e-3)
    span = float(x[-1] - x[0])
    return bool(np.isfinite(span) and abs(abs(span) - period_f) <= tolerance)


def _resolve_cyclic_x_axis(x, cyclic_x: bool) -> tuple[bool, float]:
    """Resolve ``(is_closed_endpoint, period_x)`` for degree, radian, or generic cyclic x."""
    x_arr = np.asarray(x, dtype=float)
    if not cyclic_x or x_arr.size < 2:
        return False, 360.0
    if _has_cyclic_longitude_endpoint(x_arr, period=360.0):
        return True, abs(float(x_arr[-1] - x_arr[0]))
    if _has_cyclic_longitude_endpoint(x_arr, period=2.0 * np.pi):
        return True, abs(float(x_arr[-1] - x_arr[0]))
    diffs = np.diff(x_arr)
    step_est = float(np.nanmedian(diffs))
    span = abs(float(x_arr[-1] - x_arr[0]) + step_est)
    if abs(span - 360.0) <= max(abs(step_est) * 1.5, 5.0):
        return False, 360.0
    if abs(span - 2.0 * np.pi) <= max(1e-5, abs(step_est) * 1e-3):
        return False, float(2.0 * np.pi)
    return False, max(span, 1e-12)


def _signed_cyclic_period(x, period: float) -> float:
    """Return ``+abs(period)`` for ascending *x* and ``-abs(period)`` for descending *x*."""
    period_mag = abs(float(period))
    if len(x) >= 2 and float(x[-1]) < float(x[0]):
        return -period_mag
    return period_mag


def _append_cyclic_column(x, field, period=360.0):
    x_arr = np.asarray(x, dtype=float)
    signed_period = _signed_cyclic_period(x_arr, float(period))
    x_cyclic = np.concatenate([x_arr, [x_arr[0] + signed_period]])
    field_cyclic: np.ndarray
    if np.ma.isMaskedArray(field):
        field_cyclic = np.ma.concatenate([field, field[:, :1]], axis=1)
    else:
        field_arr = np.asarray(field, dtype=float)
        field_cyclic = np.concatenate([field_arr, field_arr[:, :1]], axis=1)
    return x_cyclic, field_cyclic


def _is_strictly_monotonic_1d(x: np.ndarray) -> bool:
    if x.ndim != 1 or x.size < 2 or not bool(np.all(np.isfinite(x))):
        return False
    diffs = np.diff(x)
    return bool(np.all(diffs > 0.0) or np.all(diffs < 0.0))


def _append_cyclic_rectilinear_grid(
    x,
    y,
    z,
    *,
    cyclic: bool | str,
    period_x: float | None = None,
    is_geographic: bool = False,
):
    """Optionally append a cyclic longitude/x column to a 1D or rectilinear 2D grid.

    Returns ``(x_out, y_out, z_out)`` without mutating caller-owned inputs.
    """
    if cyclic is False:
        return x, y, z
    if cyclic == "auto" and not is_geographic:
        return x, y, z

    try:
        x_arr = np.asarray(x, dtype=float)
        y_arr = np.asarray(y, dtype=float)
    except (TypeError, ValueError):
        return x, y, z

    z_is_masked = np.ma.isMaskedArray(z)
    z_arr = z if z_is_masked else np.asarray(z)
    if z_arr.ndim != 2 or x_arr.ndim != y_arr.ndim:
        return x, y, z

    ny, nx = z_arr.shape
    if nx < 2:
        return x, y, z

    if x_arr.ndim == 1:
        if x_arr.shape[0] != nx or y_arr.shape[0] != ny:
            return x, y, z
        x_1d = x_arr
    elif x_arr.ndim == 2:
        if x_arr.shape != (ny, nx) or y_arr.shape != (ny, nx):
            return x, y, z
        if _is_curvilinear_grid(x_arr, y_arr):
            return x, y, z
        x_1d = x_arr[0, :]
    else:
        return x, y, z

    if not _is_strictly_monotonic_1d(x_1d):
        return x, y, z

    if cyclic == "auto":
        target_period = 360.0 if period_x is None else float(period_x)
        if not _grid_spans_full_longitude(x_1d, period=target_period):
            return x, y, z
        if _has_cyclic_longitude_endpoint(x_1d, period=target_period):
            return x, y, z
        resolved_period = target_period
    else:
        if period_x is not None:
            resolved_period = float(period_x)
            if _has_cyclic_longitude_endpoint(x_1d, period=resolved_period):
                return x, y, z
        else:
            is_closed, resolved_period = _resolve_cyclic_x_axis(x_1d, True)
            if is_closed:
                return x, y, z

    signed_period = _signed_cyclic_period(x_1d, resolved_period)
    if x_arr.ndim == 1:
        x_out = np.concatenate([x_arr, [x_arr[0] + signed_period]])
        y_out = y
    else:
        x_out = np.concatenate([x_arr, x_arr[:, :1] + signed_period], axis=1)
        y_out = np.concatenate([y_arr, y_arr[:, :1]], axis=1)

    z_out: np.ndarray
    if z_is_masked:
        z_out = np.ma.concatenate([z_arr, z_arr[:, :1]], axis=1)
    else:
        z_out = np.concatenate([z_arr, z_arr[:, :1]], axis=1)

    return x_out, y_out, z_out


def _extend_open_cyclic_fields(
    x_coords,
    period_x: float,
    *fields,
    dtype=float,
) -> tuple[np.ndarray, list[np.ndarray | None]]:
    """Append one periodic endpoint column to *x_coords* and each non-None 2D field."""
    x_base = np.asarray(x_coords, dtype=dtype)
    x_ext = np.ascontiguousarray(
        np.concatenate([x_base, [float(x_base[0]) + float(period_x)]]),
        dtype=dtype,
    )
    ext_fields: list[np.ndarray | None] = []
    for field in fields:
        if field is None:
            ext_fields.append(None)
        else:
            _, field_ext = _append_cyclic_column(x_base, field, period=period_x)
            ext_fields.append(np.ascontiguousarray(field_ext, dtype=dtype))
    return x_ext, ext_fields


def _wrap_periodic_grid_queries(
    x_query,
    x_1d,
    period=360.0,
    *,
    is_geographic: bool = False,
):
    x_query = np.asarray(x_query, dtype=float)
    x_1d = np.asarray(x_1d, dtype=float)
    if len(x_1d) < 2:
        return x_query

    has_cyclic_endpoint = _has_cyclic_longitude_endpoint(x_1d, period=period)
    spans_full = _grid_spans_full_longitude(x_1d)
    if not has_cyclic_endpoint and not spans_full and not is_geographic:
        return x_query

    period_f = float(period)
    x_min = float(x_1d[0])
    x_max = float(x_1d[-1])
    tol = max(1e-9, abs(x_max - x_min) * 1e-12)
    wrapped = ((x_query - x_min) % period_f) + x_min
    wrapped = np.where(
        np.abs(wrapped - (x_min + period_f)) <= tol,
        x_min,
        wrapped,
    )
    if not has_cyclic_endpoint:
        if spans_full:
            wrapped = np.where(wrapped > x_max, wrapped - period_f, wrapped)
        else:
            wrapped = np.where(
                (wrapped > x_max) & (wrapped <= x_max + tol),
                x_max,
                wrapped,
            )
    return wrapped
