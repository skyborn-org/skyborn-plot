"""Cartopy transform and projection-regridding helpers for Skyborn plots."""

from __future__ import annotations

import sys

import numpy as np

from .._shared.coords import _is_geographic_crs
from .._shared.optional import GEO_INSTALL_COMMAND, import_optional_dependency
from .grid_prepare import (
    _normalize_regrid_shape,
    _prepare_source_vector_grid,
    _wrap_periodic_grid_queries,
)


def _validate_cartopy_source_crs(src_crs) -> None:
    """Reject non-Projection Cartopy CRSes (e.g. Geodetic) with a clear error."""
    ccrs = sys.modules.get("cartopy.crs")
    if ccrs is None:
        return
    crs_base = getattr(ccrs, "CRS", None)
    proj_base = getattr(ccrs, "Projection", None)
    if (
        crs_base is not None
        and proj_base is not None
        and isinstance(src_crs, crs_base)
        and not isinstance(src_crs, proj_base)
    ):
        raise ValueError(
            "regrid_shape requires a Cartopy Projection for transform "
            f"(for example, cartopy.crs.PlateCarree()), got {type(src_crs).__name__!r}"
        )


def _default_cartopy_target_extent(ax, target_extent):
    if target_extent is not None or not hasattr(ax, "get_extent"):
        return target_extent
    try:
        return ax.get_extent(ax.projection)
    except Exception:
        return target_extent


def _build_projection_target_grid(target_proj, regrid_shape, target_extent):
    if target_extent is None:
        target_extent = target_proj.x_limits + target_proj.y_limits
    nx, ny = _normalize_regrid_shape(regrid_shape)
    x_target = np.linspace(float(target_extent[0]), float(target_extent[1]), nx)
    y_target = np.linspace(float(target_extent[2]), float(target_extent[3]), ny)
    return np.meshgrid(x_target, y_target)


def _extract_regular_grid_from_regridded_vectors(
    x_grid,
    y_grid,
    u_grid,
    v_grid,
    scalar_grids,
):
    x_grid = np.asarray(x_grid)
    y_grid = np.asarray(y_grid)
    u_grid = np.asarray(u_grid)
    v_grid = np.asarray(v_grid)

    x_1d = np.asarray(x_grid[0, :], dtype=float)
    y_1d = np.asarray(y_grid[:, 0], dtype=float)
    scalar_grids = [np.asarray(s) for s in scalar_grids]

    if x_1d.size > 1 and x_1d[0] > x_1d[-1]:
        x_1d = x_1d[::-1]
        u_grid = u_grid[:, ::-1]
        v_grid = v_grid[:, ::-1]
        scalar_grids = [s[:, ::-1] for s in scalar_grids]

    if y_1d.size > 1 and y_1d[0] > y_1d[-1]:
        y_1d = y_1d[::-1]
        u_grid = u_grid[::-1, :]
        v_grid = v_grid[::-1, :]
        scalar_grids = [s[::-1, :] for s in scalar_grids]

    return x_1d, y_1d, u_grid, v_grid, scalar_grids


def _regrid_cartopy_vectors(
    src_crs,
    target_proj,
    regrid_shape,
    x,
    y,
    u,
    v,
    *scalars,
    target_extent=None,
):
    RegularGridInterpolator = import_optional_dependency(
        "scipy.interpolate",
        attr="RegularGridInterpolator",
        feature="Cartopy projection regridding support",
        install_command=GEO_INSTALL_COMMAND,
    )

    _validate_cartopy_source_crs(src_crs)

    x_1d, y_1d, u, v, scalar_list = _prepare_source_vector_grid(
        x, y, u, v, scalars=scalars
    )
    x_target, y_target = _build_projection_target_grid(
        target_proj, regrid_shape, target_extent
    )
    source_points = src_crs.transform_points(target_proj, x_target, y_target)
    x_source = source_points[..., 0]
    y_source = source_points[..., 1]
    valid = np.isfinite(x_source) & np.isfinite(y_source)

    src_is_geographic = _is_geographic_crs(src_crs)
    target_is_geographic = _is_geographic_crs(target_proj)

    u_sampled = np.full(x_target.shape, np.nan, dtype=float)
    v_sampled = np.full(y_target.shape, np.nan, dtype=float)
    scalar_targets = [
        np.full(x_target.shape, np.nan, dtype=float) for _ in scalar_list
    ]
    if np.any(valid):
        x_query = _wrap_periodic_grid_queries(
            x_source, x_1d, is_geographic=src_is_geographic
        )
        sample_points = np.column_stack([y_source[valid], x_query[valid]])
        fields = (u, v, *scalar_list)
        n_fields = len(fields)
        stacked = np.stack(fields, axis=-1)
        interp = RegularGridInterpolator(
            (y_1d, x_1d),
            stacked,
            method="linear",
            bounds_error=False,
            fill_value=np.nan,
        )
        sampled = np.asarray(interp(sample_points), dtype=float)
        if sampled.ndim == 2 and sampled.shape == (len(sample_points), n_fields):
            u_sampled[valid] = sampled[:, 0]
            v_sampled[valid] = sampled[:, 1]
            for idx, scalar_target in enumerate(scalar_targets):
                scalar_target[valid] = sampled[:, 2 + idx]
        else:
            # Compatibility fallback for minimal test doubles that only handle 2D fields.
            per_field = [
                np.asarray(
                    RegularGridInterpolator(
                        (y_1d, x_1d),
                        field,
                        method="linear",
                        bounds_error=False,
                        fill_value=np.nan,
                    )(sample_points),
                    dtype=float,
                )
                for field in fields
            ]
            u_sampled[valid] = per_field[0]
            v_sampled[valid] = per_field[1]
            for idx, scalar_target in enumerate(scalar_targets):
                scalar_target[valid] = per_field[2 + idx]

    valid_vectors = valid & np.isfinite(u_sampled) & np.isfinite(v_sampled)
    u_target = np.full_like(u_sampled, np.nan)
    v_target = np.full_like(v_sampled, np.nan)
    if np.any(valid_vectors):
        if src_is_geographic and not target_is_geographic:
            valid_vectors = valid_vectors & (np.abs(y_source) < 89.5)
        if np.any(valid_vectors):
            x_s = x_source[valid_vectors]
            y_s = y_source[valid_vectors]
            u_s = u_sampled[valid_vectors]
            v_s = v_sampled[valid_vectors]
            if src_is_geographic and not target_is_geographic:
                cos_lat = np.cos(np.deg2rad(y_s))
                u_geo = u_s / cos_lat
                ut, vt = target_proj.transform_vectors(
                    src_crs,
                    x_s,
                    y_s,
                    u_geo,
                    v_s,
                )
                ut = np.asarray(ut, dtype=float)
                vt = np.asarray(vt, dtype=float)
                finite_uv = np.isfinite(ut) & np.isfinite(vt)
                phys_mag = np.hypot(u_s, v_s)
                proj_mag = np.hypot(ut, vt)
                nonzero = finite_uv & (proj_mag > 0.0)
                scale = np.where(
                    nonzero,
                    phys_mag / np.where(nonzero, proj_mag, 1.0),
                    0.0,
                )
                ut = np.where(finite_uv, ut * scale, np.nan)
                vt = np.where(finite_uv, vt * scale, np.nan)
            else:
                ut, vt = target_proj.transform_vectors(
                    src_crs,
                    x_s,
                    y_s,
                    u_s,
                    v_s,
                )
            u_target[valid_vectors] = ut
            v_target[valid_vectors] = vt

    return (x_target, y_target, u_target, v_target, *scalar_targets)
