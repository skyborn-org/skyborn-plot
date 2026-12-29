"""Tests for the shared CF-aware DataArray coordinate resolver across plotting entry points."""

from __future__ import annotations

import subprocess
import sys

import matplotlib.pyplot as plt
import numpy as np
import pytest
import xarray as xr

from skybornplot import (
    arrow_contour,
    curly_vector,
    lic_plot,
    raster_pcolormesh,
    scatter,
    shadow_contourf,
    streamline,
)
from skybornplot._adapters import geo_grid as _geo_grid
from skybornplot._shared.coords import (
    _resolve_da_axis_kind,
    _resolve_dataarray_2d_coords,
)


def _sample_wind_dataarrays(
    *,
    transposed: bool = False,
    descending_lat: bool = False,
    descending_lon: bool = False,
    singleton_time: bool = False,
):
    lon = np.linspace(100.0, 140.0, 9)
    lat = np.linspace(10.0, 40.0, 7)
    if descending_lon:
        lon = lon[::-1].copy()
    if descending_lat:
        lat = lat[::-1].copy()

    lon2d, lat2d = np.meshgrid(lon, lat)
    u_vals = 5.0 + 0.1 * (lon2d - 120.0) - 0.05 * (lat2d - 25.0)
    v_vals = -2.0 + 0.08 * (lat2d - 25.0) + 0.04 * (lon2d - 120.0)

    if transposed:
        u_da = xr.DataArray(
            u_vals.T,
            dims=("lon", "lat"),
            coords={"lon": lon, "lat": lat},
        )
        v_da = xr.DataArray(
            v_vals.T,
            dims=("lon", "lat"),
            coords={"lon": lon, "lat": lat},
        )
    else:
        u_da = xr.DataArray(
            u_vals,
            dims=("lat", "lon"),
            coords={"lat": lat, "lon": lon},
        )
        v_da = xr.DataArray(
            v_vals,
            dims=("lat", "lon"),
            coords={"lat": lat, "lon": lon},
        )

    if singleton_time:
        u_da = u_da.expand_dims(time=[0])
        v_da = v_da.expand_dims(time=[0])

    return lon, lat, u_vals, v_vals, u_da, v_da


def _line_segments(plot_set) -> list[np.ndarray]:
    return [np.asarray(seg, dtype=float) for seg in plot_set.lines.get_segments()]


def _assert_plot_sets_equal(actual, expected) -> None:
    actual_segs = _line_segments(actual)
    expected_segs = _line_segments(expected)
    assert len(actual_segs) == len(expected_segs)
    assert len(actual_segs) > 0
    for seg_a, seg_e in zip(actual_segs, expected_segs):
        np.testing.assert_allclose(seg_a, seg_e, rtol=1e-6, atol=1e-6)


class TestSharedAxisClassification:
    """Verify CF-aware axis classification and geo_grid delegation."""

    def test_geo_grid_delegates_to_shared_axis_classifier(self):
        assert _geo_grid._resolve_da_axis_kind is _resolve_da_axis_kind

    def test_cf_attrs_axis_standard_name_and_units(self):
        data = np.ones((4, 5), dtype=float)
        da_axis = xr.DataArray(
            data,
            dims=("a", "b"),
            coords={
                "a": ("a", np.arange(4, dtype=float), {"axis": "X"}),
                "b": ("b", np.arange(5, dtype=float), {"axis": "Y"}),
            },
        )
        x_c, y_c, aligned, target_dims, is_curv = _resolve_dataarray_2d_coords(da_axis)
        assert not is_curv
        assert target_dims == ("b", "a")
        assert aligned.dims == ("b", "a")
        assert x_c.dims == ("a",)
        assert y_c.dims == ("b",)

        da_std = xr.DataArray(
            data,
            dims=("d0", "d1"),
            coords={
                "d0": ("d0", np.arange(4, dtype=float), {"standard_name": "longitude"}),
                "d1": ("d1", np.arange(5, dtype=float), {"standard_name": "latitude"}),
            },
        )
        _, _, aligned_std, target_std, _ = _resolve_dataarray_2d_coords(da_std)
        assert target_std == ("d1", "d0")
        assert aligned_std.dims == ("d1", "d0")

        da_units = xr.DataArray(
            data,
            dims=("u0", "u1"),
            coords={
                "u0": ("u0", np.arange(4, dtype=float), {"units": "degrees_east"}),
                "u1": ("u1", np.arange(5, dtype=float), {"units": "degrees_north"}),
            },
        )
        _, _, aligned_u, target_u, _ = _resolve_dataarray_2d_coords(da_units)
        assert target_u == ("u1", "u0")
        assert aligned_u.dims == ("u1", "u0")

    def test_non_geographic_cross_section_preserves_dim_order(self):
        pressure = np.array([1000.0, 850.0, 700.0, 500.0, 300.0])
        lat = np.linspace(-60.0, 60.0, 7)
        da = xr.DataArray(
            np.ones((pressure.size, lat.size)),
            dims=("pressure", "lat"),
            coords={"pressure": pressure, "lat": lat},
        )
        x_c, y_c, aligned, target_dims, is_curv = _resolve_dataarray_2d_coords(da)
        assert not is_curv
        assert target_dims == ("pressure", "lat")
        assert aligned.dims == ("pressure", "lat")
        np.testing.assert_allclose(x_c.values, lat)
        np.testing.assert_allclose(y_c.values, pressure)

    def test_non_geographic_generic_dims_fallback(self):
        z = np.linspace(0.0, 10.0, 4)
        r = np.linspace(1.0, 5.0, 6)
        da = xr.DataArray(
            np.ones((z.size, r.size)),
            dims=("height", "radius"),
            coords={"height": z, "radius": r},
        )
        x_c, y_c, aligned, target_dims, is_curv = _resolve_dataarray_2d_coords(da)
        assert not is_curv
        assert target_dims == ("height", "radius")
        assert aligned.dims == ("height", "radius")
        np.testing.assert_allclose(x_c.values, r)
        np.testing.assert_allclose(y_c.values, z)

    def test_curvilinear_2d_aux_coords_detected(self):
        ny, nx = 5, 6
        jj, ii = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
        lon2d = 100.0 + 2.0 * ii + 0.3 * jj
        lat2d = 20.0 + 1.5 * jj - 0.2 * ii
        da = xr.DataArray(
            np.ones((ny, nx)),
            dims=("j", "i"),
            coords={
                "lon": (("j", "i"), lon2d),
                "lat": (("j", "i"), lat2d),
            },
        )
        x_c, y_c, aligned, target_dims, is_curv = _resolve_dataarray_2d_coords(da)
        assert is_curv
        assert target_dims == ("j", "i")
        assert aligned.dims == ("j", "i")
        np.testing.assert_allclose(x_c.values, lon2d)
        np.testing.assert_allclose(y_c.values, lat2d)

    def test_curvilinear_yx_with_1d_index_coords_and_2d_aux_coords(self):
        ny, nx = 5, 6
        jj, ii = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
        lon2d = 100.0 + 2.0 * ii + 0.3 * jj
        lat2d = 20.0 + 1.5 * jj - 0.2 * ii
        da = xr.DataArray(
            np.ones((ny, nx)),
            dims=("y", "x"),
            coords={
                "y": np.arange(ny, dtype=float),
                "x": np.arange(nx, dtype=float),
                "lon": (("y", "x"), lon2d),
                "lat": (("y", "x"), lat2d),
            },
        )
        x_c, y_c, aligned, target_dims, is_curv = _resolve_dataarray_2d_coords(da)
        assert is_curv
        assert target_dims == ("y", "x")
        assert aligned.dims == ("y", "x")
        np.testing.assert_allclose(x_c.values, lon2d)
        np.testing.assert_allclose(y_c.values, lat2d)

    def test_projected_yx_with_cf_attrs_keeps_1d_coords_over_2d_aux(self):
        ny, nx = 5, 6
        x1d = np.linspace(-5000.0, 5000.0, nx)
        y1d = np.linspace(-4000.0, 4000.0, ny)
        jj, ii = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
        da = xr.DataArray(
            np.ones((ny, nx)),
            dims=("y", "x"),
            coords={
                "y": (
                    "y",
                    y1d,
                    {"standard_name": "projection_y_coordinate", "units": "m"},
                ),
                "x": (
                    "x",
                    x1d,
                    {"standard_name": "projection_x_coordinate", "units": "m"},
                ),
                "lon": (("y", "x"), 100.0 + 2.0 * ii),
                "lat": (("y", "x"), 20.0 + 1.5 * jj),
            },
        )
        x_c, y_c, aligned, target_dims, is_curv = _resolve_dataarray_2d_coords(da)
        assert not is_curv
        assert target_dims == ("y", "x")
        assert aligned.dims == ("y", "x")
        np.testing.assert_allclose(x_c.values, x1d)
        np.testing.assert_allclose(y_c.values, y1d)

    def test_lon_pressure_cross_section_transposes_to_pressure_lon(self):
        lon = np.linspace(100.0, 140.0, 8)
        pressure = np.array([1000.0, 850.0, 700.0, 500.0, 300.0])
        da = xr.DataArray(
            np.ones((lon.size, pressure.size)),
            dims=("lon", "pressure"),
            coords={"lon": lon, "pressure": pressure},
        )
        x_c, y_c, aligned, target_dims, is_curv = _resolve_dataarray_2d_coords(da)
        assert not is_curv
        assert target_dims == ("pressure", "lon")
        assert aligned.dims == ("pressure", "lon")
        np.testing.assert_allclose(x_c.values, lon)
        np.testing.assert_allclose(y_c.values, pressure)


class TestCurlyVectorDataArrayEntry:
    """Verify curly_vector direct DataArray and optional-coord Dataset calls."""

    @pytest.mark.parametrize("transposed", [False, True])
    def test_curly_vector_matches_explicit_arrays(self, transposed):
        lon, lat, u_vals, v_vals, u_da, v_da = _sample_wind_dataarrays(transposed=transposed)
        fig1, ax1 = plt.subplots(figsize=(5, 4))
        fig2, ax2 = plt.subplots(figsize=(5, 4))
        fig3, ax3 = plt.subplots(figsize=(5, 4))
        try:
            expected = curly_vector(ax1, lon, lat, u_vals, v_vals, density=1.2)
            actual_ax = curly_vector(ax2, u_da, v_da, density=1.2)
            plt.sca(ax3)
            actual_no_ax = curly_vector(u_da, v_da, density=1.2)
            _assert_plot_sets_equal(actual_ax, expected)
            _assert_plot_sets_equal(actual_no_ax, expected)
        finally:
            plt.close(fig1)
            plt.close(fig2)
            plt.close(fig3)

    def test_curly_vector_keyword_only_and_companion_fields_and_descending_axes(self):
        lon, lat, u_vals, v_vals, u_da, v_da = _sample_wind_dataarrays(
            transposed=True,
            descending_lat=True,
            descending_lon=True,
            singleton_time=True,
        )
        speed = np.hypot(u_vals, v_vals)
        color_da = xr.DataArray(
            speed.T,
            dims=("lon", "lat"),
            coords={"lon": lon, "lat": lat},
        ).expand_dims(time=[0])
        lw_da = xr.DataArray(
            1.0 + 0.1 * speed.T,
            dims=("lon", "lat"),
            coords={"lon": lon, "lat": lat},
        )

        fig1, ax1 = plt.subplots(figsize=(5, 4))
        fig2, ax2 = plt.subplots(figsize=(5, 4))
        fig3, ax3 = plt.subplots(figsize=(5, 4))
        try:
            expected = curly_vector(
                ax1,
                lon,
                lat,
                u_vals,
                v_vals,
                color=speed,
                linewidth=1.0 + 0.1 * speed,
                density=1.1,
            )
            actual_kw = curly_vector(
                u=u_da,
                v=v_da,
                ax=ax2,
                color=color_da,
                linewidth=lw_da,
                density=1.1,
            )
            actual_ax_kw = curly_vector(
                ax3,
                u=u_da,
                v=v_da,
                color=color_da,
                linewidth=lw_da,
                density=1.1,
            )
            _assert_plot_sets_equal(actual_kw, expected)
            _assert_plot_sets_equal(actual_ax_kw, expected)
        finally:
            plt.close(fig1)
            plt.close(fig2)
            plt.close(fig3)

    def test_curly_vector_dataset_without_x_y_and_with_isel(self):
        lon, lat, u_vals, v_vals, u_da, v_da = _sample_wind_dataarrays(descending_lat=True)
        u_3d = xr.concat([u_da, u_da * 2.0], dim="time")
        v_3d = xr.concat([v_da, v_da * 2.0], dim="time")
        ds = xr.Dataset({"u": u_3d, "v": v_3d})

        fig1, ax1 = plt.subplots(figsize=(5, 4))
        fig2, ax2 = plt.subplots(figsize=(5, 4))
        try:
            expected = curly_vector(
                ds,
                x="lon",
                y="lat",
                u="u",
                v="v",
                ax=ax1,
                isel={"time": 0},
                density=1.1,
            )
            actual = curly_vector(
                ds,
                u="u",
                v="v",
                ax=ax2,
                isel={"time": 0},
                density=1.1,
            )
            _assert_plot_sets_equal(actual, expected)
        finally:
            plt.close(fig1)
            plt.close(fig2)

    def test_curly_vector_curvilinear_dataarrays(self, monkeypatch):
        from skybornplot._adapters import grid_prepare as _gp

        def _fake_rcm2rgrid(lat2d, lon2d, fields, lat1d, lon1d):
            return tuple(np.full((len(lat1d), len(lon1d)), float(np.nanmean(f)), dtype=float) for f in fields)

        monkeypatch.setattr(_gp, "_rcm2rgrid_fields", _fake_rcm2rgrid)

        ny, nx = 8, 10
        jj, ii = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
        lon2d = 100.0 + 3.0 * ii + 0.4 * jj
        lat2d = 15.0 + 2.5 * jj - 0.25 * ii
        u_vals = np.full((ny, nx), 6.0)
        v_vals = np.full((ny, nx), 2.5)
        u_da = xr.DataArray(
            u_vals,
            dims=("j", "i"),
            coords={"lon": (("j", "i"), lon2d), "lat": (("j", "i"), lat2d)},
        )
        v_da = xr.DataArray(
            v_vals,
            dims=("j", "i"),
            coords={"lon": (("j", "i"), lon2d), "lat": (("j", "i"), lat2d)},
        )
        ds_curv = xr.Dataset({"u": u_da, "v": v_da})

        fig1, ax1 = plt.subplots(figsize=(5, 4))
        fig2, ax2 = plt.subplots(figsize=(5, 4))
        fig3, ax3 = plt.subplots(figsize=(5, 4))
        try:
            expected = curly_vector(ax1, lon2d, lat2d, u_vals, v_vals, density=1.0)
            actual = curly_vector(ax2, u_da, v_da, density=1.0)
            actual_ds = curly_vector(ds_curv, u="u", v="v", ax=ax3, density=1.0)
            _assert_plot_sets_equal(actual, expected)
            _assert_plot_sets_equal(actual_ds, expected)
        finally:
            plt.close(fig1)
            plt.close(fig2)
            plt.close(fig3)


class TestStreamlineDataArrayEntry:
    """Verify streamline direct DataArray and optional-coord Dataset calls."""

    def test_streamline_dataarray_singleton_and_descending(self):
        lon, lat, u_vals, v_vals, u_da, v_da = _sample_wind_dataarrays(
            transposed=True,
            descending_lat=True,
            singleton_time=True,
        )
        fig1, ax1 = plt.subplots(figsize=(5, 4))
        fig2, ax2 = plt.subplots(figsize=(5, 4))
        fig3, ax3 = plt.subplots(figsize=(5, 4))
        try:
            expected = streamline(ax1, lon, lat, u_vals, v_vals, density=1.0)
            actual_ax = streamline(ax2, u_da, v_da, density=1.0)
            plt.sca(ax3)
            actual_no_ax = streamline(u_da, v_da, density=1.0)
            _assert_plot_sets_equal(actual_ax, expected)
            _assert_plot_sets_equal(actual_no_ax, expected)
        finally:
            plt.close(fig1)
            plt.close(fig2)
            plt.close(fig3)

    def test_streamline_dataset_without_x_y(self):
        lon, lat, u_vals, v_vals, u_da, v_da = _sample_wind_dataarrays()
        ds = xr.Dataset(
            {
                "u": xr.concat([u_da, u_da * 0.5], dim="time"),
                "v": xr.concat([v_da, v_da * 0.5], dim="time"),
            }
        )
        fig1, ax1 = plt.subplots(figsize=(5, 4))
        fig2, ax2 = plt.subplots(figsize=(5, 4))
        try:
            expected = streamline(ds, x="lon", y="lat", u="u", v="v", ax=ax1, isel={"time": 0})
            actual = streamline(ds, u="u", v="v", ax=ax2, isel={"time": 0})
            _assert_plot_sets_equal(actual, expected)
        finally:
            plt.close(fig1)
            plt.close(fig2)


class TestScatterDataArrayEntry:
    """Verify scatter coordinate inference from DataArray masks."""

    def test_scatter_where_mask_and_positional_match_explicit_coords(self):
        lon = np.linspace(0.0, 30.0, 9)
        lat = np.linspace(-20.0, 20.0, 7)
        rng = np.random.default_rng(42)
        mask_vals = rng.random((lat.size, lon.size)) > 0.35
        mask_da = xr.DataArray(
            mask_vals,
            dims=("lat", "lon"),
            coords={"lat": lat, "lon": lon},
        )
        mask_da_t = xr.DataArray(
            mask_vals.T,
            dims=("lon", "lat"),
            coords={"lon": lon, "lat": lat},
        )
        c_da_t = xr.DataArray(
            np.arange(mask_vals.size, dtype=float).reshape(mask_vals.shape).T,
            dims=("lon", "lat"),
            coords={"lon": lon, "lat": lat},
        )

        figs = [plt.subplots(figsize=(5, 4)) for _ in range(6)]
        try:
            expected = scatter(figs[0][1], lon, lat, where=mask_vals, c=c_da_t.values.T, density=1.2)
            out_where_ax = scatter(figs[1][1], where=mask_da, c=c_da_t, density=1.2)
            out_mask_ax = scatter(figs[2][1], mask=mask_da_t, c=c_da_t, density=1.2)
            plt.sca(figs[3][1])
            out_where_gca = scatter(where=mask_da, c=c_da_t, density=1.2)
            out_pos_ax = scatter(figs[4][1], mask_da, c=c_da_t, density=1.2)
            plt.sca(figs[5][1])
            out_pos_gca = scatter(mask_da_t, c=c_da_t, density=1.2)

            exp_offsets = np.asarray(expected.get_offsets(), dtype=float)
            assert exp_offsets.shape[0] > 0
            for coll in (
                out_where_ax,
                out_mask_ax,
                out_where_gca,
                out_pos_ax,
                out_pos_gca,
            ):
                np.testing.assert_allclose(
                    np.asarray(coll.get_offsets(), dtype=float),
                    exp_offsets,
                )
        finally:
            for fig, _ in figs:
                plt.close(fig)

    def test_scatter_curvilinear_dataarray_mask(self):
        ny, nx = 6, 8
        jj, ii = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
        lon2d = 10.0 + 2.0 * ii + 0.3 * jj
        lat2d = -5.0 + 1.8 * jj - 0.1 * ii
        mask_vals = (ii + jj) % 2 == 0
        mask_da = xr.DataArray(
            mask_vals,
            dims=("j", "i"),
            coords={"lon": (("j", "i"), lon2d), "lat": (("j", "i"), lat2d)},
        )

        fig1, ax1 = plt.subplots(figsize=(5, 4))
        fig2, ax2 = plt.subplots(figsize=(5, 4))
        try:
            expected = scatter(ax1, lon2d, lat2d, where=mask_vals, density=1.5)
            actual = scatter(ax2, where=mask_da, density=1.5)
            np.testing.assert_allclose(
                np.asarray(actual.get_offsets(), dtype=float),
                np.asarray(expected.get_offsets(), dtype=float),
            )
        finally:
            plt.close(fig1)
            plt.close(fig2)


class TestErrorHandlingAndLazyImport:
    """Verify actionable error messages and zero eager xarray import."""

    def test_3d_unsqueezed_dataarray_raises_actionable_value_error(self):
        da_3d = xr.DataArray(
            np.ones((2, 4, 5)),
            dims=("time", "lat", "lon"),
            coords={"time": [0, 1], "lat": np.arange(4), "lon": np.arange(5)},
        )
        fig, ax = plt.subplots()
        try:
            with pytest.raises(ValueError, match="time"):
                curly_vector(ax, da_3d, da_3d)
            with pytest.raises(ValueError, match="time"):
                scatter(ax, where=da_3d)
        finally:
            plt.close(fig)

    def test_missing_coordinates_raises_actionable_value_error(self):
        da_no_coords = xr.DataArray(np.ones((4, 5)), dims=("row", "col"))
        fig, ax = plt.subplots()
        try:
            with pytest.raises(ValueError, match="row"):
                curly_vector(ax, da_no_coords, da_no_coords)
            with pytest.raises(ValueError, match="col"):
                scatter(ax, da_no_coords)
        finally:
            plt.close(fig)

    def test_mismatched_u_and_v_grids_raise_value_error(self):
        _, _, _, _, u_da, _ = _sample_wind_dataarrays()
        v_wrong_dims = xr.DataArray(
            np.ones((7, 9)),
            dims=("y_other", "x_other"),
            coords={"y_other": np.arange(7), "x_other": np.arange(9)},
        )
        v_wrong_coords = xr.DataArray(
            np.ones((7, 9)),
            dims=("lat", "lon"),
            coords={
                "lat": np.linspace(10.0, 40.0, 7),
                "lon": np.linspace(200.0, 240.0, 9),
            },
        )
        fig, ax = plt.subplots()
        try:
            with pytest.raises(ValueError, match="y_other"):
                curly_vector(ax, u_da, v_wrong_dims)
            with pytest.raises(ValueError, match="lon"):
                curly_vector(ax, u_da, v_wrong_coords)
        finally:
            plt.close(fig)

    def test_mismatched_curvilinear_u_and_v_2d_coords_raise_value_error(self):
        ny, nx = 5, 6
        jj, ii = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
        lon2d = 100.0 + 2.0 * ii
        lat2d = 20.0 + 1.5 * jj
        u_da = xr.DataArray(
            np.ones((ny, nx)),
            dims=("j", "i"),
            coords={"lon": (("j", "i"), lon2d), "lat": (("j", "i"), lat2d)},
        )
        v_da_bad_lon = xr.DataArray(
            np.ones((ny, nx)),
            dims=("j", "i"),
            coords={"lon": (("j", "i"), lon2d + 0.5), "lat": (("j", "i"), lat2d)},
        )
        v_da_bad_lat = xr.DataArray(
            np.ones((ny, nx)),
            dims=("j", "i"),
            coords={"lon": (("j", "i"), lon2d), "lat": (("j", "i"), lat2d - 0.5)},
        )
        fig, ax = plt.subplots()
        try:
            with pytest.raises(ValueError, match="2D longitude"):
                curly_vector(ax, u_da, v_da_bad_lon)
            with pytest.raises(ValueError, match="2D latitude"):
                curly_vector(ax, u_da, v_da_bad_lat)
        finally:
            plt.close(fig)

    def test_dataset_partial_x_y_omission_raises_value_error(self):
        _, _, _, _, u_da, v_da = _sample_wind_dataarrays()
        ds = xr.Dataset({"u": u_da, "v": v_da})
        fig, ax = plt.subplots()
        try:
            with pytest.raises(ValueError, match="Pass both x and y, or omit both"):
                curly_vector(ds, x="lon", u="u", v="v", ax=ax)
        finally:
            plt.close(fig)

    def test_xarray_is_not_imported_eagerly(self):
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys, skybornplot; "
                "from skybornplot import lic, raster, contour; "
                "assert 'xarray' not in sys.modules",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0

    def test_import_succeeds_without_xarray_installed(self):
        code = (
            "import sys\n"
            "class _BlockXarray:\n"
            "    def find_spec(self, fullname, path, target=None):\n"
            "        if fullname == 'xarray' or fullname.startswith('xarray.'):\n"
            "            raise ModuleNotFoundError('No module named xarray')\n"
            "        return None\n"
            "sys.meta_path.insert(0, _BlockXarray())\n"
            "import skybornplot\n"
            "from skybornplot import arrow_contour, lic_plot, raster_pcolormesh, shadow_contourf\n"
            "assert callable(arrow_contour) and callable(lic_plot)\n"
            "assert callable(raster_pcolormesh) and callable(shadow_contourf)\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            check=True,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0


def _sample_scalar_dataarray(
    *,
    transposed: bool = False,
    singleton_time: bool = False,
    curvilinear: bool = False,
):
    lon = np.linspace(100.0, 140.0, 13)
    lat = np.linspace(10.0, 40.0, 11)
    lon2d, lat2d = np.meshgrid(lon, lat)
    if curvilinear:
        jj, ii = np.meshgrid(np.arange(lat.size), np.arange(lon.size), indexing="ij")
        lon_grid = 100.0 + 3.0 * ii + 0.35 * jj
        lat_grid = 10.0 + 2.5 * jj - 0.25 * ii
        z_vals = np.sin(np.deg2rad((lon_grid - 100.0) * 4.0)) * np.cos(np.deg2rad((lat_grid - 10.0) * 4.0))
        da = xr.DataArray(
            z_vals,
            dims=("j", "i"),
            coords={"lon": (("j", "i"), lon_grid), "lat": (("j", "i"), lat_grid)},
        )
        if singleton_time:
            da = da.expand_dims(time=[0])
        return lon_grid, lat_grid, z_vals, da

    z_vals = np.sin(np.deg2rad((lon2d - 100.0) * 4.0)) * np.cos(np.deg2rad((lat2d - 10.0) * 4.0))
    if transposed:
        da = xr.DataArray(z_vals.T, dims=("lon", "lat"), coords={"lon": lon, "lat": lat})
    else:
        da = xr.DataArray(z_vals, dims=("lat", "lon"), coords={"lat": lat, "lon": lon})
    if singleton_time:
        da = da.expand_dims(time=[0])
    return lon, lat, z_vals, da


def _contour_path_vertices(contour_set) -> list[np.ndarray]:
    return [np.asarray(path.vertices, dtype=float) for path in contour_set.get_paths()]


class TestRasterPcolormeshDataArrayEntry:
    """Verify raster_pcolormesh single-DataArray shorthand matches explicit (lon, lat, data)."""

    @pytest.mark.parametrize("transposed", [False, True])
    @pytest.mark.parametrize("singleton_time", [False, True])
    def test_raster_pcolormesh_dataarray_matches_explicit(self, transposed, singleton_time):
        lon, lat, z_vals, da = _sample_scalar_dataarray(transposed=transposed, singleton_time=singleton_time)
        fig, (ax_ref, ax_pos, ax_kw, ax_gca) = plt.subplots(1, 4, figsize=(10, 2.5), dpi=60)
        try:
            ref = raster_pcolormesh(ax_ref, lon, lat, z_vals, resolution=(48, 36), dynamic=False)
            res_pos = raster_pcolormesh(ax_pos, da, resolution=(48, 36), dynamic=False)
            res_kw = raster_pcolormesh(da, ax=ax_kw, resolution=(48, 36), dynamic=False)
            plt.sca(ax_gca)
            res_gca = raster_pcolormesh(da, resolution=(48, 36), dynamic=False)

            ref_rgba = np.asarray(ref.image.get_array())
            for res, target_ax in ((res_pos, ax_pos), (res_kw, ax_kw), (res_gca, ax_gca)):
                np.testing.assert_array_equal(np.asarray(res.image.get_array()), ref_rgba)
                assert target_ax.get_xlim() == pytest.approx(ax_ref.get_xlim())
                assert target_ax.get_ylim() == pytest.approx(ax_ref.get_ylim())
        finally:
            plt.close(fig)

    def test_raster_pcolormesh_invalid_inputs_raise_clear_errors(self):
        lon, lat, _, _ = _sample_scalar_dataarray()
        da_3d = xr.DataArray(
            np.ones((2, 4, 5)),
            dims=("time", "lat", "lon"),
            coords={"time": [0, 1], "lat": np.arange(4.0), "lon": np.arange(5.0)},
        )
        da_no_coords = xr.DataArray(np.ones((4, 5)), dims=("row", "col"))

        fig, ax = plt.subplots()
        try:
            with pytest.raises(TypeError, match="raster_pcolormesh\\(\\) expects"):
                raster_pcolormesh(ax, lon, lat, resolution=(16, 12), dynamic=False)
            with pytest.raises(ValueError, match="2D DataArray"):
                raster_pcolormesh(ax, da_3d, resolution=(16, 12), dynamic=False)
            with pytest.raises(ValueError, match="lon and lat coordinates"):
                raster_pcolormesh(ax, da_no_coords, resolution=(16, 12), dynamic=False)
        finally:
            plt.close(fig)


class TestContourDataArrayEntry:
    """Verify arrow_contour and shadow_contourf DataArray coordinate extraction and parity."""

    @pytest.mark.parametrize("transposed", [False, True])
    @pytest.mark.parametrize("singleton_time", [False, True])
    def test_arrow_contour_dataarray_matches_explicit_1d(self, transposed, singleton_time):
        lon, lat, z_vals, da = _sample_scalar_dataarray(transposed=transposed, singleton_time=singleton_time)
        levels = np.linspace(-0.8, 0.8, 7)
        fig, (ax_ref, ax_da, ax_kw) = plt.subplots(1, 3, figsize=(9, 3), dpi=60)
        try:
            cs_ref = arrow_contour(ax_ref, lon, lat, z_vals, levels)
            cs_da = arrow_contour(ax_da, da, levels)
            cs_kw = arrow_contour(da, levels, ax=ax_kw)

            ref_paths = _contour_path_vertices(cs_ref)
            for cs, target_ax in ((cs_da, ax_da), (cs_kw, ax_kw)):
                actual_paths = _contour_path_vertices(cs)
                assert len(actual_paths) == len(ref_paths) > 0
                for p_act, p_ref in zip(actual_paths, ref_paths):
                    np.testing.assert_allclose(p_act, p_ref, rtol=1e-6, atol=1e-6)
                assert target_ax.get_xlim() == pytest.approx(ax_ref.get_xlim())
                assert target_ax.get_ylim() == pytest.approx(ax_ref.get_ylim())
                assert target_ax.get_xlabel() == ""
                assert target_ax.get_ylabel() == ""
                assert target_ax.get_title() == ""
        finally:
            plt.close(fig)

    def test_arrow_contour_dataarray_without_levels_and_curvilinear(self):
        lon2d, lat2d, z_vals, da_curv = _sample_scalar_dataarray(curvilinear=True)
        _, _, _, da_rect = _sample_scalar_dataarray()
        fig, (ax_ref, ax_curv, ax_auto) = plt.subplots(1, 3, figsize=(9, 3), dpi=60)
        try:
            cs_ref = arrow_contour(ax_ref, lon2d, lat2d, z_vals)
            cs_curv = arrow_contour(ax_curv, da_curv)
            cs_auto = arrow_contour(ax_auto, da_rect)

            ref_paths = _contour_path_vertices(cs_ref)
            curv_paths = _contour_path_vertices(cs_curv)
            assert len(curv_paths) == len(ref_paths) > 0
            for p_act, p_ref in zip(curv_paths, ref_paths):
                np.testing.assert_allclose(p_act, p_ref, rtol=1e-6, atol=1e-6)
            assert ax_auto.get_xlim() == pytest.approx((100.0, 140.0))
            assert ax_auto.get_ylim() == pytest.approx((10.0, 40.0))
            assert len(_contour_path_vertices(cs_auto)) > 0
        finally:
            plt.close(fig)

    @pytest.mark.parametrize("backend", ["standard", "fast"])
    @pytest.mark.parametrize("transposed", [False, True])
    def test_shadow_contourf_dataarray_matches_explicit_across_backends(self, backend, transposed):
        lon, lat, z_vals, da = _sample_scalar_dataarray(transposed=transposed, singleton_time=True)
        levels = np.linspace(-0.9, 0.9, 7)
        fig, (ax_ref, ax_da, ax_auto_lvl) = plt.subplots(1, 3, figsize=(9, 3), dpi=60)
        try:
            cs_ref = shadow_contourf(ax_ref, lon, lat, z_vals, levels, shadow_backend=backend)
            cs_da = shadow_contourf(ax_da, da, levels, shadow_backend=backend)
            cs_auto = shadow_contourf(ax_auto_lvl, da, shadow_backend=backend)

            assert getattr(cs_da, "_skyborn_shadow_backend") == backend
            assert getattr(cs_auto, "_skyborn_shadow_backend") == backend
            ref_paths = _contour_path_vertices(cs_ref)
            actual_paths = _contour_path_vertices(cs_da)
            assert len(actual_paths) == len(ref_paths) > 0
            for p_act, p_ref in zip(actual_paths, ref_paths):
                np.testing.assert_allclose(p_act, p_ref, rtol=1e-6, atol=1e-6)
            assert ax_da.get_xlim() == pytest.approx(ax_ref.get_xlim())
            assert ax_da.get_ylim() == pytest.approx(ax_ref.get_ylim())
            assert ax_auto_lvl.get_xlim() == pytest.approx((100.0, 140.0))
            assert ax_auto_lvl.get_ylim() == pytest.approx((10.0, 40.0))
            assert ax_da.get_xlabel() == ""
            assert ax_da.get_ylabel() == ""
        finally:
            plt.close(fig)

    @pytest.mark.parametrize("backend", ["standard", "fast"])
    def test_shadow_contourf_curvilinear_dataarray_matches_explicit(self, backend):
        lon2d, lat2d, z_vals, da_curv = _sample_scalar_dataarray(curvilinear=True)
        levels = np.linspace(-0.9, 0.9, 7)
        fig, (ax_ref, ax_da) = plt.subplots(1, 2, figsize=(6, 3), dpi=60)
        try:
            cs_ref = shadow_contourf(ax_ref, lon2d, lat2d, z_vals, levels, shadow_backend=backend)
            cs_da = shadow_contourf(ax_da, da_curv, levels, shadow_backend=backend)

            ref_paths = _contour_path_vertices(cs_ref)
            actual_paths = _contour_path_vertices(cs_da)
            assert len(actual_paths) == len(ref_paths) > 0
            for p_act, p_ref in zip(actual_paths, ref_paths):
                np.testing.assert_allclose(p_act, p_ref, rtol=1e-6, atol=1e-6)
        finally:
            plt.close(fig)

    def test_contour_invalid_dataarray_inputs_raise_value_error(self):
        da_3d = xr.DataArray(
            np.ones((2, 4, 5)),
            dims=("time", "lat", "lon"),
            coords={"time": [0, 1], "lat": np.arange(4.0), "lon": np.arange(5.0)},
        )
        da_no_coords = xr.DataArray(np.ones((4, 5)), dims=("row", "col"))
        fig, ax = plt.subplots()
        try:
            with pytest.raises(ValueError, match="time"):
                arrow_contour(ax, da_3d)
            with pytest.raises(ValueError, match="row"):
                arrow_contour(ax, da_no_coords)
            with pytest.raises(ValueError, match="time"):
                shadow_contourf(ax, da_3d)
            with pytest.raises(ValueError, match="row"):
                shadow_contourf(ax, da_no_coords)
        finally:
            plt.close(fig)


class TestLicPlotDataArrayAndDatasetEntry:
    """Verify lic_plot DataArray pair and Dataset call styles and rectilinear guards."""

    @pytest.mark.parametrize("transposed", [False, True])
    @pytest.mark.parametrize("descending_lat", [False, True])
    def test_lic_plot_dataarray_pair_matches_explicit_arrays(self, transposed, descending_lat):
        lon, lat, u_vals, v_vals, u_da, v_da = _sample_wind_dataarrays(
            transposed=transposed,
            descending_lat=descending_lat,
            singleton_time=True,
        )
        speed_vals = np.hypot(u_vals, v_vals)
        speed_da = xr.DataArray(
            speed_vals.T if transposed else speed_vals,
            dims=("lon", "lat") if transposed else ("lat", "lon"),
            coords={"lon": lon, "lat": lat},
        ).expand_dims(time=[0])

        fig, (ax_ref, ax_pos, ax_kw, ax_gca) = plt.subplots(1, 4, figsize=(10, 2.5), dpi=60)
        try:
            ref = lic_plot(
                ax_ref,
                lon,
                lat,
                u_vals,
                v_vals,
                scalar=speed_vals,
                seed=5,
                kernel_length=15,
                resolution=(48, 36),
                dynamic=False,
            )
            res_pos = lic_plot(
                ax_pos,
                u_da,
                v_da,
                scalar=speed_da,
                seed=5,
                kernel_length=15,
                resolution=(48, 36),
                dynamic=False,
            )
            res_kw = lic_plot(
                u_da,
                v_da,
                ax=ax_kw,
                scalar=speed_da,
                seed=5,
                kernel_length=15,
                resolution=(48, 36),
                dynamic=False,
            )
            plt.sca(ax_gca)
            res_gca = lic_plot(
                u_da,
                v_da,
                scalar=speed_da,
                seed=5,
                kernel_length=15,
                resolution=(48, 36),
                dynamic=False,
            )

            ref_rgba = np.asarray(ref.image.get_array())
            for res, target_ax in ((res_pos, ax_pos), (res_kw, ax_kw), (res_gca, ax_gca)):
                np.testing.assert_array_equal(np.asarray(res.image.get_array()), ref_rgba)
                assert target_ax.get_xlim() == pytest.approx(ax_ref.get_xlim())
                assert target_ax.get_ylim() == pytest.approx(ax_ref.get_ylim())
        finally:
            plt.close(fig)

    def test_lic_plot_dataset_with_scalar_name_and_isel_matches_explicit(self):
        lon, lat, u_vals, v_vals, u_da, v_da = _sample_wind_dataarrays(descending_lat=True)
        speed_vals = np.hypot(u_vals, v_vals)
        u_3d = xr.concat([u_da, u_da * 2.0], dim="time").assign_coords(time=[0, 1])
        v_3d = xr.concat([v_da, v_da * 2.0], dim="time").assign_coords(time=[0, 1])
        speed_3d = xr.DataArray(
            np.stack([speed_vals, speed_vals * 2.0], axis=0),
            dims=("time", "lat", "lon"),
            coords={"time": [0, 1], "lat": lat, "lon": lon},
        )
        ds = xr.Dataset({"u": u_3d, "v": v_3d, "speed": speed_3d})

        fig, (ax_ref, ax_ds_inferred, ax_ds_explicit, ax_ds_kw) = plt.subplots(
            1, 4, figsize=(10, 2.5), dpi=60
        )
        try:
            ref = lic_plot(
                ax_ref,
                lon,
                lat,
                u_vals,
                v_vals,
                scalar=speed_vals,
                seed=11,
                kernel_length=15,
                resolution=(48, 36),
                dynamic=False,
            )
            res_inferred = lic_plot(
                ds,
                u="u",
                v="v",
                scalar="speed",
                isel={"time": 0},
                ax=ax_ds_inferred,
                seed=11,
                kernel_length=15,
                resolution=(48, 36),
                dynamic=False,
            )
            res_explicit = lic_plot(
                ds,
                x="lon",
                y="lat",
                u="u",
                v="v",
                scalar=speed_3d,
                isel={"time": 0},
                ax=ax_ds_explicit,
                seed=11,
                kernel_length=15,
                resolution=(48, 36),
                dynamic=False,
            )
            res_kw = lic_plot(
                ds=ds,
                u="u",
                v="v",
                scalar="speed",
                isel={"time": 0},
                ax=ax_ds_kw,
                seed=11,
                kernel_length=15,
                resolution=(48, 36),
                dynamic=False,
            )

            ref_rgba = np.asarray(ref.image.get_array())
            for res in (res_inferred, res_explicit, res_kw):
                np.testing.assert_array_equal(np.asarray(res.image.get_array()), ref_rgba)
        finally:
            plt.close(fig)

    def test_lic_plot_rejects_curvilinear_and_invalid_inputs(self):
        lon2d, lat2d, z_vals, da_curv = _sample_scalar_dataarray(curvilinear=True)
        ds_curv = xr.Dataset(
            {
                "u": (("j", "i"), z_vals),
                "v": (("j", "i"), z_vals),
            },
            coords={"lon": (("j", "i"), lon2d), "lat": (("j", "i"), lat2d)},
        )
        _, _, u_vals, v_vals, u_da, _ = _sample_wind_dataarrays()
        v_wrong_dims = xr.DataArray(
            np.ones((7, 9)),
            dims=("y_other", "x_other"),
            coords={"y_other": np.arange(7.0), "x_other": np.arange(9.0)},
        )
        da_3d = xr.DataArray(
            np.ones((2, 4, 5)),
            dims=("time", "lat", "lon"),
            coords={"time": [0, 1], "lat": np.arange(4.0), "lon": np.arange(5.0)},
        )
        ds_rect = xr.Dataset({"u": u_da, "v": u_da})

        fig, ax = plt.subplots()
        try:
            with pytest.raises(ValueError, match="1D rectilinear"):
                lic_plot(ax, da_curv, da_curv, resolution=(24, 18), dynamic=False)
            with pytest.raises(ValueError, match="1D rectilinear"):
                lic_plot(ds_curv, u="u", v="v", ax=ax, resolution=(24, 18), dynamic=False)
            with pytest.raises(ValueError, match="y_other"):
                lic_plot(ax, u_da, v_wrong_dims, resolution=(24, 18), dynamic=False)
            with pytest.raises(ValueError, match="time"):
                lic_plot(ax, da_3d, da_3d, resolution=(24, 18), dynamic=False)
            with pytest.raises(KeyError, match="missing_scalar"):
                lic_plot(
                    ds_rect,
                    u="u",
                    v="v",
                    scalar="missing_scalar",
                    ax=ax,
                    resolution=(24, 18),
                    dynamic=False,
                )
            with pytest.raises(TypeError, match="xarray.DataArray"):
                lic_plot(ax, u_vals, v_vals, resolution=(24, 18), dynamic=False)
            with pytest.raises(TypeError, match="isel"):
                lic_plot(ax, u_da, u_da, isel={"time": 0}, resolution=(24, 18), dynamic=False)
        finally:
            plt.close(fig)
