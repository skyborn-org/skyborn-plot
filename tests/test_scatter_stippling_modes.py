"""Regression tests for isotropic display-space thinning and stippling pattern modes."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pytest
import xarray as xr

from skybornplot import scatter as public_scatter
from skybornplot.nclcurly_core import generate_pattern_candidates


def _directional_spacing_ratio(pts_px: np.ndarray, cone_deg: float = 15.0) -> float:
    diff = pts_px[:, None, :] - pts_px[None, :, :]
    dist = np.hypot(diff[..., 0], diff[..., 1])
    np.fill_diagonal(dist, np.inf)
    ang = np.abs(np.degrees(np.arctan2(diff[..., 1], diff[..., 0])))
    horiz = np.where((ang < cone_deg) | (ang > 180.0 - cone_deg), dist, np.inf).min(
        axis=1
    )
    vert = np.where(
        (ang > 90.0 - cone_deg) & (ang < 90.0 + cone_deg), dist, np.inf
    ).min(axis=1)
    h_med = float(np.median(horiz[np.isfinite(horiz)]))
    v_med = float(np.median(vert[np.isfinite(vert)]))
    return h_med / v_med


def _second_moment_isotropy(pts_px: np.ndarray) -> float:
    diff = pts_px[:, None, :] - pts_px[None, :, :]
    dist = np.hypot(diff[..., 0], diff[..., 1])
    np.fill_diagonal(dist, np.inf)
    d_min = dist.min(axis=1)
    cutoff = 1.25 * float(np.median(d_min))
    mask = dist <= cutoff
    dx = diff[..., 0][mask]
    dy = diff[..., 1][mask]
    return float(np.sqrt(np.mean(dx * dx) / np.mean(dy * dy)))


class TestIsotropicThinningIssue36:
    @pytest.mark.parametrize("placement", ["points", "cells"])
    @pytest.mark.parametrize(
        "figsize,xlim,ylim",
        [
            ((9, 3), (0.0, 180.0), (0.0, 60.0)),
            ((3, 9), (0.0, 60.0), (0.0, 180.0)),
        ],
    )
    def test_non_square_axes_are_isotropic(self, placement, figsize, xlim, ylim):
        x = np.arange(xlim[0] + 0.5, xlim[1], 1.0)
        y = np.arange(ylim[0] + 0.5, ylim[1], 1.0)
        x2d, y2d = np.meshgrid(x, y)
        mask = np.ones_like(x2d, dtype=bool)

        fig, ax = plt.subplots(figsize=figsize, dpi=100)
        try:
            ax.set_xlim(*xlim)
            ax.set_ylim(*ylim)
            ax.set_aspect("equal")
            fig.canvas.draw()
            coll = public_scatter(
                ax,
                x2d,
                y2d,
                where=mask,
                placement=placement,
                density=1.8,
                s=2,
                c="k",
            )
            pts_px = ax.transData.transform(np.asarray(coll.get_offsets(), dtype=float))
            ratio = _directional_spacing_ratio(pts_px, cone_deg=15.0)
            assert 0.85 <= ratio <= 1.15
        finally:
            plt.close(fig)

    def test_predraw_equal_aspect_matches_postdraw(self):
        lon = np.arange(0.0, 180.0, 1.0)
        lat = np.arange(0.0, 60.0, 1.0)
        lon2d, lat2d = np.meshgrid(lon, lat)
        mask = np.ones_like(lon2d, dtype=bool)

        fig1, ax1 = plt.subplots(figsize=(9, 3), dpi=100)
        fig2, ax2 = plt.subplots(figsize=(9, 3), dpi=100)
        try:
            ax1.set_xlim(0.0, 180.0)
            ax1.set_ylim(0.0, 60.0)
            ax1.set_aspect("equal")
            # Intentionally skip fig1.canvas.draw() before calling scatter.
            c1 = public_scatter(ax1, lon2d, lat2d, where=mask, density=1.4, s=2, c="k")
            fig1.canvas.draw()
            pts1 = ax1.transData.transform(np.asarray(c1.get_offsets(), dtype=float))

            ax2.set_xlim(0.0, 180.0)
            ax2.set_ylim(0.0, 60.0)
            ax2.set_aspect("equal")
            fig2.canvas.draw()
            c2 = public_scatter(ax2, lon2d, lat2d, where=mask, density=1.4, s=2, c="k")
            pts2 = ax2.transData.transform(np.asarray(c2.get_offsets(), dtype=float))

            np.testing.assert_allclose(c1.get_offsets(), c2.get_offsets())
            assert 0.85 <= _directional_spacing_ratio(pts1, cone_deg=15.0) <= 1.15
            assert 0.85 <= _directional_spacing_ratio(pts2, cone_deg=15.0) <= 1.15
        finally:
            plt.close(fig1)
            plt.close(fig2)

    def test_predraw_cartopy_geoaxes_is_isotropic(self):
        ccrs = pytest.importorskip("cartopy.crs")
        lon = np.arange(-120.0, 60.0, 1.5)
        lat = np.arange(-20.0, 40.0, 1.5)
        mask = np.ones((lat.size, lon.size), dtype=bool)

        fig = plt.figure(figsize=(9, 3), dpi=100)
        try:
            ax = fig.add_subplot(111, projection=ccrs.PlateCarree())
            ax.set_extent([-120.0, 60.0, -20.0, 40.0], crs=ccrs.PlateCarree())
            # No canvas.draw() prior to scatter.
            coll = public_scatter(
                ax,
                lon,
                lat,
                where=mask,
                density=1.5,
                s=2,
                c="k",
                transform=ccrs.PlateCarree(),
            )
            fig.canvas.draw()
            pts_px = ax.transData.transform(np.asarray(coll.get_offsets(), dtype=float))
            ratio = _directional_spacing_ratio(pts_px, cone_deg=15.0)
            assert 0.85 <= ratio <= 1.15
        finally:
            plt.close(fig)


class TestPatternModesIssue37:
    def test_placement_pattern_defaults_to_hex_and_auto_promotes(self):
        x = np.linspace(0.0, 10.0, 21)
        y = np.linspace(0.0, 5.0, 11)
        mask = np.ones((y.size, x.size), dtype=bool)

        fig, ax = plt.subplots(figsize=(8, 4), dpi=100)
        try:
            ax.set_xlim(0.0, 10.0)
            ax.set_ylim(0.0, 5.0)
            fig.canvas.draw()
            c_default = public_scatter(
                ax, x, y, where=mask, placement="pattern", distance=0.05, s=3, c="k"
            )
            c_hex = public_scatter(
                ax,
                x,
                y,
                where=mask,
                placement="pattern",
                pattern="hex",
                distance=0.05,
                s=3,
                c="k",
            )
            c_auto = public_scatter(
                ax, x, y, where=mask, pattern="hex", distance=0.05, s=3, c="k"
            )
            np.testing.assert_allclose(c_default.get_offsets(), c_hex.get_offsets())
            np.testing.assert_allclose(c_auto.get_offsets(), c_hex.get_offsets())
        finally:
            plt.close(fig)

    @pytest.mark.parametrize(
        "figsize,xlim,ylim",
        [
            ((9, 3), (0.0, 180.0), (0.0, 60.0)),
            ((3, 9), (0.0, 60.0), (0.0, 180.0)),
        ],
    )
    @pytest.mark.parametrize("pattern", ["hex", "ncl", "poisson"])
    def test_pattern_modes_are_isotropic_on_non_square_axes(
        self, pattern, figsize, xlim, ylim
    ):
        x = np.linspace(xlim[0] + 1.0, xlim[1] - 1.0, 60)
        y = np.linspace(ylim[0] + 1.0, ylim[1] - 1.0, 60)
        mask = np.ones((y.size, x.size), dtype=bool)

        fig, ax = plt.subplots(figsize=figsize, dpi=100)
        try:
            ax.set_xlim(*xlim)
            ax.set_ylim(*ylim)
            ax.set_aspect("equal")
            fig.canvas.draw()
            coll = public_scatter(
                ax,
                x,
                y,
                where=mask,
                placement="pattern",
                pattern=pattern,
                distance=0.04,
                seed=7,
                s=2,
                c="k",
            )
            pts_px = ax.transData.transform(np.asarray(coll.get_offsets(), dtype=float))
            assert len(pts_px) > 30
            if pattern == "hex":
                assert 0.95 <= _second_moment_isotropy(pts_px) <= 1.05
                assert 0.85 <= _directional_spacing_ratio(pts_px, cone_deg=30.0) <= 1.15
            else:
                cone = 30.0 if pattern == "ncl" else 20.0
                assert 0.85 <= _directional_spacing_ratio(pts_px, cone_deg=cone) <= 1.15
        finally:
            plt.close(fig)

    @pytest.mark.parametrize("angle", [45.0, 30.0])
    def test_ncl_pattern_matches_sfnorm_reference(self, angle):
        vw, vh = 400.0, 200.0
        corners = np.array([[[0.0, 0.0], [vw, 0.0], [vw, vh], [0.0, vh]]], dtype=float)
        spacing = 0.05
        pts, pos = generate_pattern_candidates(
            corners, corners, 0.0, 0.0, vw, vh, spacing, pattern="ncl", angle=angle
        )
        assert np.all(pos == 0)

        rad = np.deg2rad(angle)
        xco, yco = np.cos(rad), np.sin(rad)
        expected = []
        for jsp in range(-40, 41):
            spj = jsp * spacing
            for isp in range(-40, 41):
                dfb = isp * spacing
                u = xco * dfb + yco * spj
                v = yco * dfb - xco * spj
                if -1e-9 <= u <= 1.0 + 1e-9 and -1e-9 <= v <= (vh / vw) + 1e-9:
                    expected.append([u * vw, v * vw])
        expected_arr = np.asarray(expected, dtype=float)
        assert pts.shape == expected_arr.shape
        diff = np.abs(pts[:, None, :] - expected_arr[None, :, :]).max(axis=2)
        assert float(diff.min(axis=1).max()) < 1e-12
        assert float(diff.min(axis=0).max()) < 1e-12

    @pytest.mark.parametrize("pattern", ["hex", "ncl"])
    def test_mixed_resolution_masks_stay_phase_locked(self, pattern):
        lon_fine = np.arange(0.5, 90.0, 1.0)
        lon_coarse = np.arange(91.25, 180.0, 2.5)
        lat_fine = np.arange(0.5, 60.0, 1.0)
        lat_coarse = np.arange(1.25, 60.0, 2.5)

        fig, ax = plt.subplots(figsize=(9, 3), dpi=100)
        try:
            ax.set_xlim(0.0, 180.0)
            ax.set_ylim(0.0, 60.0)
            ax.set_aspect("equal")
            fig.canvas.draw()
            c_left = public_scatter(
                ax,
                lon_fine,
                lat_fine,
                where=np.ones((lat_fine.size, lon_fine.size), dtype=bool),
                placement="pattern",
                pattern=pattern,
                distance=0.03,
            )
            c_right = public_scatter(
                ax,
                lon_coarse,
                lat_coarse,
                where=np.ones((lat_coarse.size, lon_coarse.size), dtype=bool),
                placement="pattern",
                pattern=pattern,
                distance=0.03,
            )
            # Same-area left and right halves should have nearly identical dot counts.
            n_left = len(c_left.get_offsets())
            n_right = len(c_right.get_offsets())
            assert n_left > 50 and n_right > 50
            assert 0.90 <= (n_left / n_right) <= 1.10

            # No points from left and right should violate global spacing at the seam.
            px_left = ax.transData.transform(np.asarray(c_left.get_offsets(), float))
            px_right = ax.transData.transform(np.asarray(c_right.get_offsets(), float))
            cross = np.hypot(
                px_left[:, None, 0] - px_right[None, :, 0],
                px_left[:, None, 1] - px_right[None, :, 1],
            )
            min_px = 0.03 * max(ax.bbox.width, ax.bbox.height)
            assert float(cross.min()) >= min_px - 1e-6
        finally:
            plt.close(fig)

    def test_poisson_and_blue_noise_determinism_and_alias(self):
        x = np.linspace(0.0, 100.0, 40)
        y = np.linspace(0.0, 40.0, 20)
        mask = np.ones((y.size, x.size), dtype=bool)

        fig, ax = plt.subplots(figsize=(8, 4), dpi=100)
        try:
            ax.set_xlim(0.0, 100.0)
            ax.set_ylim(0.0, 40.0)
            fig.canvas.draw()
            c1 = public_scatter(
                ax,
                x,
                y,
                where=mask,
                placement="pattern",
                pattern="poisson",
                distance=0.04,
                seed=11,
            )
            c2 = public_scatter(
                ax,
                x,
                y,
                where=mask,
                placement="pattern",
                pattern="blue_noise",
                distance=0.04,
                seed=11,
            )
            c3 = public_scatter(
                ax,
                x,
                y,
                where=mask,
                placement="pattern",
                pattern="poisson",
                distance=0.04,
                seed=99,
            )
            np.testing.assert_allclose(c1.get_offsets(), c2.get_offsets())
            assert not np.array_equal(c1.get_offsets(), c3.get_offsets())
        finally:
            plt.close(fig)

    def test_pattern_style_subsetting_and_cartopy_seam_guard(self):
        x = np.linspace(0.0, 10.0, 10)
        y = np.linspace(0.0, 10.0, 10)
        mask = np.ones((10, 10), dtype=bool)
        sizes = np.arange(100, dtype=float).reshape(10, 10) + 2.0
        colors = np.arange(100, dtype=float).reshape(10, 10)
        lw = colors * 0.05 + 0.2

        fig, ax = plt.subplots(figsize=(5, 5), dpi=100)
        try:
            ax.set_xlim(0.0, 10.0)
            ax.set_ylim(0.0, 10.0)
            fig.canvas.draw()
            coll = public_scatter(
                ax,
                x,
                y,
                s=sizes,
                c=colors,
                linewidths=lw,
                where=mask,
                placement="pattern",
                pattern="hex",
                distance=0.08,
                cmap="viridis",
            )
            n = len(coll.get_offsets())
            assert n > 0
            assert len(coll.get_sizes()) == n
            assert len(coll.get_array()) == n
            assert len(coll.get_linewidths()) == n
        finally:
            plt.close(fig)

        ccrs = pytest.importorskip("cartopy.crs")
        from types import SimpleNamespace

        from skybornplot._shared.coords import _is_geographic_crs

        assert _is_geographic_crs(ccrs.PlateCarree()) is True
        assert _is_geographic_crs(ccrs.PlateCarree(central_longitude=180)) is True
        assert _is_geographic_crs(ccrs.Geodetic()) is True
        assert _is_geographic_crs(ccrs.Robinson()) is False
        assert (
            _is_geographic_crs(
                SimpleNamespace(
                    is_geographic=False,
                    proj4_params={"proj": "eqc", "to_meter": 1.0},
                )
            )
            is False
        )
        fig_geo = plt.figure(figsize=(8, 4), dpi=100)
        try:
            ax_geo = fig_geo.add_subplot(
                111, projection=ccrs.Robinson(central_longitude=180)
            )
            ax_geo.set_global()
            lon = np.linspace(0.0, 355.0, 72)
            lat = np.linspace(-80.0, 80.0, 33)
            coll_geo = public_scatter(
                ax_geo,
                lon,
                lat,
                where=np.ones((lat.size, lon.size), dtype=bool),
                placement="pattern",
                pattern="hex",
                distance=0.04,
                transform=ccrs.PlateCarree(),
            )
            offs = np.asarray(coll_geo.get_offsets(), dtype=float)
            assert len(offs) > 50
            assert np.all(np.isfinite(offs))
        finally:
            plt.close(fig_geo)

        # Dateline-crossing curvilinear grid and polar latitude clamping with pattern="hex".
        lon_dl = np.array(
            [
                [178.0, 179.5, -179.0, -177.5],
                [-179.5, -178.0, -176.5, -175.0],
                [-177.0, -175.5, -174.0, -172.5],
            ]
        )
        lat_dl = np.array(
            [
                [10.0, 10.2, 10.4, 10.6],
                [12.0, 12.2, 12.4, 12.6],
                [14.0, 14.2, 14.4, 14.6],
            ]
        )
        fig_dl = plt.figure(figsize=(6, 4), dpi=100)
        try:
            ax_dl = fig_dl.add_subplot(
                111, projection=ccrs.Robinson(central_longitude=180)
            )
            ax_dl.set_extent([165.0, 200.0, 0.0, 25.0], crs=ccrs.PlateCarree())
            sc_dl = public_scatter(
                ax_dl,
                lon_dl,
                lat_dl,
                where=np.ones_like(lon_dl, dtype=bool),
                placement="pattern",
                pattern="hex",
                distance=0.03,
                transform=ccrs.PlateCarree(),
            )
            offs_dl = np.asarray(sc_dl.get_offsets(), dtype=float)
            assert len(offs_dl) > 10
            lons_360 = np.mod(offs_dl[:, 0], 360.0)
            assert lons_360.min() > 170.0 and lons_360.max() < 195.0
        finally:
            plt.close(fig_dl)

        # Projected meter coordinates must remain unclipped and un-wrapped.
        x_m = np.array(
            [
                [0.0, 500000.0, 1000000.0],
                [100000.0, 600000.0, 1100000.0],
                [200000.0, 700000.0, 1200000.0],
            ]
        )
        y_m = np.array(
            [
                [0.0, 50000.0, 100000.0],
                [500000.0, 550000.0, 600000.0],
                [1000000.0, 1050000.0, 1100000.0],
            ]
        )
        fig_m = plt.figure(figsize=(6, 4), dpi=100)
        try:
            ax_m = fig_m.add_subplot(111, projection=ccrs.Robinson())
            ax_m.set_global()
            sc_m = public_scatter(
                ax_m,
                x_m,
                y_m,
                where=np.ones_like(x_m, dtype=bool),
                placement="pattern",
                pattern="hex",
                distance=0.015,
            )
            offs_m = np.asarray(sc_m.get_offsets(), dtype=float)
            assert len(offs_m) > 0
            assert offs_m[:, 0].max() > 900_000.0
            assert offs_m[:, 1].max() > 900_000.0
        finally:
            plt.close(fig_m)


class TestPointThinningModesIssue37:
    def test_hexbin_permutation_invariant_and_preserves_input_coords(self):
        rng = np.random.default_rng(1234)
        x = rng.uniform(0.0, 180.0, 600)
        y = rng.uniform(0.0, 60.0, 600)
        orig_set = {(round(float(a), 12), round(float(b), 12)) for a, b in zip(x, y)}

        fig, ax = plt.subplots(figsize=(9, 3), dpi=100)
        try:
            ax.set_xlim(0.0, 180.0)
            ax.set_ylim(0.0, 60.0)
            ax.set_aspect("equal")
            fig.canvas.draw()
            base = public_scatter(
                ax, x, y, thin_method="hexbin", distance=0.04, s=4, c="k"
            )
            base_offs = np.asarray(base.get_offsets(), dtype=float)
            assert len(base_offs) > 10
            for px, py in base_offs:
                assert (round(float(px), 12), round(float(py), 12)) in orig_set

            for _ in range(5):
                perm = rng.permutation(x.size)
                shuf = public_scatter(
                    ax,
                    x[perm],
                    y[perm],
                    thin_method="hexbin",
                    distance=0.04,
                    s=4,
                    c="k",
                )
                np.testing.assert_array_equal(shuf.get_offsets(), base_offs)
        finally:
            plt.close(fig)

    def test_priority_and_poisson_thinning_including_dataarray_and_nan(self):
        lon = xr.DataArray(
            np.arange(0.0, 20.0, 1.0), dims=("lon",), coords={"lon": np.arange(20.0)}
        )
        lat = xr.DataArray(
            np.arange(0.0, 10.0, 1.0), dims=("lat",), coords={"lat": np.arange(10.0)}
        )
        mask = np.ones((10, 20), dtype=bool)
        prio_arr = np.zeros((20, 10), dtype=float)
        prio_arr[10, 5] = 999.0
        prio_arr[9, 5] = np.nan
        prio_da = xr.DataArray(prio_arr, dims=("lon", "lat"), coords={"lon": lon, "lat": lat})

        fig, ax = plt.subplots(figsize=(8, 4), dpi=100)
        try:
            ax.set_xlim(0.0, 19.0)
            ax.set_ylim(0.0, 9.0)
            fig.canvas.draw()
            c_prio = public_scatter(
                ax,
                lon,
                lat,
                where=mask,
                priority=prio_da,
                distance=0.25,
                s=5,
                c="r",
            )
            offs = np.asarray(c_prio.get_offsets(), dtype=float)
            assert np.any((offs[:, 0] == 10.0) & (offs[:, 1] == 5.0))
            assert not np.any((offs[:, 0] == 9.0) & (offs[:, 1] == 5.0))

            c_p1 = public_scatter(
                ax, lon, lat, where=mask, thin_method="poisson", distance=0.08, seed=7
            )
            c_p2 = public_scatter(
                ax, lon, lat, where=mask, thin_method="poisson", distance=0.08, seed=7
            )
            c_p3 = public_scatter(
                ax, lon, lat, where=mask, thin_method="poisson", distance=0.08, seed=8
            )
            np.testing.assert_array_equal(c_p1.get_offsets(), c_p2.get_offsets())
            assert not np.array_equal(c_p1.get_offsets(), c_p3.get_offsets())

            # Flattened, pre-filtered, and MaskedArray priority inputs.
            sel_mask = np.zeros((10, 20), dtype=bool)
            sel_mask[5, 9:12] = True
            prio_ma = np.ma.array(
                np.array([1.0, 50.0, 2.0]), mask=np.array([False, True, False])
            )
            c_pref = public_scatter(
                ax, lon, lat, where=sel_mask, priority=prio_ma, distance=0.25
            )
            pref_offs = np.asarray(c_pref.get_offsets(), dtype=float)
            np.testing.assert_allclose(pref_offs, np.array([[11.0, 5.0]]))

            prio_flat = np.zeros(200, dtype=float)
            prio_flat[5 * 20 + 10] = 42.0
            c_flat = public_scatter(
                ax, lon, lat, where=mask, priority=prio_flat, distance=0.25
            )
            flat_offs = np.asarray(c_flat.get_offsets(), dtype=float)
            assert np.any((flat_offs[:, 0] == 10.0) & (flat_offs[:, 1] == 5.0))
        finally:
            plt.close(fig)

    @pytest.mark.parametrize("thin_method", ["hexbin", "poisson"])
    @pytest.mark.parametrize(
        "figsize,xlim,ylim",
        [
            ((9, 3), (0.0, 180.0), (0.0, 60.0)),
            ((3, 9), (0.0, 60.0), (0.0, 180.0)),
        ],
    )
    def test_point_thinning_modes_are_isotropic_on_non_square_axes(
        self, thin_method, figsize, xlim, ylim
    ):
        x = np.arange(xlim[0] + 0.5, xlim[1], 1.0)
        y = np.arange(ylim[0] + 0.5, ylim[1], 1.0)
        x2d, y2d = np.meshgrid(x, y)
        mask = np.ones_like(x2d, dtype=bool)
        fig, ax = plt.subplots(figsize=figsize, dpi=100)
        try:
            ax.set_xlim(*xlim)
            ax.set_ylim(*ylim)
            ax.set_aspect("equal")
            fig.canvas.draw()
            coll = public_scatter(
                ax,
                x2d,
                y2d,
                where=mask,
                thin_method=thin_method,
                distance=0.04 if thin_method == "hexbin" else 0.025,
                seed=13,
            )
            pts_px = ax.transData.transform(np.asarray(coll.get_offsets(), dtype=float))
            assert len(pts_px) > 30
            if thin_method == "hexbin":
                assert 0.85 <= _directional_spacing_ratio(pts_px, cone_deg=30.0) <= 1.15
                assert 0.90 <= _second_moment_isotropy(pts_px) <= 1.10
            else:
                assert 0.85 <= _directional_spacing_ratio(pts_px, cone_deg=20.0) <= 1.15
        finally:
            plt.close(fig)

    def test_validation_errors(self):
        x = np.linspace(0.0, 10.0, 10)
        y = np.linspace(0.0, 10.0, 10)
        mask = np.ones((10, 10), dtype=bool)
        fig, ax = plt.subplots(figsize=(4, 4))
        try:
            with pytest.raises(ValueError, match="placement"):
                public_scatter(ax, x, y, where=mask, placement="bad")
            with pytest.raises(ValueError, match="pattern cannot be used"):
                public_scatter(ax, x, y, where=mask, placement="points", pattern="hex")
            with pytest.raises(ValueError, match="pattern must be one of"):
                public_scatter(ax, x, y, where=mask, placement="pattern", pattern="bad")
            with pytest.raises(ValueError, match="thin_method cannot be used"):
                public_scatter(
                    ax, x, y, where=mask, placement="pattern", thin_method="hexbin"
                )
            with pytest.raises(ValueError, match="priority cannot be used"):
                public_scatter(
                    ax,
                    x,
                    y,
                    where=mask,
                    placement="pattern",
                    priority=np.ones((10, 10)),
                )
            with pytest.raises(ValueError, match="thin_method must be one of"):
                public_scatter(ax, x, y, where=mask, thin_method="bad")
            with pytest.raises(ValueError, match="angle"):
                public_scatter(
                    ax, x, y, where=mask, placement="pattern", angle=float("nan")
                )
            with pytest.raises(ValueError, match="seed"):
                public_scatter(ax, x, y, where=mask, thin_method="poisson", seed=-1)
            with pytest.raises(ValueError, match="seed"):
                public_scatter(ax, x, y, where=mask, thin_method="poisson", seed=True)
            with pytest.raises(ValueError, match="seed"):
                public_scatter(
                    ax, x, y, where=mask, thin_method="poisson", seed=1 << 64
                )
            with pytest.raises(ValueError, match="seed"):
                public_scatter(
                    ax,
                    x,
                    y,
                    where=mask,
                    placement="pattern",
                    pattern="poisson",
                    seed=1 << 64,
                )
            # seed=0 must be accepted cleanly and remain deterministic.
            c_s0_a = public_scatter(
                ax, x, y, where=mask, thin_method="poisson", distance=0.1, seed=0
            )
            c_s0_b = public_scatter(
                ax, x, y, where=mask, thin_method="poisson", distance=0.1, seed=0
            )
            np.testing.assert_array_equal(c_s0_a.get_offsets(), c_s0_b.get_offsets())
            with pytest.raises(ValueError, match="priority shape"):
                public_scatter(ax, x, y, where=mask, priority=np.ones((3, 3)))
            with pytest.raises(ValueError, match="gridded coordinates"):
                public_scatter(ax, x, y, placement="pattern")
            with pytest.raises(ValueError, match="too many candidate dots"):
                public_scatter(ax, x, y, where=mask, placement="pattern", distance=1e-5)

            # All PatternConfig fields are forwarded across the PyO3 boundary.
            unit_quad = np.array(
                [[[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0]]],
                dtype=float,
            )
            with pytest.raises(ValueError, match="max_candidates"):
                generate_pattern_candidates(
                    unit_quad,
                    unit_quad,
                    0.0,
                    0.0,
                    100.0,
                    100.0,
                    0.01,
                    pattern="hex",
                    max_candidates=10,
                    seam_viewport_frac=0.35,
                    seam_diag_ratio=8.0,
                )
        finally:
            plt.close(fig)
