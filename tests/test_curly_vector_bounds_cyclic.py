"""Tests for magnitude bounds, cyclic wrapping, polar, and zero-field labels."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pytest
import xarray as xr
from skybornplot import curly_vector, curly_vector_key
from skybornplot._core.result import CurlyVectorPlotSet


def _cartesian_grid(nx: int = 9, ny: int = 7):
    x = np.linspace(0.0, float(nx - 1), nx)
    y = np.linspace(0.0, float(ny - 1), ny)
    return x, y


def test_magnitude_bounds_validation():
    x, y = _cartesian_grid(5, 5)
    u = np.ones((5, 5), dtype=float)
    v = np.zeros((5, 5), dtype=float)
    fig, ax = plt.subplots(figsize=(5, 4))
    try:
        for bad_min in (-0.1, np.nan, np.inf, -np.inf, True, "bad"):
            with pytest.raises(ValueError, match="min_magnitude"):
                curly_vector(ax, x, y, u, v, min_magnitude=bad_min)

        for bad_max in (0.0, -1.0, np.nan, np.inf, -np.inf, True, "bad"):
            with pytest.raises(ValueError, match="max_magnitude"):
                curly_vector(ax, x, y, u, v, max_magnitude=bad_max)

        with pytest.raises(ValueError, match="min_magnitude.*<=.*max_magnitude"):
            curly_vector(ax, x, y, u, v, min_magnitude=5.0, max_magnitude=2.0)

        res_zero = curly_vector(ax, x, y, u, v, min_magnitude=0.0)
        assert res_zero.min_magnitude == pytest.approx(0.0)
        assert len(res_zero.lines.get_segments()) > 0

        res_eq = curly_vector(ax, x, y, u, v, min_magnitude=1.0, max_magnitude=1.0)
        assert res_eq.min_magnitude == pytest.approx(1.0)
        assert res_eq.max_magnitude == pytest.approx(1.0)
        assert len(res_eq.lines.get_segments()) > 0
    finally:
        plt.close(fig)


def test_magnitude_bounds_non_poisoning_start_points_and_key_invariance():
    x = np.linspace(0.0, 4.0, 5)
    y = np.linspace(0.0, 4.0, 5)
    u = np.full((5, 5), 2.0, dtype=float)
    v = np.zeros((5, 5), dtype=float)
    # Place an outlier at node (2, 2) and a weak node at (0, 0).
    u[2, 2] = 100.0
    u[0, 0] = 0.2
    u_orig = u.copy()
    v_orig = v.copy()

    # Cell [1..2, 1..2] touches the outlier node (2, 2); start point (1.2, 1.2)
    # has interpolated magnitude < 10? Wait: check exact bilinear at (1.2, 1.2):
    # w22 = 0.2 * 0.2 = 0.04 -> 0.96*2 + 0.04*100 = 5.92 <= 10.0!
    starts = np.array(
        [
            [0.8, 0.8],  # bilinear mag = 1.928 -> in range [1.0, 10.0]
            [0.05, 0.05],  # near (0,0)=0.2 -> ~0.37 < 1.0 -> filtered out
            [1.2, 1.2],  # touches (2,2)=100 node, mag = 5.92 -> MUST trace!
            [2.0, 2.0],  # exact outlier = 100.0 > 10.0 -> filtered out
        ]
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    try:
        res_bounded = curly_vector(
            ax1,
            x,
            y,
            u,
            v,
            start_points=starts,
            min_magnitude=1.0,
            max_magnitude=10.0,
            ref_magnitude=10.0,
            ref_length=0.12,
            arrowstyle="->",
        )
        # Never mutate caller's u/v arrays
        np.testing.assert_array_equal(u, u_orig)
        np.testing.assert_array_equal(v, v_orig)

        assert res_bounded.min_magnitude == pytest.approx(1.0)
        # Outlier 100.0 excluded from length-scale max_magnitude
        assert res_bounded.max_magnitude == pytest.approx(2.0)
        # 2 in-range start points rendered (2 glyphs * (1 shaft + 1 open head) = 4)
        assert len(res_bounded.lines.get_segments()) == 4

        # Reference key length with explicit ref_magnitude matches clean field
        u_clean = np.full((5, 5), 2.0, dtype=float)
        res_clean = curly_vector(
            ax2,
            x,
            y,
            u_clean,
            v,
            ref_magnitude=10.0,
            ref_length=0.12,
            arrowstyle="->",
        )
        key_bounded = curly_vector_key(ax1, res_bounded, U=5.0)
        key_clean = curly_vector_key(ax2, res_clean, U=5.0)
        assert key_bounded.arrow_length == pytest.approx(key_clean.arrow_length)
        assert res_bounded.glyph_length_axes_fraction(5.0) == pytest.approx(
            res_clean.glyph_length_axes_fraction(5.0)
        )
    finally:
        plt.close(fig)


def test_magnitude_bounds_prevent_outlier_compression_auto_scale():
    x, y = _cartesian_grid(6, 6)
    u = np.full((6, 6), 4.0, dtype=float)
    v = np.zeros((6, 6), dtype=float)
    u[0, 0] = 80.0  # outlier

    fig, (ax_unbounded, ax_bounded) = plt.subplots(1, 2, figsize=(10, 4))
    try:
        res_unbounded = curly_vector(
            ax_unbounded, x, y, u, v, start_points=np.array([[3.5, 3.5]])
        )
        res_bounded = curly_vector(
            ax_bounded,
            x,
            y,
            u,
            v,
            start_points=np.array([[3.5, 3.5]]),
            max_magnitude=10.0,
        )
        assert res_unbounded.max_magnitude == pytest.approx(80.0)
        assert res_bounded.max_magnitude == pytest.approx(4.0)
        assert res_bounded.glyph_length_axes_fraction(4.0) > (
            5.0 * res_unbounded.glyph_length_axes_fraction(4.0)
        )
    finally:
        plt.close(fig)


@pytest.mark.parametrize("arrowstyle", ["->", "-|>"])
def test_empty_and_all_filtered_fields_return_valid_plot_set(arrowstyle):
    x, y = _cartesian_grid(5, 5)
    u_zero = np.zeros((5, 5), dtype=float)
    v_zero = np.zeros((5, 5), dtype=float)
    u_low = np.full((5, 5), 2.0, dtype=float)

    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    try:
        res_zero = curly_vector(
            axes[0],
            x,
            y,
            u_zero,
            v_zero,
            arrowstyle=arrowstyle,
            min_magnitude=0.5,
        )
        assert isinstance(res_zero, CurlyVectorPlotSet)
        assert res_zero.min_magnitude == pytest.approx(0.5)
        assert len(res_zero.lines.get_segments()) == 0
        key = curly_vector_key(axes[0], res_zero, U=2.0)
        assert np.isfinite(key.arrow_length)

        res_filtered = curly_vector(
            axes[1],
            x,
            y,
            u_low,
            v_zero,
            arrowstyle=arrowstyle,
            min_magnitude=5.0,
        )
        assert isinstance(res_filtered, CurlyVectorPlotSet)
        assert res_filtered.min_magnitude == pytest.approx(5.0)
        assert len(res_filtered.lines.get_segments()) == 0
    finally:
        plt.close(fig)


def test_polar_input_parity_negative_mask_and_dataset():
    x, y = _cartesian_grid(7, 6)
    X, Y = np.meshgrid(x, y)
    speed = 2.0 + 0.5 * X + 0.3 * Y
    angle_deg = 25.0 * X - 15.0 * Y

    rad = np.deg2rad(angle_deg)
    u_cart = speed * np.cos(rad)
    v_cart = speed * np.sin(rad)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12, 4))
    try:
        res_polar = curly_vector(ax1, x, y, speed, angle_deg, polar=True, density=1.2)
        res_cart = curly_vector(ax2, x, y, u_cart, v_cart, polar=False, density=1.2)

        segs_polar = res_polar.lines.get_segments()
        segs_cart = res_cart.lines.get_segments()
        assert len(segs_polar) == len(segs_cart) > 0
        for s_p, s_c in zip(segs_polar, segs_cart):
            np.testing.assert_allclose(s_p, s_c, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(
            res_polar.magnitude, res_cart.magnitude, rtol=1e-12, atol=1e-12
        )

        # Negative speeds must be masked to NaN; zero speeds remain finite 0.0
        speed_neg = speed.copy()
        speed_neg[0, 0] = -3.0
        speed_neg[1, 1] = 0.0
        res_neg = curly_vector(ax3, x, y, speed_neg, angle_deg, polar=True)
        assert np.isnan(res_neg.magnitude[0, 0])
        assert res_neg.magnitude[1, 1] == pytest.approx(0.0)

        # Dataset call style with polar=True
        ds = xr.Dataset(
            {"spd": (["y", "x"], speed), "ang": (["y", "x"], angle_deg)},
            coords={"x": (["x"], x), "y": (["y"], y)},
        )
        fig_ds, ax_ds = plt.subplots(figsize=(4, 4))
        try:
            res_ds = curly_vector(
                ds, x="x", y="y", u="spd", v="ang", ax=ax_ds, polar=True, density=1.2
            )
            assert len(res_ds.lines.get_segments()) == len(segs_cart)
        finally:
            plt.close(fig_ds)
    finally:
        plt.close(fig)


def test_zero_field_label_lifecycle_and_refresh():
    x, y = _cartesian_grid(6, 6)
    u_zero = np.zeros((6, 6), dtype=float)
    v_zero = np.zeros((6, 6), dtype=float)

    fig, axes = plt.subplots(2, 2, figsize=(8, 8))
    try:
        # None and False -> no text artist
        res_none = curly_vector(axes[0, 0], x, y, u_zero, v_zero, zero_field_label=None)
        assert res_none.zero_field_text is None
        assert len(axes[0, 0].texts) == 0

        res_false = curly_vector(
            axes[0, 1], x, y, u_zero, v_zero, zero_field_label=False
        )
        assert res_false.zero_field_text is None
        assert len(axes[0, 1].texts) == 0

        # True -> "ZERO FIELD" centered in axes coords
        res_true = curly_vector(axes[1, 0], x, y, u_zero, v_zero, zero_field_label=True)
        assert res_true.zero_field_text is not None
        assert res_true.zero_field_text.get_text() == "ZERO FIELD"
        assert res_true.zero_field_text.get_position() == pytest.approx((0.5, 0.5))
        assert res_true.zero_field_text.get_transform() is axes[1, 0].transAxes
        res_true.remove()
        assert res_true.zero_field_text not in axes[1, 0].texts

        # Custom string
        res_custom = curly_vector(
            axes[1, 1],
            x,
            y,
            np.ones((6, 6)),
            v_zero,
            min_magnitude=10.0,
            zero_field_label="NO WIND",
        )
        assert res_custom.zero_field_text is not None
        assert res_custom.zero_field_text.get_text() == "NO WIND"
    finally:
        plt.close(fig)

    # Dynamic refresh lifecycle: vectors -> empty viewport -> vectors again
    u_partial = np.zeros((6, 6), dtype=float)
    u_partial[:, :3] = 3.0
    v_partial = np.zeros((6, 6), dtype=float)
    fig_ref, ax_ref = plt.subplots(figsize=(5, 4))
    try:
        res = curly_vector(
            ax_ref,
            x,
            y,
            u_partial,
            v_partial,
            min_magnitude=1.0,
            zero_field_label=True,
        )
        fig_ref.canvas.draw()
        assert len(res.lines.get_segments()) > 0
        assert res.zero_field_text is None

        # Pan into zero-only region [3.5, 5.0]
        ax_ref.set_xlim(3.5, 5.0)
        fig_ref.canvas.draw()
        assert len(res.lines.get_segments()) == 0
        assert res.zero_field_text is not None
        assert res.zero_field_text.get_text() == "ZERO FIELD"

        # Pan back to full domain [0.0, 5.0]
        ax_ref.set_xlim(0.0, 5.0)
        fig_ref.canvas.draw()
        assert len(res.lines.get_segments()) > 0
        assert res.zero_field_text is None
    finally:
        plt.close(fig_ref)


def test_cyclic_closed_and_open_cartesian_no_slashes():
    lon_open = np.arange(0.0, 360.0, 10.0)
    lon_closed = np.linspace(0.0, 360.0, 37)
    lat = np.linspace(-60.0, 60.0, 13)

    Lon_o, Lat_o = np.meshgrid(lon_open, lat)
    u_open = 5.0 + 2.0 * np.cos(np.deg2rad(Lon_o))
    v_open = 1.5 * np.sin(np.deg2rad(Lon_o))
    c_open = np.cos(np.deg2rad(Lat_o)) + np.sin(np.deg2rad(Lon_o))
    lw_open = 1.0 + 0.5 * np.cos(np.deg2rad(Lon_o))

    Lon_c, Lat_c = np.meshgrid(lon_closed, lat)
    u_closed = 5.0 + 2.0 * np.cos(np.deg2rad(Lon_c))
    v_closed = 1.5 * np.sin(np.deg2rad(Lon_c))
    c_closed = np.cos(np.deg2rad(Lat_c)) + np.sin(np.deg2rad(Lon_c))
    lw_closed = 1.0 + 0.5 * np.cos(np.deg2rad(Lon_c))

    fig, (ax_o, ax_c) = plt.subplots(1, 2, figsize=(10, 4))
    try:
        res_open = curly_vector(
            ax_o,
            lon_open,
            lat,
            u_open,
            v_open,
            color=c_open,
            linewidth=lw_open,
            cyclic=True,
        )
        res_closed = curly_vector(
            ax_c,
            lon_closed,
            lat,
            u_closed,
            v_closed,
            color=c_closed,
            linewidth=lw_closed,
            cyclic=True,
        )
        fig.canvas.draw()

        segs_open = res_open.lines.get_segments()
        segs_closed = res_closed.lines.get_segments()
        assert len(segs_open) == len(segs_closed) > 0
        for seg in segs_closed:
            jumps = np.hypot(np.diff(seg[:, 0]), np.diff(seg[:, 1]))
            assert np.all(jumps < 60.0), f"cross-map slash detected: {jumps.max()}"

        # Refresh after zoom must not fail on stripped closed-periodic grid
        ax_c.set_xlim(20.0, 200.0)
        fig.canvas.draw()
        assert len(res_closed.lines.get_segments()) > 0
    finally:
        plt.close(fig)


@pytest.mark.parametrize("closed", [False, True])
def test_cyclic_cartopy_polar_stereo_wraps_and_plate_carree_no_slash(closed):
    ccrs = pytest.importorskip("cartopy.crs")

    if closed:
        lon = np.linspace(0.0, 360.0, 73)
    else:
        lon = np.arange(0.0, 360.0, 5.0)
    lat = np.linspace(40.0, 85.0, 10)
    Lon, Lat = np.meshgrid(lon, lat)
    # Pure zonal circumpolar flow across 355 -> 0 meridian
    u = np.full_like(Lon, 8.0)
    v = np.zeros_like(Lat)

    fig_ps = plt.figure(figsize=(5, 5))
    ax_ps = fig_ps.add_subplot(1, 1, 1, projection=ccrs.NorthPolarStereo())
    ax_ps.set_extent([-180, 180, 45, 90], crs=ccrs.PlateCarree())
    try:
        # Seed explicitly right at the wrap seam (lon=358, lat=65)
        res_ps = curly_vector(
            ax_ps,
            lon,
            lat,
            u,
            v,
            transform=ccrs.PlateCarree(),
            start_points=np.array([[358.0, 65.0], [-2.0, 75.0]]),
            cyclic=True,
            ref_length=0.15,
        )
        fig_ps.canvas.draw()
        assert res_ps.lines.geometry is not None
        segs = res_ps.lines.get_segments()
        # 2 curves -> 2 shafts + 2 open heads = 4 segments
        assert len(segs) == 4
        # Check continuous wrap cell validity directly via display sampler
        ctx_valid = res_ps.lines.get_segments()[0]
        assert np.all(np.isfinite(ctx_valid))
        # Ensure segments cross the prime meridian (x=0 in NorthPolarStereo!)
        crosses_seam = any(
            (np.min(seg[:, 0]) < 0.0 < np.max(seg[:, 0])) for seg in segs
        )
        assert crosses_seam, "PolarStereo cyclic glyph must cross prime meridian seam"
    finally:
        plt.close(fig_ps)

    # Split-seam PlateCarree(central_longitude=180): wrap cell 355->0 must NOT slash
    lat_global = np.linspace(-70.0, 70.0, 15)
    Lon_g, _ = np.meshgrid(lon, lat_global)
    u_g = np.full_like(Lon_g, 8.0)
    v_g = 2.0 * np.sin(np.deg2rad(Lon_g))

    fig_pc = plt.figure(figsize=(8, 4))
    ax_pc = fig_pc.add_subplot(
        1, 1, 1, projection=ccrs.PlateCarree(central_longitude=180)
    )
    ax_pc.set_global()
    try:
        res_pc = curly_vector(
            ax_pc,
            lon,
            lat_global,
            u_g,
            v_g,
            transform=ccrs.PlateCarree(),
            cyclic=True,
            density=1.0,
        )
        fig_pc.canvas.draw()
        segs_pc = res_pc.lines.get_segments()
        assert len(segs_pc) > 0
        for seg in segs_pc:
            jumps = np.hypot(np.diff(seg[:, 0]), np.diff(seg[:, 1]))
            assert np.all(jumps < 60.0), (
                f"PlateCarree wrap slash detected: {jumps.max()}"
            )
    finally:
        plt.close(fig_pc)


def test_combined_cyclic_bounds_collision_and_continuous_color_polar_stereo():
    ccrs = pytest.importorskip("cartopy.crs")

    lon = np.arange(0.0, 360.0, 5.0)
    lat = np.linspace(35.0, 85.0, 12)
    Lon, Lat = np.meshgrid(lon, lat)
    u = 9.0 + 3.0 * np.cos(np.deg2rad(Lon * 2.0))
    v = 3.0 * np.sin(np.deg2rad(Lon * 2.0))
    scalar = 270.0 + 10.0 * np.cos(np.deg2rad(Lon)) - 0.4 * (Lat - 35.0)

    fig = plt.figure(figsize=(5.5, 5.5))
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.NorthPolarStereo())
    ax.set_extent([-180, 180, 40, 90], crs=ccrs.PlateCarree())
    try:
        res = curly_vector(
            ax,
            lon,
            lat,
            u,
            v,
            transform=ccrs.PlateCarree(),
            density=1.8,
            cyclic=True,
            min_magnitude=4.0,
            max_magnitude=15.0,
            avoid_overlap=True,
            min_path_distance=0.02,
            color=scalar,
            color_along_curve=True,
        )
        fig.canvas.draw()
        segs = res.lines.get_segments()
        arr = res.lines.get_array()
        assert len(segs) > 0
        assert arr is not None
        assert len(arr) == len(segs)
        assert np.all(np.isfinite(arr))
    finally:
        plt.close(fig)


def test_cyclic_closed_right_edge_coverage_and_unstripped_period_x():
    from skybornplot._core.vector_engine import Grid

    lon_closed = np.linspace(0.0, 360.0, 37)
    lat = np.linspace(-60.0, 60.0, 13)
    u = np.full((len(lat), len(lon_closed)), 6.0, dtype=float)
    v = np.zeros_like(u)

    # 1. Closed cyclic grid on Cartesian covers right-edge [350, 360] band
    fig1, ax1 = plt.subplots(figsize=(8, 4), dpi=100)
    try:
        res = curly_vector(ax1, lon_closed, lat, u, v, cyclic=True, density=1.2)
        fig1.canvas.draw()
        segs = res.lines.get_segments()
        assert len(segs) > 0
        max_x = max(float(np.max(np.asarray(s)[:, 0])) for s in segs)
        assert max_x > 352.0
    finally:
        plt.close(fig1)

    # 2. Unstripped closed 0..360 (u[:, -1] != u[:, 0]) uses period_x=360.0,
    #    xlim ~ (-18, 378), and wraps start_points=[[-10, 0]] to 350.0.
    grid_closed = Grid(lon_closed, lat, cyclic_x=True)
    assert grid_closed.period_x == pytest.approx(360.0)

    u_mismatch = u.copy()
    u_mismatch[:, -1] = u_mismatch[:, 0] + 0.5
    fig2, ax2 = plt.subplots(figsize=(8, 4), dpi=100)
    try:
        res_m = curly_vector(
            ax2,
            lon_closed,
            lat,
            u_mismatch,
            v,
            cyclic=True,
            start_points=np.array([[-10.0, 0.0]]),
            anchor="center",
            ref_length=0.05,
        )
        fig2.canvas.draw()
        assert ax2.get_xlim() == pytest.approx((-18.0, 378.0), abs=0.5)
        segs_m = res_m.lines.get_segments()
        assert len(segs_m) >= 1
        shaft = np.asarray(segs_m[0], dtype=float)
        mid_x = float(np.median(shaft[:, 0]))
        assert mid_x == pytest.approx(350.0, abs=3.0)
    finally:
        plt.close(fig2)


def test_cyclic_closed_2pi_polar_grid_period_and_curly_vector():
    from skybornplot._core.vector_engine import Grid

    theta_closed = np.linspace(0.0, 2.0 * np.pi, 37)
    theta_open = np.linspace(0.0, 2.0 * np.pi, 36, endpoint=False)
    r = np.linspace(0.5, 4.0, 9)

    grid_closed = Grid(theta_closed, r, cyclic_x=True)
    assert grid_closed.has_closed_cyclic_endpoint is True
    assert grid_closed.period_x == pytest.approx(2.0 * np.pi)

    grid_open = Grid(theta_open, r, cyclic_x=True)
    assert grid_open.has_closed_cyclic_endpoint is False
    assert grid_open.period_x == pytest.approx(2.0 * np.pi)

    u_closed = np.full((len(r), len(theta_closed)), 1.0, dtype=float)
    v_closed = np.zeros_like(u_closed)
    u_open = np.full((len(r), len(theta_open)), 1.0, dtype=float)
    v_open = np.zeros_like(u_open)

    fig, (ax_c, ax_o) = plt.subplots(
        1, 2, figsize=(8, 4), dpi=100, subplot_kw={"projection": "polar"}
    )
    try:
        res_c = curly_vector(ax_c, theta_closed, r, u_closed, v_closed, cyclic=True)
        res_o = curly_vector(ax_o, theta_open, r, u_open, v_open, cyclic=True)
        fig.canvas.draw()
        # Stripped closed 0..2*pi matches open 0..2*pi without duplicate seam glyphs
        assert len(res_c.lines.get_segments()) == len(res_o.lines.get_segments()) > 0
        for seg in res_c.lines.get_segments():
            arr = np.asarray(seg, dtype=float)
            assert np.all(np.abs(np.diff(arr[:, 0])) < np.pi)
    finally:
        plt.close(fig)
