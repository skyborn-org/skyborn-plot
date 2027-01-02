"""Tests for Pure-Rust LIC (skybornplot.lic_plot) and comet-tail streamlines."""

from __future__ import annotations

import os
import subprocess
import sys

import matplotlib
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.patches import Circle
from matplotlib.transforms import Transform

import skybornplot as splt

matplotlib.use("Agg")


def _vortex_field(nx: int = 41, ny: int = 33):
    x = np.linspace(-2.0, 2.0, nx)
    y = np.linspace(-1.5, 1.5, ny)
    xx, yy = np.meshgrid(x, y)
    r2 = xx * xx + yy * yy
    u = -yy * np.exp(-0.4 * r2)
    v = xx * np.exp(-0.4 * r2)
    return x, y, u, v


def test_lic_determinism_mask_transparency_and_blend_modes() -> None:
    x, y, u, v = _vortex_field()
    u_masked = u.copy()
    v_masked = v.copy()
    u_masked[13:19, 17:24] = np.nan
    v_masked[13:19, 17:24] = np.nan

    fig, ax = plt.subplots(figsize=(4.0, 3.0), dpi=80)
    r1 = splt.lic_plot(ax, x, y, u_masked, v_masked, seed=7, kernel_length=19, resolution=(96, 72))
    r2 = splt.lic_plot(ax, x, y, u_masked, v_masked, seed=7, kernel_length=19, resolution=(96, 72))
    r3 = splt.lic_plot(ax, x, y, u_masked, v_masked, seed=99, kernel_length=19, resolution=(96, 72))

    np.testing.assert_array_equal(np.isnan(r1.lic_field), np.isnan(r2.lic_field))
    finite = np.isfinite(r1.lic_field)
    np.testing.assert_array_equal(r1.lic_field[finite], r2.lic_field[finite])
    assert not np.allclose(r1.lic_field[finite], r3.lic_field[finite])

    rgba = np.asarray(r1.image.get_array())
    assert rgba.shape == (72, 96, 4)
    # Masked central region must stay transparent (alpha == 0).
    assert rgba[36, 48, 3] == 0
    assert np.any(rgba[..., 3] > 0)

    # Colorbar + instant Rust re-blending lifecycle
    cb = fig.colorbar(r1, ax=ax)
    assert cb is not None
    r1.set_cmap("coolwarm")
    r1.set_clim(0.0, 0.5)
    assert r1.get_clim() == pytest.approx((0.0, 0.5))
    r1.set_alpha(0.65)
    assert r1.get_alpha() == pytest.approx(0.65)
    norm = mcolors.Normalize(vmin=0.0, vmax=0.8)
    r1.set_norm(norm)
    assert r1.get_norm() is norm
    patch = Circle((0.5, 0.5), 0.4, transform=ax.transAxes)
    r1.set_clip_path(patch)
    assert r1.image.get_clip_on() is True
    r1.set_zorder(5.0)
    assert r1.image.get_zorder() == 5.0
    r1.set_visible(False)
    assert not r1.image.get_visible()
    r1.remove()
    r2.remove()
    r3.remove()
    assert len(ax.images) == 0

    for mode in ("luminance", "soft_light", "multiply"):
        res_m = splt.lic_plot(ax, x, y, u, v, blend_mode=mode, resolution=(64, 48), dynamic=False)
        assert np.asarray(res_m.image.get_array()).shape == (48, 64, 4)

    res_gray = splt.lic_plot(ax, x, y, u, v, scalar=False, resolution=(64, 48), dynamic=False)
    gray_rgba = np.asarray(res_gray.image.get_array())
    assert res_gray.grayscale is True
    np.testing.assert_array_equal(gray_rgba[..., 0], gray_rgba[..., 1])
    np.testing.assert_array_equal(gray_rgba[..., 1], gray_rgba[..., 2])
    plt.close(fig)


def test_lic_log_pressure_inverted_nonuniform_and_dynamic_refresh_spy() -> None:
    lats = np.linspace(-60.0, 60.0, 25)
    plevs = np.array([1000.0, 925.0, 850.0, 700.0, 500.0, 300.0, 200.0, 100.0, 50.0, 10.0])
    llat, lp = np.meshgrid(lats, plevs)
    v_merid = np.sin(np.deg2rad(llat * 3.0)) * np.cos(np.pi * np.log10(lp / 100.0))
    omega = -np.cos(np.deg2rad(llat * 3.0)) * 0.4
    # Terrain mask over a mock plateau column
    v_merid[0:3, 14:17] = np.nan
    omega[0:3, 14:17] = np.nan

    fig, ax = plt.subplots(figsize=(4.5, 3.0), dpi=80)
    ax.set_yscale("log")
    ax.set_ylim(1000.0, 10.0)
    ax.set_xlim(-60.0, 60.0)

    res = splt.lic_plot(
        ax,
        lats,
        plevs,
        v_merid,
        omega,
        scalar=omega,
        cmap="RdBu_r",
        norm=mcolors.TwoSlopeNorm(vmin=-0.5, vcenter=0.0, vmax=0.5),
        map_direction=False,
        resolution=(80, 60),
    )
    rgba = np.asarray(res.image.get_array())
    assert rgba.shape == (60, 80, 4)
    # Near bottom pressure (row 0 = 1000 hPa) over masked latitudes, alpha == 0.
    assert rgba[2, 50, 3] == 0
    assert np.any(rgba[30, :, 3] > 0)
    b_norm = mcolors.BoundaryNorm(np.linspace(-0.5, 0.5, 6), ncolors=256)
    res.set_norm(b_norm)
    assert res.get_norm() is b_norm
    b_rgba = np.asarray(res.image.get_array())
    opaque_rgb = b_rgba[b_rgba[..., 3] > 0, :3]
    assert len(np.unique(opaque_rgb[:, 0])) >= 3

    calls = 0
    orig_rebuild = res._geometry.rebuild

    def spy_rebuild(*, existing_result=None):
        nonlocal calls
        calls += 1
        return orig_rebuild(existing_result=existing_result)

    res._geometry.rebuild = spy_rebuild
    fig.canvas.draw()
    assert calls == 0
    ax.set_xlim(-30.0, 30.0)
    fig.canvas.draw()
    assert calls == 1
    plt.close(fig)


@pytest.mark.parametrize(
    "proj_name",
    ["PlateCarree", "Robinson", "LambertConformal", "NorthPolarStereo", "EqualEarth"],
)
def test_lic_cartopy_projections_cyclic_wrap_and_clipping(proj_name: str) -> None:
    ccrs = pytest.importorskip("cartopy.crs")

    lon = np.linspace(0.0, 355.0, 72)
    lat = np.linspace(-80.0, 80.0, 33)
    llon, llat = np.meshgrid(lon, lat)
    u = 12.0 * np.cos(np.deg2rad(llat)) + 3.0 * np.cos(2.0 * np.deg2rad(llon))
    v = 4.0 * np.sin(3.0 * np.deg2rad(llon)) * np.cos(np.deg2rad(llat))
    # Land mask patch
    u[(llat > 10) & (llat < 30) & (llon > 100) & (llon < 140)] = np.nan

    proj_map = {
        "PlateCarree": ccrs.PlateCarree(central_longitude=180.0),
        "Robinson": ccrs.Robinson(),
        "LambertConformal": ccrs.LambertConformal(central_longitude=-96.0, central_latitude=39.0),
        "NorthPolarStereo": ccrs.NorthPolarStereo(),
        "EqualEarth": ccrs.EqualEarth(),
    }
    proj = proj_map[proj_name]
    fig = plt.figure(figsize=(4.5, 3.0), dpi=80)
    ax = fig.add_subplot(1, 1, 1, projection=proj)
    if proj_name == "LambertConformal":
        ax.set_extent([-130.0, -60.0, 20.0, 58.0], crs=ccrs.PlateCarree())
    elif proj_name == "NorthPolarStereo":
        ax.set_extent([-180.0, 180.0, 30.0, 90.0], crs=ccrs.PlateCarree())
    else:
        ax.set_global()

    res = splt.lic_plot(
        ax,
        lon,
        lat,
        u,
        v,
        cyclic=True,
        transform=ccrs.PlateCarree(),
        kernel_length=15,
        resolution=(100, 70),
    )
    assert res.uses_builtin_projection == (proj_name != "EqualEarth")
    assert isinstance(res.image.get_transform(), Transform)
    assert res.image.get_clip_path() is not None
    rgba = np.asarray(res.image.get_array())
    assert rgba.shape == (70, 100, 4)
    assert np.any(rgba[..., 3] > 0)
    if proj_name in {"Robinson", "EqualEarth"}:
        assert rgba[0, 0, 3] == 0
    plt.close(fig)


def test_lic_validation_guards_and_lazy_import() -> None:
    x, y, u, v = _vortex_field(11, 9)
    fig, ax = plt.subplots()
    with pytest.raises(ValueError, match="kernel_length"):
        splt.lic_plot(ax, x, y, u, v, kernel_length=2)
    with pytest.raises(ValueError, match="bool"):
        splt.lic_plot(ax, x, y, u, v, kernel_length=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bool"):
        splt.lic_plot(ax, x, y, u, v, seed=np.bool_(False))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="blend_mode"):
        splt.lic_plot(ax, x, y, u, v, blend_mode="overlay")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="contrast"):
        splt.lic_plot(ax, x, y, u, v, contrast=(90.0, 10.0))
    with pytest.raises(ValueError, match="scalar must be None, False"):
        splt.lic_plot(ax, x, y, u, v, scalar=True)
    # Single-bound vmin keeps auto-computed vmax finite
    r_single = splt.lic_plot(ax, x, y, u, v, vmin=0.0, resolution=(32, 24), dynamic=False)
    assert r_single.get_clim()[0] == pytest.approx(0.0)
    assert np.isfinite(r_single.get_clim()[1]) and r_single.get_clim()[1] > 0.0
    # Non-360 deg cyclic period inferred when period_x=None
    xp = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
    yp = np.linspace(-1.0, 1.0, 12)
    xxp, yyp = np.meshgrid(xp, yp)
    fig_r, ax_r = plt.subplots()
    r_rad = splt.lic_plot(
        ax_r, xp, yp, np.ones_like(xxp), np.sin(xxp), cyclic=True, resolution=(48, 32), dynamic=False
    )
    assert np.all(np.isfinite(r_rad.lic_field))
    plt.close(fig_r)
    # Direct FFI shape/ndim/bool/mask validation
    from skybornplot._plot_rs import lic as _rs_lic

    with pytest.raises(ValueError, match="1D"):
        _rs_lic.compute_lic_rectilinear(np.zeros((2, 2)), yp, u, v, xp, yp)
    with pytest.raises(ValueError, match="shape"):
        _rs_lic.compute_lic_rectilinear(x, y, u.T, v, x, y)
    with pytest.raises(ValueError, match="shape"):
        _rs_lic.blend_lic_rgba(np.zeros((4, 5)), 0.0, 1.0, scalar=np.zeros((5, 4)))
    with pytest.raises(ValueError, match="shape"):
        _rs_lic.blend_lic_rgba(
            np.zeros((4, 5)), 0.0, 1.0, scalar=np.zeros((4, 5)), lut=np.zeros((2, 3), dtype=np.uint8)
        )
    masked_lic = np.ma.masked_array([[0.2, 0.8]], mask=[[True, False]])
    m_rgba = _rs_lic.blend_lic_rgba(masked_lic, 0.0, 1.0)
    assert m_rgba[0, 0, 3] == 0 and m_rgba[0, 1, 3] == 255
    plt.close(fig)

    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    code = (
        "import sys, skybornplot as splt\n"
        "for mod in ('xarray', 'cartopy', 'scipy', 'dask', 'pandas'):\n"
        "    assert mod not in sys.modules, f'{mod} loaded on top-level import'\n"
        "assert 'lic_plot' in splt.__all__\n"
        "assert 'LicPlotSet' in splt.__all__\n"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code], capture_output=True, text=True, env=env, check=True
    )
    assert proc.returncode == 0


def test_streamline_comet_tail_solid_multicolor_cartopy_and_validation() -> None:
    x, y, u, v = _vortex_field(31, 25)
    fig, ax = plt.subplots(figsize=(4.0, 3.0), dpi=80)

    # 1. style="comet" solid color with head dots
    r_solid = splt.streamline(ax, x, y, u, v, style="comet", color="#0f766e", density=0.9)
    assert len(r_solid.arrows) == 1
    assert len(r_solid.lines.get_segments()) > 0
    lws = np.asarray(r_solid.lines.get_linewidths())
    assert float(np.max(lws)) > float(np.min(lws))
    colors = np.asarray(r_solid.lines.get_colors())
    assert colors.shape[1] == 4
    assert float(np.max(colors[:, 3])) > float(np.min(colors[:, 3]))
    assert len(r_solid.arrows[0].get_paths()) > 0

    # 2. taper=True with magnitude colormap, comet_head=False, and live cmap update
    r_cmap = splt.streamline(
        ax,
        x,
        y,
        u,
        v,
        taper=True,
        comet_head=False,
        color="magnitude",
        cmap="plasma",
        taper_linewidth=(0.3, 2.0),
        taper_alpha=(0.1, 0.9),
        density=0.8,
    )
    assert len(r_cmap.arrows) == 0
    cb = fig.colorbar(r_cmap.lines, ax=ax)
    assert cb is not None
    r_cmap.lines.set_cmap("viridis")

    # 3. style="comet" with magnitude colormap + zoom/pan dynamic rebuild
    r_comet_mag = splt.streamline(
        ax, x, y, u, v, style="comet", color="magnitude", cmap="inferno", density=0.8
    )
    assert len(r_comet_mag.arrows) == 1
    fig.canvas.draw()
    ax.set_xlim(-1.0, 1.0)
    fig.canvas.draw()
    assert len(r_comet_mag.lines.get_segments()) > 0
    r_comet_mag.lines.set_cmap("cividis")

    # 3. Validation guards
    with pytest.raises(ValueError, match="style"):
        splt.streamline(ax, x, y, u, v, style="ribbon")
    with pytest.raises(ValueError, match="finite positive number"):
        splt.streamline(ax, x, y, u, v, taper=True, comet_head_size=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="taper_alpha"):
        splt.streamline(ax, x, y, u, v, taper=True, taper_alpha=(-0.1, 0.8))
    plt.close(fig)

    # 4. Cartopy GeoAxes overlay with LIC + comet tails
    ccrs = pytest.importorskip("cartopy.crs")
    lon = np.linspace(-180.0, 175.0, 72)
    lat = np.linspace(-60.0, 60.0, 25)
    llon, llat = np.meshgrid(lon, lat)
    gu = 10.0 * np.cos(np.deg2rad(llat))
    gv = 3.0 * np.sin(2.0 * np.deg2rad(llon))
    fig_g = plt.figure(figsize=(4.5, 2.8), dpi=80)
    ax_g = fig_g.add_subplot(1, 1, 1, projection=ccrs.Robinson())
    ax_g.set_global()
    splt.lic_plot(ax_g, lon, lat, gu, gv, cyclic=True, resolution=(100, 60))
    rc = splt.streamline(
        ax_g,
        lon,
        lat,
        gu,
        gv,
        style="comet",
        color="white",
        cyclic=True,
        density=0.7,
        transform=ccrs.PlateCarree(),
    )
    assert len(rc.lines.get_segments()) > 0
    fig_g.canvas.draw()
    plt.close(fig_g)


def test_lic_per_axis_limits_dataarray_symlog_and_comet_alpha() -> None:
    xr = pytest.importorskip("xarray")
    lon = np.linspace(-180.0, 180.0, 37)
    lat = np.linspace(-90.0, 90.0, 19)
    xx, yy = np.meshgrid(lon, lat)
    u = np.cos(np.deg2rad(yy))
    v = np.sin(np.deg2rad(xx))

    # 1. Pre-set ylim or reference lines should not lock xlim to (0, 1)
    fig, ax = plt.subplots()
    ax.set_ylim(-60.0, 60.0)
    splt.lic_plot(ax, lon, lat, u, v, resolution=(48, 24), dynamic=False)
    assert ax.get_xlim() == pytest.approx((-180.0, 180.0))
    assert ax.get_ylim() == pytest.approx((-60.0, 60.0))
    plt.close(fig)

    fig_line, ax_line = plt.subplots()
    ax_line.axhline(0.0, color="k")
    ax_line.invert_yaxis()
    splt.lic_plot(ax_line, lon, lat, u, v, resolution=(48, 24), dynamic=False)
    assert ax_line.get_xlim() == pytest.approx((-180.0, 180.0))
    assert ax_line.get_ylim() == pytest.approx((90.0, -90.0))
    plt.close(fig_line)

    # 2. xarray.DataArray fields ordered (x_dim, y_dim) transpose cleanly
    lon_da = xr.DataArray(np.linspace(-2.0, 2.0, 12), dims=("lon",))
    lat_da = xr.DataArray(np.linspace(-1.0, 1.0, 8), dims=("lat",))
    u_da = xr.DataArray(np.ones((12, 8)), dims=("lon", "lat"))
    v_da = xr.DataArray(np.zeros((12, 8)), dims=("lon", "lat"))
    sc_da = xr.DataArray(np.broadcast_to(np.arange(12.0)[:, None], (12, 8)), dims=("lon", "lat"))
    fig_da, ax_da = plt.subplots()
    res_da = splt.lic_plot(
        ax_da, lon_da, lat_da, u_da, v_da, scalar=sc_da, resolution=(32, 24), dynamic=False
    )
    assert res_da.scalar_field is not None and res_da.scalar_field.shape == (24, 32)
    plt.close(fig_da)

    # 3. symlog yscale samples pixel centers in transformed display space
    xs = np.linspace(-1.0, 1.0, 11)
    ys = np.linspace(-100.0, 100.0, 41)
    sxx, syy = np.meshgrid(xs, ys)
    fig_sym, ax_sym = plt.subplots()
    ax_sym.set_yscale("symlog", linthresh=1.0)
    ax_sym.set_xlim(-1.0, 1.0)
    ax_sym.set_ylim(-100.0, 100.0)
    res_sym = splt.lic_plot(
        ax_sym,
        xs,
        ys,
        np.ones_like(sxx),
        np.zeros_like(syy),
        scalar=syy,
        resolution=(40, 80),
        dynamic=False,
    )
    assert res_sym.scalar_field is not None
    assert float(res_sym.scalar_field[60, 0]) < 20.0
    plt.close(fig_sym)

    # 4. Comet arrowhead alpha is preserved across set_cmap / set_clim callbacks
    fig_c, ax_c = plt.subplots()
    res_c = splt.streamline(
        ax_c,
        np.linspace(0.0, 10.0, 16),
        np.linspace(0.0, 10.0, 16),
        np.ones((16, 16)),
        np.zeros((16, 16)),
        color="magnitude",
        style="comet",
        taper_alpha=(0.1, 0.5),
    )
    res_c.lines.set_cmap("plasma")
    res_c.lines.set_clim(0.5, 2.0)
    np.testing.assert_allclose(res_c.arrows[0].get_facecolors()[:, 3], 0.5)
    plt.close(fig_c)


def test_lic_geoaxes_missing_transform_warning_guardrail() -> None:
    import warnings

    ccrs = pytest.importorskip("cartopy.crs")

    lon = np.linspace(-180.0, 180.0, 37)
    lat = np.linspace(-75.0, 75.0, 19)
    llon, llat = np.meshgrid(lon, lat)
    u = 10.0 * np.cos(np.deg2rad(llat))
    v = 3.0 * np.sin(2.0 * np.deg2rad(llon))

    fig = plt.figure(figsize=(8, 4), dpi=80)
    ax_proj = fig.add_subplot(1, 2, 1, projection=ccrs.Robinson())
    ax_geo = fig.add_subplot(1, 2, 2, projection=ccrs.PlateCarree())
    ax_proj.set_global()
    ax_geo.set_global()
    try:
        with pytest.warns(UserWarning) as rec:
            r_compat = splt.lic_plot(
                ax_proj, lon, lat, u, v, kernel_length=9, resolution=(48, 32), dynamic=True
            )
        msg = str(rec[0].message)
        assert "lic_plot()" in msg
        assert "Robinson" in msg
        assert "transform=ccrs.PlateCarree()" in msg

        with warnings.catch_warnings(record=True) as silent_rec:
            warnings.simplefilter("always", UserWarning)
            r_exp = splt.lic_plot(
                ax_proj,
                lon,
                lat,
                u,
                v,
                transform=ccrs.PlateCarree(),
                kernel_length=9,
                resolution=(48, 32),
                dynamic=False,
            )
            np.testing.assert_array_equal(np.asarray(r_compat.lic_field), np.asarray(r_exp.lic_field))
            fig.canvas.draw()
            splt.lic_plot(ax_geo, lon, lat, u, v, kernel_length=9, resolution=(48, 32), dynamic=False)
        user_warns = [w for w in silent_rec if issubclass(w.category, UserWarning)]
        assert not user_warns, [str(w.message) for w in user_warns]
    finally:
        plt.close(fig)
