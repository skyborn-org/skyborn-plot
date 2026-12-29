"""Tests for Pure-Rust inverse screen-space projected rasterization (skybornplot.raster)."""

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

import skybornplot as splt
from skybornplot._plot_rs import raster as _rs_raster

matplotlib.use("Agg")


def test_healpix_ang2pix_pix2ang_roundtrip_and_validation() -> None:
    for nside, ordering in [(1, "ring"), (4, "ring"), (8, "nested"), (16, "ring"), (16, "nested")]:
        npix = 12 * nside * nside
        pix = np.arange(npix, dtype=np.int64)
        lons, lats = _rs_raster.healpix_pix2ang(nside, pix, ordering=ordering)
        back = _rs_raster.healpix_ang2pix(nside, lons, lats, ordering=ordering)
        np.testing.assert_array_equal(back, pix)

    # High-resolution polar, equatorial, and cap-boundary spot checks up to nside=1024
    nside_hi = 1024
    npix_hi = 12 * nside_hi * nside_hi
    ncap_hi = 2 * nside_hi * (nside_hi - 1)
    sample_pix = np.array(
        [0, 1, 3, ncap_hi - 1, ncap_hi, npix_hi // 2, npix_hi - 4, npix_hi - 1],
        dtype=np.int64,
    )
    for ordering in ("ring", "nested"):
        lons, lats = _rs_raster.healpix_pix2ang(nside_hi, sample_pix, ordering=ordering)
        back = _rs_raster.healpix_ang2pix(nside_hi, lons, lats, ordering=ordering)
        np.testing.assert_array_equal(back, sample_pix)

    with pytest.raises(ValueError, match="power of 2"):
        _rs_raster.healpix_ang2pix(6, [10.0], [20.0], ordering="nested")
    with pytest.raises(ValueError, match="non-negative"):
        _rs_raster.healpix_pix2ang(4, [-1], ordering="ring")


@pytest.mark.parametrize(
    ("proj_factory", "tol_deg"),
    [
        (lambda ccrs: ccrs.PlateCarree(central_longitude=15.0), 1e-10),
        (lambda ccrs: ccrs.Mercator(central_longitude=-20.0), 1e-6),
        (lambda ccrs: ccrs.Mercator(central_longitude=10.0, latitude_true_scale=30.0), 1e-6),
        (lambda ccrs: ccrs.NorthPolarStereo(central_longitude=45.0, true_scale_latitude=70.0), 1e-6),
        (lambda ccrs: ccrs.NorthPolarStereo(central_longitude=0.0, true_scale_latitude=90.0), 1e-6),
        (lambda ccrs: ccrs.SouthPolarStereo(central_longitude=-30.0), 1e-6),
        (
            lambda ccrs: ccrs.LambertConformal(
                central_longitude=-96.0, central_latitude=39.0, standard_parallels=(33.0, 45.0)
            ),
            1e-6,
        ),
        (
            lambda ccrs: ccrs.LambertConformal(
                central_longitude=-100.0, central_latitude=40.0, standard_parallels=(45.0,)
            ),
            1e-6,
        ),
        (
            lambda ccrs: ccrs.LambertConformal(
                central_longitude=135.0, central_latitude=-25.0, standard_parallels=(-18.0, -36.0)
            ),
            1e-6,
        ),
        (lambda ccrs: ccrs.Robinson(central_longitude=180.0), 0.05),
        (lambda ccrs: ccrs.Mollweide(central_longitude=0.0), 1e-6),
        (lambda ccrs: ccrs.Orthographic(central_longitude=110.0, central_latitude=30.0), 1e-6),
    ],
)
def test_builtin_projection_inverse_parity_with_cartopy(proj_factory, tol_deg: float) -> None:
    ccrs = pytest.importorskip("cartopy.crs")
    proj = proj_factory(ccrs)
    fig = plt.figure(figsize=(4.0, 3.0), dpi=100)
    ax = fig.add_subplot(1, 1, 1, projection=proj)

    # Probe exact interior points transformed from known lon/lat values via Cartopy.
    test_lons = np.linspace(-150.0, 150.0, 9)
    test_lats = np.linspace(-70.0, 70.0, 7)
    llon, llat = np.meshgrid(test_lons, test_lats)
    if isinstance(proj, ccrs.NorthPolarStereo):
        llat = np.linspace(20.0, 88.0, 7)[:, None] * np.ones_like(test_lons)[None, :]
    elif isinstance(proj, ccrs.SouthPolarStereo):
        llat = np.linspace(-88.0, -20.0, 7)[:, None] * np.ones_like(test_lons)[None, :]
    elif isinstance(proj, ccrs.LambertConformal):
        lat0 = proj.proj4_params.get("lat_0", 39.0)
        lon0 = proj.proj4_params.get("lon_0", -96.0)
        span_lat = np.linspace(-16.0, 16.0, 6) + lat0
        span_lon = np.linspace(-32.0, 32.0, 7) + lon0
        llon, llat = np.meshgrid(span_lon, span_lat)
    elif isinstance(proj, ccrs.Orthographic):
        llon, llat = np.meshgrid(np.linspace(75.0, 145.0, 6), np.linspace(-5.0, 65.0, 6))

    fwd = proj.transform_points(ccrs.PlateCarree(), llon, llat)
    xs = fwd[..., 0].ravel()
    ys = fwd[..., 1].ravel()
    valid = np.isfinite(xs) & np.isfinite(ys)

    lon_field = np.linspace(-180.0, 179.0, 360)
    lat_field = np.linspace(-90.0, 90.0, 181)
    # Encode lon/lat directly over interior range strictly away from the [179, 180) dateline seam.
    from skybornplot._adapters.geo_grid import _extract_projection_spec

    spec = _extract_projection_spec(ax)
    assert spec is not None
    pname, pparams, _ = spec

    data_lat = np.broadcast_to(lat_field[:, None], (lat_field.size, lon_field.size)).copy()
    data_lon = np.broadcast_to(lon_field[None, :], data_lat.shape).copy()

    for px, py, ref_lon, ref_lat in zip(xs[valid], ys[valid], llon.ravel()[valid], llat.ravel()[valid]):
        half = 100.0 if pname != "plate_carree" else 0.05
        kw = dict(
            extent=(float(px - half), float(py - half), float(px + half), float(py + half)),
            proj_name=pname,
            proj_params=pparams,
            sampling="bilinear",
        )
        out_lat, _ = _rs_raster.rasterize_rectilinear(lon_field, lat_field, data_lat, 1, 1, **kw)
        out_lon, _ = _rs_raster.rasterize_rectilinear(lon_field, lat_field, data_lon, 1, 1, **kw)
        assert abs(float(out_lat[0, 0]) - float(ref_lat)) < tol_deg
        dlon = ((float(out_lon[0, 0]) - float(ref_lon) + 180.0) % 360.0) - 180.0
        assert abs(dlon) < tol_deg / max(0.15, float(np.cos(np.deg2rad(ref_lat))))
    plt.close(fig)


def test_rectilinear_wrapping_masked_nonuniform_xarray_and_zero_polycollection() -> None:
    ccrs = pytest.importorskip("cartopy.crs")
    xr = pytest.importorskip("xarray")

    lon = np.linspace(0.0, 357.5, 144)  # [0, 360) open cyclic domain
    # Non-uniform descending latitude grid
    lat = np.array([80.0, 65.0, 48.0, 30.0, 12.0, 0.0, -15.0, -35.0, -58.0, -78.0])
    llon, llat = np.meshgrid(lon, lat)
    raw = np.cos(np.deg2rad(llon)) * np.cos(np.deg2rad(llat))
    masked = np.ma.masked_where(llon > 330.0, raw)
    da = xr.DataArray(masked.filled(np.nan).T, dims=("lon", "lat"), coords={"lon": lon, "lat": lat})

    fig = plt.figure(figsize=(5.5, 3.2), dpi=100)
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree(central_longitude=180.0))
    ax.set_global()

    res = splt.raster_pcolormesh(ax, lon, lat, da, sampling="bilinear", resolution=(240, 120))
    assert res.uses_builtin_projection is True
    assert res.projection_name == "PlateCarree"
    assert res.grid_kind == "rectilinear"
    assert res.image.axes is ax
    assert len(ax.collections) == 0

    arr = np.asarray(res.get_array())
    assert arr.shape == (120, 240)
    # Center of PlateCarree(180) is lon=180 -> cos(180)*cos(0) = -1.0; masked sector (>330E) is NaN
    assert np.isnan(arr).any()
    assert np.nanmin(arr) < -0.9

    fig.canvas.draw()
    rgba = res.image.make_image(fig.canvas.get_renderer())[0]
    assert rgba.shape[2] == 4
    # Masked pixels must render fully transparent (alpha == 0)
    assert np.any(rgba[..., 3] == 0)
    assert np.any(rgba[..., 3] > 0)
    plt.close(fig)


@pytest.mark.parametrize(
    "proj_name",
    ["PlateCarree", "Robinson", "LambertConformal", "Orthographic", "NorthPolarStereo", "EqualEarth"],
)
def test_reduced_gaussian_o96_and_asymmetric_rings_across_projections(proj_name: str) -> None:
    ccrs = pytest.importorskip("cartopy.crs")
    xr = pytest.importorskip("xarray")

    # Build O48-like reduced Gaussian ring counts with asymmetric pl perturbation
    n_half = 48
    pl_north = np.array([20 + 4 * i for i in range(n_half)], dtype=np.int64)
    pl_north[10] += 2  # asymmetric perturbation
    pl = np.concatenate([pl_north, pl_north[::-1]])
    n_rings = int(pl.size)
    nodes, _ = np.polynomial.legendre.leggauss(n_rings)
    lats = np.degrees(np.arcsin(nodes))[::-1]

    vals_parts = []
    for lat_v, count in zip(lats, pl):
        lons = np.linspace(0.0, 360.0, int(count), endpoint=False)
        vals_parts.append(np.sin(2.0 * np.deg2rad(lons)) * np.cos(np.deg2rad(lat_v)))
    values = np.concatenate(vals_parts)

    proj_map = {
        "PlateCarree": ccrs.PlateCarree(),
        "Robinson": ccrs.Robinson(),
        "LambertConformal": ccrs.LambertConformal(central_longitude=-96.0, central_latitude=39.0),
        "Orthographic": ccrs.Orthographic(central_longitude=110.0, central_latitude=30.0),
        "NorthPolarStereo": ccrs.NorthPolarStereo(),
        "EqualEarth": ccrs.EqualEarth(),  # exercises Cartopy transform_points fallback
    }
    proj = proj_map[proj_name]
    fig = plt.figure(figsize=(5.0, 3.6), dpi=100)
    ax = fig.add_subplot(1, 1, 1, projection=proj)
    if proj_name == "LambertConformal":
        ax.set_extent([-130.0, -60.0, 20.0, 58.0], crs=ccrs.PlateCarree())
    elif proj_name == "NorthPolarStereo":
        ax.set_extent([-180.0, 180.0, 35.0, 90.0], crs=ccrs.PlateCarree())
    else:
        ax.set_global()

    # Pass via gribx.grid_spec()-like dict without explicit latitudes to test Gauss-Legendre derivation
    grid_spec = {"family": "reduced_gg", "pl": pl, "lat_first": 89.0, "lat_last": -89.0}
    da = xr.DataArray(values, dims=("values",), attrs={"grid_spec": grid_spec})
    res = splt.reduced_gg_plot(ax, da, sampling="bilinear", resolution=(180, 120))
    assert res.grid_kind == "reduced_gg"
    assert res.uses_builtin_projection == (proj_name != "EqualEarth")
    assert len(ax.collections) == 0

    arr = np.asarray(res.get_array())
    assert np.isfinite(arr).any()
    if proj_name in {"Robinson", "Orthographic", "EqualEarth"}:
        # Regions outside globe / Earth disk must remain NaN-transparent
        assert np.isnan(arr[0, 0])
    plt.close(fig)


def test_healpix_ring_nested_edges_geo_raster_and_colorbar_lifecycle() -> None:
    ccrs = pytest.importorskip("cartopy.crs")
    xr = pytest.importorskip("xarray")

    nside = 8
    npix = 12 * nside * nside
    pix = np.arange(npix, dtype=np.int64)
    lons_n, lats_n = _rs_raster.healpix_pix2ang(nside, pix, ordering="nested")
    data_nested = np.sin(np.deg2rad(lons_n)) * np.cos(np.deg2rad(lats_n))

    da = xr.DataArray(
        data_nested,
        dims=("cell",),
        coords={
            "crs": xr.DataArray(
                0, attrs={"grid_mapping_name": "healpix", "healpix_nside": nside, "healpix_order": "nested"}
            )
        },
    )

    fig = plt.figure(figsize=(6.0, 4.0), dpi=100)
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.NorthPolarStereo())
    ax.set_extent([-180.0, 180.0, 20.0, 90.0], crs=ccrs.PlateCarree())

    bounds = np.linspace(-1.0, 1.0, 9)
    norm = mcolors.BoundaryNorm(bounds, ncolors=256)
    res = splt.geo_raster(
        ax,
        da,
        show_edges=True,
        edge_color="black",
        edge_alpha=0.5,
        norm=norm,
        resolution=(160, 160),
    )
    assert res.grid_kind == "healpix"
    assert res.show_edges is True
    assert res.edge_image is not None
    assert len(ax.collections) == 0

    edge_arr = np.asarray(res.edge_image.get_array())
    assert edge_arr.shape == (160, 160, 4)
    assert np.any(edge_arr[..., 3] > 0)
    assert np.any(edge_arr[..., 3] == 0)

    cb1 = fig.colorbar(res, ax=ax)
    cb2 = fig.colorbar(res.image, ax=ax)
    assert cb1 is not None and cb2 is not None

    res.set_cmap("coolwarm")
    res.set_clim(-0.8, 0.8)
    assert res.get_clim() == pytest.approx((-0.8, 0.8))
    res.set_alpha(0.75)

    patch = Circle((0.5, 0.5), radius=0.4, transform=ax.transAxes)
    res.set_clip_path(patch)
    assert res.image.get_clip_on() is True
    assert res.edge_image.get_clip_path() is not None

    res.set_zorder(7.0)
    assert res.image.get_zorder() == 7.0
    assert res.edge_image.get_zorder() == pytest.approx(7.01)

    res.set_visible(False)
    assert not res.image.get_visible()
    assert not res.edge_image.get_visible()

    res.remove()
    assert len(ax.images) == 0
    plt.close(fig)


def test_dynamic_refresh_spy_cartesian_inverted_and_validation() -> None:
    fig, ax = plt.subplots(figsize=(4.0, 3.0), dpi=100)
    lon = np.linspace(-180.0, 180.0, 73)
    lat = np.linspace(-90.0, 90.0, 37)
    llon, llat = np.meshgrid(lon, lat)
    field = np.cos(np.deg2rad(llon)) + 0.5 * np.sin(np.deg2rad(llat))

    # Exercise inverted y-axis before plotting
    ax.set_xlim(-180.0, 180.0)
    ax.set_ylim(90.0, -90.0)

    calls = 0
    orig_rebuild = None
    res = splt.raster_pcolormesh(ax, lon, lat, field, oversample=1.0)
    assert res._geometry is not None
    orig_rebuild = res._geometry.rebuild

    def spy_rebuild(*, existing_result=None):
        nonlocal calls
        calls += 1
        return orig_rebuild(existing_result=existing_result)

    res._geometry.rebuild = spy_rebuild
    fig.canvas.draw()
    assert calls == 0

    # Changing view limits triggers re-rasterization exactly once on next draw
    ax.set_xlim(-90.0, 90.0)
    fig.canvas.draw()
    assert calls == 1

    # Rust values_to_rgba smoke check
    lut = (plt.get_cmap("viridis")(np.linspace(0.0, 1.0, 64)) * 255.0).astype(np.uint8)
    rgba = _rs_raster.values_to_rgba(
        np.array([[0.0, np.nan], [0.5, 1.0]], dtype=np.float64),
        0.0,
        1.0,
        lut,
        alpha=0.8,
    )
    assert rgba.shape == (2, 2, 4)
    assert rgba[0, 1, 3] == 0
    assert rgba[0, 0, 3] > 0

    # Bool rejection & error validation
    with pytest.raises(ValueError, match="bool"):
        splt.raster_pcolormesh(ax, lon, lat, field, resolution=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bool"):
        splt.raster_pcolormesh(ax, lon, lat, field, oversample=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bool"):
        splt.raster_pcolormesh(ax, lon, lat, field, vmin=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="vmax"):
        splt.raster_pcolormesh(ax, lon, lat, field, vmin=10.0, vmax=5.0)
    with pytest.raises(ValueError, match="Unsupported sampling"):
        splt.raster_pcolormesh(ax, lon, lat, field, sampling="cubic")
    plt.close(fig)


def test_top_level_import_stays_lazy_for_raster() -> None:
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    code = (
        "import sys, skybornplot as splt\n"
        "for mod in ('xarray', 'cartopy', 'scipy', 'dask', 'pandas'):\n"
        "    assert mod not in sys.modules, f'{mod} loaded on top-level import'\n"
        "assert 'raster_pcolormesh' in splt.__all__\n"
        "assert 'healpix_plot' in splt.__all__\n"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert proc.returncode == 0


def test_raster_edge_cases_xarray_ellipsoids_clip_and_bool_guards() -> None:
    ccrs = pytest.importorskip("cartopy.crs")
    xr = pytest.importorskip("xarray")

    # 1. Square DataArray with dims=("lon", "lat") passed via geo_raster without lon/lat kwargs
    sq = np.linspace(1.0, 36.0, 36).reshape(6, 6)
    lons_sq = np.linspace(0.0, 300.0, 6)
    lats_sq = np.linspace(-50.0, 50.0, 6)
    da_sq = xr.DataArray(sq, dims=("lon", "lat"), coords={"lon": lons_sq, "lat": lats_sq})
    fig_sq, ax_sq = plt.subplots(figsize=(3.0, 3.0), dpi=80)
    res_sq = splt.geo_raster(ax_sq, da_sq, resolution=(6, 6), sampling="nearest")
    arr_sq = np.asarray(res_sq.get_array())
    assert abs(float(arr_sq[5, 0]) - float(sq[0, 5])) < 1e-6
    plt.close(fig_sq)

    # 2. GRS80 uses built-in ellipsoid; unknown ellipse safely falls back to Cartopy
    fig_e = plt.figure(figsize=(4.0, 3.0), dpi=80)
    ax_grs = fig_e.add_subplot(1, 2, 1, projection=ccrs.Mercator(globe=ccrs.Globe(ellipse="GRS80")))
    ax_intl = fig_e.add_subplot(1, 2, 2, projection=ccrs.Mercator(globe=ccrs.Globe(ellipse="intl")))
    ax_grs.set_extent([-60.0, 60.0, -40.0, 40.0], crs=ccrs.PlateCarree())
    ax_intl.set_extent([-60.0, 60.0, -40.0, 40.0], crs=ccrs.PlateCarree())
    res_grs = splt.raster_pcolormesh(ax_grs, lons_sq, lats_sq, sq.T, resolution=(40, 30))
    res_intl = splt.raster_pcolormesh(ax_intl, lons_sq, lats_sq, sq.T, resolution=(40, 30))
    assert res_grs.uses_builtin_projection is True
    assert res_intl.uses_builtin_projection is False
    plt.close(fig_e)

    # 3. GeoAxes boundary clipping, valid transform, set_clip_path(patch/path), get_alpha/get_norm
    from matplotlib.transforms import Transform

    fig_g = plt.figure(figsize=(3.5, 3.5), dpi=80)
    ax_g = fig_g.add_subplot(1, 1, 1, projection=ccrs.NorthPolarStereo())
    ax_g.set_extent([-180.0, 180.0, 50.0, 90.0], crs=ccrs.PlateCarree())
    circle = Circle((0.5, 0.5), 0.45, transform=ax_g.transAxes)
    ax_g.set_boundary(circle.get_path(), transform=ax_g.transAxes)
    norm = mcolors.Normalize(vmin=1.0, vmax=36.0)
    res_g = splt.geo_raster(ax_g, da_sq, alpha=0.6, norm=norm, resolution=(60, 60))
    assert isinstance(res_g.image.get_transform(), Transform)
    assert res_g.image.get_clip_path() is not None
    assert res_g.get_alpha() == pytest.approx(0.6)
    assert res_g.get_norm() is norm
    res_g.set_clip_path(Circle((0.5, 0.5), 0.4, transform=ax_g.transAxes))
    res_g.set_clip_path(circle.get_path(), ax_g.transAxes)
    fig_g.canvas.draw()
    plt.close(fig_g)

    # 4. geo_raster rejects non-nearest sampling on HEALPix & np.bool_/bool across FFI and Python
    hp_vals = np.arange(12 * 4 * 4, dtype=np.float64)
    fig_v, ax_v = plt.subplots()
    with pytest.raises(ValueError, match="nearest"):
        splt.geo_raster(ax_v, hp_vals, nside=4, sampling="bilinear")
    with pytest.raises(ValueError, match="bool"):
        splt.raster_pcolormesh(ax_v, lons_sq, lats_sq, sq.T, alpha=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bool"):
        splt.raster_pcolormesh(ax_v, lons_sq, lats_sq, sq.T, zorder=np.bool_(True))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bool"):
        splt.healpix_plot(ax_v, hp_vals, nside=np.bool_(True))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bool"):
        _rs_raster.healpix_ang2pix(np.bool_(True), [0.0], [0.0])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bool"):
        _rs_raster.rasterize_healpix(hp_vals, 4, "ring", np.bool_(True), 16)  # type: ignore[arg-type]

    # 5. Per-axis extent, single-bound clim autoscale, and PyO3 2D/matching shape checks
    ax_v.axhline(0.0, color="k")
    res_single = splt.raster_pcolormesh(
        ax_v,
        lons_sq,
        lats_sq,
        np.full_like(sq.T, 5.0),
        vmin=0.0,
        resolution=(32, 24),
        dynamic=False,
    )
    assert ax_v.get_xlim() == pytest.approx((float(lons_sq.min()), float(lons_sq.max())))
    assert ax_v.get_ylim() == pytest.approx((float(lats_sq.min()), float(lats_sq.max())))
    assert res_single.get_clim() == pytest.approx((0.0, 5.0))
    plt.close(fig_v)

    with pytest.raises(ValueError, match="shape"):
        _rs_raster.rasterize_rectilinear(
            np.linspace(0.0, 270.0, 4),
            np.linspace(-60.0, 60.0, 3),
            np.zeros((3, 4), dtype=np.float64),
            4,
            3,
            lon_grid=np.zeros((4, 3), dtype=np.float64),
            lat_grid=np.zeros((3, 4), dtype=np.float64),
        )
    with pytest.raises(ValueError, match="1D"):
        _rs_raster.healpix_ang2pix(4, np.zeros((2, 3)), np.zeros((2, 3)))
    with pytest.raises(ValueError, match="same length"):
        _rs_raster.healpix_ang2pix(4, [0.0, 1.0], [0.0])
