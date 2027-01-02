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


def test_transform_plate_carree_default_matches_none_bit_for_bit() -> None:
    ccrs = pytest.importorskip("cartopy.crs")

    lon = np.linspace(-180.0, 180.0, 73)
    lat = np.linspace(-90.0, 90.0, 37)
    llon, llat = np.meshgrid(lon, lat)
    field = np.sin(np.deg2rad(llon)) * np.cos(np.deg2rad(llat))

    # Reduced Gaussian grid
    pl = np.array([16, 24, 32, 32, 24, 16], dtype=np.int64)
    nodes, _ = np.polynomial.legendre.leggauss(int(pl.size))
    rgg_lats = np.degrees(np.arcsin(nodes))[::-1]
    rgg_vals = np.concatenate(
        [
            np.cos(np.deg2rad(np.linspace(0.0, 360.0, int(n), endpoint=False))) * np.cos(np.deg2rad(lv))
            for lv, n in zip(rgg_lats, pl)
        ]
    )

    # HEALPix grid
    nside = 4
    pix = np.arange(12 * nside * nside, dtype=np.int64)
    hp_lons, hp_lats = _rs_raster.healpix_pix2ang(nside, pix, ordering="ring")
    hp_vals = np.sin(np.deg2rad(hp_lons)) + 0.5 * np.sin(np.deg2rad(hp_lats))

    for proj in (ccrs.PlateCarree(), ccrs.Robinson()):
        fig = plt.figure(figsize=(4.0, 3.0), dpi=80)
        ax1 = fig.add_subplot(1, 2, 1, projection=proj)
        ax2 = fig.add_subplot(1, 2, 2, projection=proj)
        ax1.set_global()
        ax2.set_global()

        # 1. raster_pcolormesh
        r0 = splt.raster_pcolormesh(ax1, lon, lat, field, resolution=(64, 48), dynamic=False)
        r1 = splt.raster_pcolormesh(
            ax2, lon, lat, field, resolution=(64, 48), dynamic=False, transform=ccrs.PlateCarree()
        )
        assert r0.uses_builtin_projection is True
        assert r1.uses_builtin_projection is True
        np.testing.assert_array_equal(np.asarray(r0.get_array()), np.asarray(r1.get_array()))

        # 2. geo_raster (rectilinear)
        g0 = splt.geo_raster(ax1, lon, lat, field, resolution=(64, 48), dynamic=False)
        g1 = splt.geo_raster(
            ax2, lon, lat, field, resolution=(64, 48), dynamic=False, transform=ccrs.PlateCarree()
        )
        assert g1.uses_builtin_projection is True
        np.testing.assert_array_equal(np.asarray(g0.get_array()), np.asarray(g1.get_array()))

        # 3. reduced_gg_plot
        rg0 = splt.reduced_gg_plot(
            ax1, rgg_vals, pl=pl, latitudes=rgg_lats, resolution=(64, 48), dynamic=False
        )
        rg1 = splt.reduced_gg_plot(
            ax2,
            rgg_vals,
            pl=pl,
            latitudes=rgg_lats,
            resolution=(64, 48),
            dynamic=False,
            transform=ccrs.PlateCarree(),
        )
        assert rg0.uses_builtin_projection is True
        assert rg1.uses_builtin_projection is True
        np.testing.assert_array_equal(np.asarray(rg0.get_array()), np.asarray(rg1.get_array()))

        # 4. healpix_plot
        hp0 = splt.healpix_plot(
            ax1, hp_vals, nside=nside, ordering="ring", resolution=(64, 48), dynamic=False
        )
        hp1 = splt.healpix_plot(
            ax2,
            hp_vals,
            nside=nside,
            ordering="ring",
            resolution=(64, 48),
            dynamic=False,
            transform=ccrs.PlateCarree(),
        )
        assert hp0.uses_builtin_projection is True
        assert hp1.uses_builtin_projection is True
        np.testing.assert_array_equal(np.asarray(hp0.get_array()), np.asarray(hp1.get_array()))
        plt.close(fig)


@pytest.mark.parametrize("case", ["rotated_pole", "lambert_conformal", "utm", "plate_carree_180"])
def test_transform_regional_and_shifted_crs_parity_with_cartopy(case: str) -> None:
    ccrs = pytest.importorskip("cartopy.crs")

    if case == "rotated_pole":
        src_crs = ccrs.RotatedPole(pole_longitude=-162.0, pole_latitude=39.25)
        ax_proj = ccrs.PlateCarree()
        xs = np.linspace(-20.0, 20.0, 41)
        ys = np.linspace(-15.0, 15.0, 31)
        extent = [-25.0, 45.0, 30.0, 72.0]

        def field_fn(x: np.ndarray, y: np.ndarray) -> np.ndarray:
            return np.sin(np.deg2rad(3.0 * x)) + 0.5 * np.cos(np.deg2rad(4.0 * y))
    elif case == "lambert_conformal":
        src_crs = ccrs.LambertConformal(
            central_longitude=-96.0, central_latitude=39.0, standard_parallels=(33.0, 45.0)
        )
        ax_proj = ccrs.PlateCarree()
        xs = np.linspace(-800_000.0, 800_000.0, 41)
        ys = np.linspace(-600_000.0, 600_000.0, 31)
        extent = [-120.0, -70.0, 25.0, 52.0]

        def field_fn(x: np.ndarray, y: np.ndarray) -> np.ndarray:
            return np.sin(x / 300_000.0) * np.cos(y / 250_000.0)
    elif case == "utm":
        src_crs = ccrs.UTM(32)
        ax_proj = ccrs.PlateCarree()
        xs = np.linspace(300_000.0, 700_000.0, 33)
        ys = np.linspace(5_100_000.0, 5_600_000.0, 33)
        extent = [2.0, 16.0, 44.0, 53.0]

        def field_fn(x: np.ndarray, y: np.ndarray) -> np.ndarray:
            return (x - 500_000.0) / 200_000.0 + (y - 5_350_000.0) / 250_000.0
    else:
        src_crs = ccrs.PlateCarree(central_longitude=180.0)
        ax_proj = ccrs.PlateCarree()
        xs = np.linspace(-180.0, 180.0, 73)
        ys = np.linspace(-80.0, 80.0, 33)
        extent = [-180.0, 180.0, -80.0, 80.0]

        def field_fn(x: np.ndarray, y: np.ndarray) -> np.ndarray:
            return np.cos(np.deg2rad(x)) * np.cos(np.deg2rad(y))

    xx, yy = np.meshgrid(xs, ys)
    data = field_fn(xx, yy)

    fig = plt.figure(figsize=(5.0, 3.5), dpi=80)
    ax = fig.add_subplot(1, 1, 1, projection=ax_proj)
    ax.set_extent(extent, crs=ccrs.PlateCarree())

    res = splt.raster_pcolormesh(
        ax, xs, ys, data, sampling="bilinear", resolution=(80, 60), dynamic=False, transform=src_crs
    )
    assert res.uses_builtin_projection is False
    arr = np.asarray(res.get_array())
    assert arr.shape == (60, 80)

    # Also verify geo_raster matches raster_pcolormesh bit-for-bit
    res_geo = splt.geo_raster(
        ax, xs, ys, data, sampling="bilinear", resolution=(80, 60), dynamic=False, transform=src_crs
    )
    assert res_geo.uses_builtin_projection is False
    np.testing.assert_array_equal(arr, np.asarray(res_geo.get_array()))

    # Verify sampled values match Cartopy inverse projection of pixel centers into src_crs
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    px = x0 + (np.arange(80, dtype=np.float64) + 0.5) * ((x1 - x0) / 80.0)
    py = y0 + (np.arange(60, dtype=np.float64) + 0.5) * ((y1 - y0) / 60.0)
    gxx, gyy = np.meshgrid(px, py)
    pts = src_crs.transform_points(ax_proj, gxx, gyy)
    sx, sy = pts[..., 0], pts[..., 1]

    in_interior = (
        np.isfinite(sx) & np.isfinite(sy) & (sx > xs[1]) & (sx < xs[-2]) & (sy > ys[1]) & (sy < ys[-2])
    )
    assert np.count_nonzero(in_interior) > 50
    expected = field_fn(sx[in_interior], sy[in_interior])
    np.testing.assert_allclose(arr[in_interior], expected, atol=0.05)

    # Projected regional grids in meters must NOT wrap horizontally across the 360-unit period
    if case in {"lambert_conformal", "utm"}:
        far_outside = np.isfinite(sx) & ((sx < xs[0] - 50_000.0) | (sx > xs[-1] + 50_000.0))
        assert np.count_nonzero(far_outside) > 20
        assert np.all(np.isnan(arr[far_outside]))

    plt.close(fig)


def test_transform_shifted_plate_carree_on_spherical_grids_and_dynamic_zoom() -> None:
    ccrs = pytest.importorskip("cartopy.crs")

    # 1. Shifted PlateCarree(central_longitude=180) on reduced_gg_plot and healpix_plot
    pl = np.array([16, 24, 32, 32, 24, 16], dtype=np.int64)
    nodes, _ = np.polynomial.legendre.leggauss(int(pl.size))
    rgg_lats = np.degrees(np.arcsin(nodes))[::-1]
    rgg_vals = np.concatenate(
        [
            np.cos(np.deg2rad(np.linspace(0.0, 360.0, int(n), endpoint=False))) * np.cos(np.deg2rad(lv))
            for lv, n in zip(rgg_lats, pl)
        ]
    )
    nside = 4
    pix = np.arange(12 * nside * nside, dtype=np.int64)
    hp_lons, hp_lats = _rs_raster.healpix_pix2ang(nside, pix, ordering="ring")
    hp_vals = np.cos(np.deg2rad(hp_lons)) * np.cos(np.deg2rad(hp_lats))

    fig = plt.figure(figsize=(5.0, 3.0), dpi=80)
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
    ax.set_global()
    rg0 = splt.reduced_gg_plot(ax, rgg_vals, pl=pl, latitudes=rgg_lats, resolution=(60, 30), dynamic=False)
    rg180 = splt.reduced_gg_plot(
        ax,
        rgg_vals,
        pl=pl,
        latitudes=rgg_lats,
        resolution=(60, 30),
        dynamic=False,
        transform=ccrs.PlateCarree(central_longitude=180.0),
    )
    assert rg180.uses_builtin_projection is False
    # cos(lon - 180) == -cos(lon) at interior pixels
    a0, a180 = np.asarray(rg0.get_array()), np.asarray(rg180.get_array())
    finite = np.isfinite(a0) & np.isfinite(a180)
    assert np.count_nonzero(finite) > 100
    np.testing.assert_allclose(a180[finite], -a0[finite], atol=0.15)

    hp0 = splt.healpix_plot(ax, hp_vals, nside=nside, ordering="ring", resolution=(60, 30), dynamic=False)
    hp180 = splt.healpix_plot(
        ax,
        hp_vals,
        nside=nside,
        ordering="ring",
        resolution=(60, 30),
        dynamic=False,
        transform=ccrs.PlateCarree(central_longitude=180.0),
    )
    assert hp180.uses_builtin_projection is False
    h0, h180 = np.asarray(hp0.get_array()), np.asarray(hp180.get_array())
    hfinite = np.isfinite(h0) & np.isfinite(h180)
    assert np.count_nonzero(hfinite) > 100
    np.testing.assert_allclose(h180[hfinite], -h0[hfinite], atol=0.25)
    plt.close(fig)

    # 2. Dynamic zoom on GeoAxes preserves stored non-default transform
    src_crs = ccrs.LambertConformal(
        central_longitude=-96.0, central_latitude=39.0, standard_parallels=(33.0, 45.0)
    )
    xs = np.linspace(-600_000.0, 600_000.0, 31)
    ys = np.linspace(-400_000.0, 400_000.0, 25)
    xx, yy = np.meshgrid(xs, ys)
    data = xx / 600_000.0 + 0.5 * (yy / 400_000.0)

    fig_z = plt.figure(figsize=(4.0, 3.0), dpi=80)
    ax_z = fig_z.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
    ax_z.set_extent([-115.0, -75.0, 28.0, 50.0], crs=ccrs.PlateCarree())
    res_z = splt.raster_pcolormesh(
        ax_z, xs, ys, data, sampling="bilinear", resolution=(40, 30), dynamic=True, transform=src_crs
    )
    assert res_z._geometry is not None
    calls = 0
    orig_rebuild = res_z._geometry.rebuild

    def spy_rebuild(*, existing_result=None):
        nonlocal calls
        calls += 1
        return orig_rebuild(existing_result=existing_result)

    res_z._geometry.rebuild = spy_rebuild
    fig_z.canvas.draw()
    assert calls == 0

    # Zoom to eastern half of CONUS domain -> re-rasterizes with LambertConformal transform
    ax_z.set_extent([-96.0, -90.0, 36.0, 42.0], crs=ccrs.PlateCarree())
    fig_z.canvas.draw()
    assert calls == 1
    zoomed = np.asarray(res_z.get_array())
    assert np.all(np.isfinite(zoomed))
    # Eastern half of central_longitude=-96 has positive x_m -> positive values
    assert float(np.nanmean(zoomed)) > 0.1
    plt.close(fig_z)


def test_transform_validation_cartesian_and_geo_errors() -> None:
    ccrs = pytest.importorskip("cartopy.crs")

    x = np.linspace(0.0, 10.0, 11)
    y = np.linspace(-5.0, 5.0, 9)
    xx, yy = np.meshgrid(x, y)
    field = xx + yy

    # Cartesian Axes: transform=None and transform=ax.transData both work and match
    fig_c, ax_c = plt.subplots(figsize=(3.0, 2.5), dpi=80)
    r_none = splt.raster_pcolormesh(ax_c, x, y, field, resolution=(20, 16), dynamic=False)
    r_data = splt.raster_pcolormesh(
        ax_c, x, y, field, resolution=(20, 16), dynamic=False, transform=ax_c.transData
    )
    assert r_data.uses_builtin_projection is True
    np.testing.assert_array_equal(np.asarray(r_none.get_array()), np.asarray(r_data.get_array()))

    with pytest.raises(ValueError, match="GeoAxes"):
        splt.raster_pcolormesh(ax_c, x, y, field, transform=ccrs.PlateCarree())
    with pytest.raises(NotImplementedError, match="transData"):
        splt.raster_pcolormesh(ax_c, x, y, field, transform=ax_c.transAxes)
    for bad in ("PlateCarree", 123, True, object()):
        with pytest.raises(TypeError, match="transform"):
            splt.raster_pcolormesh(ax_c, x, y, field, transform=bad)
    plt.close(fig_c)

    # GeoAxes: invalid types raise TypeError; non-geographic CRSes on reduced_gg/healpix raise ValueError
    pl = np.array([8, 12, 12, 8], dtype=np.int64)
    rgg_vals = np.ones(int(pl.sum()), dtype=np.float64)
    hp_vals = np.ones(12 * 4 * 4, dtype=np.float64)

    fig_g = plt.figure(figsize=(3.0, 2.5), dpi=80)
    ax_g = fig_g.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
    ax_g.set_global()

    for bad in ("PlateCarree", 42, ax_g.transData, object()):
        with pytest.raises(TypeError, match="transform"):
            splt.raster_pcolormesh(ax_g, x, y, field, transform=bad)
        with pytest.raises(TypeError, match="transform"):
            splt.reduced_gg_plot(ax_g, rgg_vals, pl=pl, transform=bad)
        with pytest.raises(TypeError, match="transform"):
            splt.healpix_plot(ax_g, hp_vals, nside=4, ordering="ring", transform=bad)

    for non_pc in (
        ccrs.LambertConformal(),
        ccrs.UTM(32),
        ccrs.RotatedPole(pole_longitude=180.0, pole_latitude=40.0),
    ):
        with pytest.raises(ValueError, match="PlateCarree"):
            splt.reduced_gg_plot(ax_g, rgg_vals, pl=pl, transform=non_pc)
        with pytest.raises(ValueError, match="PlateCarree"):
            splt.healpix_plot(ax_g, hp_vals, nside=4, ordering="ring", transform=non_pc)
        with pytest.raises(ValueError, match="PlateCarree"):
            splt.geo_raster(ax_g, hp_vals, nside=4, ordering="ring", transform=non_pc)
    plt.close(fig_g)


def test_gribx_healpix_and_reduced_gg_metadata_contracts() -> None:
    ccrs = pytest.importorskip("cartopy.crs")
    xr = pytest.importorskip("xarray")

    # 1. HEALPix: default gribx (cf_grid_mapping=False) and CF-enabled (cf_grid_mapping=True)
    nside = 4
    npix = 12 * nside * nside
    pix = np.arange(npix, dtype=np.int64)
    lons_n, lats_n = _rs_raster.healpix_pix2ang(nside, pix, ordering="nested")
    data_nested = np.sin(np.deg2rad(lons_n)) * np.cos(np.deg2rad(lats_n)) + 0.3 * np.sin(
        2.0 * np.deg2rad(lats_n)
    )

    da_grib_nested = xr.DataArray(
        data_nested,
        dims=("values",),
        attrs={
            "GRIB_gridType": "healpix",
            "GRIB_Nside": nside,
            "GRIB_orderingConvention": "nested",
        },
    )
    da_cf_nested = xr.DataArray(
        data_nested,
        dims=("values",),
        attrs={"grid_mapping": "crs_1"},
        coords={
            "crs": xr.DataArray(
                0,
                attrs={"grid_mapping_name": "healpix", "healpix_nside": nside, "indexing_scheme": "ring"},
            ),
            "crs_1": xr.DataArray(
                0,
                attrs={"grid_mapping_name": "healpix", "healpix_nside": nside, "indexing_scheme": "nested"},
            ),
        },
    )
    da_crs_bool_nest = xr.DataArray(
        data_nested,
        dims=("values",),
        coords={
            "crs": xr.DataArray(
                0,
                attrs={"grid_mapping_name": "healpix", "healpix_nside": nside, "nest": True},
            ),
        },
    )

    fig = plt.figure(figsize=(4.0, 2.5), dpi=80)
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
    ax.set_global()

    ref_nested = splt.healpix_plot(
        ax, data_nested, nside=nside, ordering="nested", resolution=(64, 32), dynamic=False
    )
    ref_ring = splt.healpix_plot(
        ax, data_nested, nside=nside, ordering="ring", resolution=(64, 32), dynamic=False
    )
    arr_ref_nested = np.asarray(ref_nested.get_array())
    arr_ref_ring = np.asarray(ref_ring.get_array())
    assert not np.array_equal(arr_ref_nested, arr_ref_ring)

    for da_hp in (da_grib_nested, da_cf_nested, da_crs_bool_nest):
        res_hp = splt.healpix_plot(ax, da_hp, resolution=(64, 32), dynamic=False)
        res_geo = splt.geo_raster(ax, da_hp, resolution=(64, 32), dynamic=False)
        assert res_hp.grid_kind == "healpix"
        assert res_geo.grid_kind == "healpix"
        np.testing.assert_array_equal(np.asarray(res_hp.get_array()), arr_ref_nested)
        np.testing.assert_array_equal(np.asarray(res_geo.get_array()), arr_ref_nested)

    # Explicit ordering= and grid_spec= override DataArray/CRS metadata
    res_override_arg = splt.healpix_plot(
        ax, da_grib_nested, ordering="ring", resolution=(64, 32), dynamic=False
    )
    res_override_spec = splt.healpix_plot(
        ax,
        da_grib_nested,
        grid_spec={"family": "healpix", "nside": nside, "ordering": "ring"},
        resolution=(64, 32),
        dynamic=False,
    )
    np.testing.assert_array_equal(np.asarray(res_override_arg.get_array()), arr_ref_ring)
    np.testing.assert_array_equal(np.asarray(res_override_spec.get_array()), arr_ref_ring)

    # Fail-fast ValueError when HEALPix ordering metadata is missing
    da_no_order = xr.DataArray(
        data_nested,
        dims=("values",),
        attrs={"GRIB_gridType": "healpix", "GRIB_Nside": nside},
    )
    with pytest.raises(ValueError, match="ordering"):
        splt.healpix_plot(ax, da_no_order, resolution=(32, 16), dynamic=False)
    with pytest.raises(ValueError, match="ordering"):
        splt.geo_raster(ax, da_no_order, resolution=(32, 16), dynamic=False)
    with pytest.raises(ValueError, match="ordering"):
        splt.healpix_plot(ax, data_nested, nside=nside, resolution=(32, 16), dynamic=False)

    # 2. reduced_gg: 48-point (12 * 2^2) grid must NOT be misclassified as HEALPix
    pl_48 = np.array([4, 8, 12, 12, 8, 4], dtype=np.int64)
    assert int(pl_48.sum()) == 12 * 2 * 2
    nodes, _ = np.polynomial.legendre.leggauss(int(pl_48.size))
    lats_n2s = np.degrees(np.arcsin(nodes))[::-1]
    lats_s2n = lats_n2s[::-1]
    rgg_vals_n2s = np.concatenate(
        [
            np.sin(np.deg2rad(lv))
            + 0.25 * np.cos(np.deg2rad(np.linspace(0.0, 360.0, int(n), endpoint=False)))
            for lv, n in zip(lats_n2s, pl_48)
        ]
    )
    rgg_vals_s2n = np.concatenate(
        [
            np.sin(np.deg2rad(lv))
            + 0.25 * np.cos(np.deg2rad(np.linspace(0.0, 360.0, int(n), endpoint=False)))
            for lv, n in zip(lats_s2n, pl_48)
        ]
    )

    da_rgg_grib = xr.DataArray(
        rgg_vals_n2s,
        dims=("values",),
        attrs={
            "GRIB_gridType": "reduced_gg",
            "GRIB_N": 3,
            "GRIB_pl": pl_48,
            "GRIB_latitudeOfFirstGridPointInDegrees": float(lats_n2s[0]),
            "GRIB_latitudeOfLastGridPointInDegrees": float(lats_n2s[-1]),
            "GRIB_longitudeOfFirstGridPointInDegrees": 0.0,
            "GRIB_longitudeOfLastGridPointInDegrees": 270.0,
        },
    )
    da_rgg_s2n = xr.DataArray(
        rgg_vals_s2n,
        dims=("values",),
        attrs={
            "GRIB_gridType": "reduced_gg",
            "GRIB_pl": pl_48,
            "GRIB_latitudeOfFirstGridPointInDegrees": float(lats_s2n[0]),
            "GRIB_latitudeOfLastGridPointInDegrees": float(lats_s2n[-1]),
        },
    )
    da_rgg_cf = xr.DataArray(
        rgg_vals_n2s,
        dims=("values",),
        attrs={"grid_mapping": "crs_1"},
        coords={
            "crs_1": xr.DataArray(
                0,
                attrs={
                    "grid_mapping_name": "latitude_longitude",
                    "grid_type": "reduced_gg",
                    "pl": pl_48.tolist(),
                    "lat_first": float(lats_n2s[0]),
                    "lat_last": float(lats_n2s[-1]),
                    "lon_first": 0.0,
                    "lon_last": 270.0,
                },
            ),
        },
    )

    ref_rgg = splt.reduced_gg_plot(
        ax, rgg_vals_n2s, pl=pl_48, latitudes=lats_n2s, resolution=(64, 32), dynamic=False
    )
    arr_ref_rgg = np.asarray(ref_rgg.get_array())

    for da_rgg in (da_rgg_grib, da_rgg_s2n, da_rgg_cf):
        res_rgg = splt.reduced_gg_plot(ax, da_rgg, resolution=(64, 32), dynamic=False)
        res_geo = splt.geo_raster(ax, da_rgg, resolution=(64, 32), dynamic=False)
        assert res_rgg.grid_kind == "reduced_gg"
        assert res_geo.grid_kind == "reduced_gg"
        np.testing.assert_allclose(np.asarray(res_rgg.get_array()), arr_ref_rgg, atol=1e-12)
        np.testing.assert_allclose(np.asarray(res_geo.get_array()), arr_ref_rgg, atol=1e-12)

    plt.close(fig)


def test_geo_grid_precedence_paired_bounds_and_none_pl() -> None:
    xr = pytest.importorskip("xarray")
    from skybornplot._adapters.geo_grid import (
        _coerce_reduced_gg_inputs,
        _detect_geo_grid_kind,
        _extract_reduced_gg_bounds,
    )

    pl_reg = np.array([36, 36, 36], dtype=np.int64)
    vals_reg = np.zeros(int(pl_reg.sum()), dtype=np.float64)
    da_reg = xr.DataArray(
        vals_reg,
        dims=("values",),
        attrs={
            "GRIB_gridType": "reduced_gg",
            "GRIB_pl": pl_reg,
            "GRIB_latitudeOfFirstGridPointInDegrees": 50.0,
            "GRIB_latitudeOfLastGridPointInDegrees": 10.0,
            "GRIB_longitudeOfFirstGridPointInDegrees": 0.0,
            "GRIB_longitudeOfLastGridPointInDegrees": 40.0,
        },
    )

    # Without explicit caller overrides, GRIB regional bounds apply.
    _, _, _, meta_first, meta_span = _coerce_reduced_gg_inputs(da_reg)
    assert meta_first == pytest.approx(0.0)
    assert meta_span == pytest.approx(40.0)

    # Explicit caller lon_first_deg / lon_span_deg override GRIB/CRS metadata.
    _, _, _, override_first, override_span = _coerce_reduced_gg_inputs(
        da_reg, lon_first_deg=15.0, lon_span_deg=120.0
    )
    assert override_first == pytest.approx(15.0)
    assert override_span == pytest.approx(120.0)

    # Single-key grid_spec={"lon_first": ...} must not pair with a lower-priority lon_last.
    lat_f, lat_l, lon_f, lon_l = _extract_reduced_gg_bounds({"lon_first": 10.0}, da_reg.attrs)
    assert (lat_f, lat_l) == (50.0, 10.0)
    assert lon_f == pytest.approx(10.0)
    assert lon_l is None
    _, _, _, spec_first, spec_span = _coerce_reduced_gg_inputs(da_reg, grid_spec={"lon_first": 10.0})
    assert spec_first == pytest.approx(10.0)
    assert spec_span == pytest.approx(360.0)

    # Explicit None metadata attributes must not misclassify a HEALPix DataArray as reduced_gg.
    nside = 2
    da_hp_none_pl = xr.DataArray(
        np.zeros(12 * nside * nside, dtype=np.float64),
        dims=("values",),
        attrs={
            "pl": None,
            "GRIB_pl": None,
            "GRIB_gridType": "healpix",
            "GRIB_Nside": nside,
            "GRIB_orderingConvention": "ring",
        },
    )
    assert _detect_geo_grid_kind(da_hp_none_pl) == "healpix"


def test_raster_geoaxes_missing_transform_warning_guardrail() -> None:
    import warnings

    ccrs = pytest.importorskip("cartopy.crs")

    lon = np.linspace(-180.0, 180.0, 37)
    lat = np.linspace(-80.0, 80.0, 19)
    llon, llat = np.meshgrid(lon, lat)
    field = np.sin(np.deg2rad(llon)) * np.cos(np.deg2rad(llat))

    pl = np.array([16, 24, 32, 32, 24, 16], dtype=np.int64)
    nodes, _ = np.polynomial.legendre.leggauss(int(pl.size))
    rgg_lats = np.degrees(np.arcsin(nodes))[::-1]
    rgg_vals = np.ones(int(np.sum(pl)), dtype=np.float64)

    nside = 4
    hp_vals = np.ones(12 * nside * nside, dtype=np.float64)

    fig = plt.figure(figsize=(8, 4), dpi=80)
    ax_proj = fig.add_subplot(1, 2, 1, projection=ccrs.Robinson())
    ax_geo = fig.add_subplot(1, 2, 2, projection=ccrs.PlateCarree())
    ax_proj.set_global()
    ax_geo.set_global()
    try:
        # 1. raster_pcolormesh & rectilinear geo_raster warn on projected GeoAxes without transform
        with pytest.warns(UserWarning) as rec_rp:
            r_compat = splt.raster_pcolormesh(ax_proj, lon, lat, field, resolution=(48, 32), dynamic=True)
        msg_rp = str(rec_rp[0].message)
        assert "raster_pcolormesh()" in msg_rp
        assert "Robinson" in msg_rp
        assert "transform=ccrs.PlateCarree()" in msg_rp

        with pytest.warns(UserWarning) as rec_gr:
            g_compat = splt.geo_raster(ax_proj, lon, lat, field, resolution=(48, 32), dynamic=False)
        msg_gr = str(rec_gr[0].message)
        assert "geo_raster()" in msg_gr
        assert "Robinson" in msg_gr
        assert "transform=ccrs.PlateCarree()" in msg_gr

        # 2. Explicit transforms, geographic PlateCarree GeoAxes, dynamic redraws, and spherical grids stay silent
        with warnings.catch_warnings(record=True) as silent_rec:
            warnings.simplefilter("always", UserWarning)
            r_exp = splt.raster_pcolormesh(
                ax_proj, lon, lat, field, resolution=(48, 32), dynamic=False, transform=ccrs.PlateCarree()
            )
            g_exp = splt.geo_raster(
                ax_proj, lon, lat, field, resolution=(48, 32), dynamic=False, transform=ccrs.PlateCarree()
            )
            np.testing.assert_array_equal(np.asarray(r_compat.get_array()), np.asarray(r_exp.get_array()))
            np.testing.assert_array_equal(np.asarray(g_compat.get_array()), np.asarray(g_exp.get_array()))

            # Dynamic rebuild on redraw must not re-emit the warning
            fig.canvas.draw()

            # Projected source transform on projected GeoAxes stays silent
            splt.raster_pcolormesh(
                ax_proj,
                np.linspace(-2.0e6, 2.0e6, 12),
                np.linspace(-1.0e6, 1.0e6, 8),
                np.ones((8, 12)),
                resolution=(32, 24),
                dynamic=False,
                transform=ax_proj.projection,
            )

            # Geographic PlateCarree GeoAxes without transform stays silent
            splt.raster_pcolormesh(ax_geo, lon, lat, field, resolution=(48, 32), dynamic=False)
            splt.geo_raster(ax_geo, lon, lat, field, resolution=(48, 32), dynamic=False)

            # Inherently spherical grids (reduced_gg_plot / healpix_plot / geo_raster) stay silent
            splt.reduced_gg_plot(
                ax_proj, rgg_vals, pl=pl, latitudes=rgg_lats, resolution=(48, 32), dynamic=False
            )
            splt.healpix_plot(
                ax_proj, hp_vals, nside=nside, ordering="ring", resolution=(48, 32), dynamic=False
            )
            splt.geo_raster(
                ax_proj, hp_vals, nside=nside, ordering="ring", resolution=(48, 32), dynamic=False
            )
            splt.geo_raster(ax_proj, rgg_vals, pl=pl, latitudes=rgg_lats, resolution=(48, 32), dynamic=False)
        user_warns = [w for w in silent_rec if issubclass(w.category, UserWarning)]
        assert not user_warns, [str(w.message) for w in user_warns]
    finally:
        plt.close(fig)
