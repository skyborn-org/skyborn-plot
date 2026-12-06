"""Cartopy projection-seam, labeling, batching, and shadow_contourf regression tests."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.collections import LineCollection
from matplotlib.path import Path

from skybornplot._core.contour_arrows import (
    _arrow_contour_label_positions,
    _orient_closed_vertices,
    _signed_area,
)
from skybornplot.contour import (
    _blur_filter_factory,
    _validate_contourpy_levels,
    arrow_contour,
    arrow_contour_clabel,
    shadow_contourf,
)


def _point_to_polyline_dist(pt: np.ndarray, poly: np.ndarray) -> float:
    """Return exact Euclidean distance from 2D point ``pt`` to polyline ``poly``."""
    a = poly[:-1]
    b = poly[1:]
    ab = b - a
    ab2 = np.sum(ab * ab, axis=1)
    ap = pt - a
    safe_ab2 = np.where(ab2 > 0.0, ab2, 1.0)
    t = np.where(ab2 > 0.0, np.sum(ap * ab, axis=1) / safe_ab2, 0.0)
    t = np.clip(t, 0.0, 1.0)
    proj = a + t[:, None] * ab
    return float(np.min(np.hypot(proj[:, 0] - pt[0], proj[:, 1] - pt[1])))


def _projected_truth_polylines(contour_set) -> list[np.ndarray]:
    """Build display-space projected contour polylines via ``transform_path``."""
    tr = contour_set.get_transform()
    polylines: list[np.ndarray] = []
    for segs in contour_set.allsegs:
        for seg in segs:
            pts = np.asarray(seg, dtype=float)
            if pts.ndim != 2 or pts.shape[0] < 2:
                continue
            projected = tr.transform_path(Path(pts[:, :2]))
            for poly in projected.to_polygons(closed_only=False):
                arr = np.asarray(poly, dtype=float)
                if arr.ndim == 2 and arr.shape[0] >= 2 and np.all(np.isfinite(arr)):
                    polylines.append(arr)
    return polylines


def _assert_all_arrows_on_projected_contours(contour_set, ax, truth_polylines) -> int:
    """Assert zero NaN vertices, ``ax.transData`` transform, and <1.5 px tip error."""
    artists = contour_set._skyborn_arrow_contour_artists
    assert len(artists) > 0
    tip_count = 0
    for artist in artists:
        atr = artist.get_transform()
        assert atr == ax.transData
        if hasattr(artist, "get_segments"):
            for seg in artist.get_segments():
                assert np.all(
                    np.isfinite(seg)
                ), "Found non-finite LineCollection vertex"
        if hasattr(artist, "get_paths"):
            for path in artist.get_paths():
                assert np.all(
                    np.isfinite(path.vertices)
                ), "Found non-finite PolyCollection vertex"
        for start, end in getattr(artist, "_skyborn_contour_arrow_segments", []):
            tip_count += 1
            assert np.all(np.isfinite(start))
            assert np.all(np.isfinite(end))
            tip_disp = atr.transform(np.atleast_2d(end))[0]
            assert np.all(np.isfinite(tip_disp))
            dist = min(
                _point_to_polyline_dist(tip_disp, poly) for poly in truth_polylines
            )
            assert dist < 1.5, f"Floating arrow tip detected: {dist:.2f} px from path"
    assert tip_count > 0
    return tip_count


def _global_wave_cyclic():
    cartopy_util = pytest.importorskip("cartopy.util")
    lon = np.linspace(0.0, 355.0, 72)
    lat = np.linspace(-80.0, 80.0, 33)
    lon2d, lat2d = np.meshgrid(lon, lat)
    z = (
        np.sin(np.deg2rad(lon2d)) * np.cos(np.deg2rad(lat2d))
        + 0.7 * np.cos(np.deg2rad(lon2d)) * np.cos(np.deg2rad(lat2d)) ** 2
        + 0.5 * np.sin(np.deg2rad(2.0 * lat2d))
    )
    z_cyc, lon_cyc = cartopy_util.add_cyclic_point(z, coord=lon)
    return lon_cyc, lat, z_cyc


def _gaussian_blob(lon2d, lat2d, lon0, lat0, amp=1.0, sigma=22.0):
    dlon = ((lon2d - lon0 + 180.0) % 360.0) - 180.0
    return amp * np.exp(-((dlon / sigma) ** 2 + ((lat2d - lat0) / sigma) ** 2))


@pytest.mark.parametrize("arrow_style", ["swept", "line", "filled"])
def test_arrow_contour_robinson_180_cyclic_no_floating_arrows(arrow_style):
    ccrs = pytest.importorskip("cartopy.crs")
    lon_cyc, lat, z_cyc = _global_wave_cyclic()

    fig = plt.figure(figsize=(8, 4), dpi=100)
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.Robinson(central_longitude=180))
    ax.set_global()

    cs = arrow_contour(
        lon_cyc,
        lat,
        z_cyc,
        levels=[-0.9, -0.5, 0.5, 0.9],
        ax=ax,
        transform=ccrs.PlateCarree(),
        arrow_count=2,
        arrow_length_points=10.0,
        arrow_style=arrow_style,
        colors="black",
    )
    truth_polylines = _projected_truth_polylines(cs)
    _assert_all_arrows_on_projected_contours(cs, ax, truth_polylines)

    labels = arrow_contour_clabel(cs, fontsize=8, inline=False)
    assert len(labels) >= 4
    for label in labels:
        pos = np.asarray(label.get_position(), dtype=float)
        assert np.all(np.isfinite(pos))
        disp = ax.transData.transform(np.atleast_2d(pos))[0]
        dist = min(_point_to_polyline_dist(disp, poly) for poly in truth_polylines)
        assert dist < 2.0

    fig.canvas.draw()
    plt.close(fig)


@pytest.mark.parametrize("arrow_style", ["swept", "line", "filled"])
def test_arrow_contour_robinson_0_crossing_antimeridian_and_orientation(arrow_style):
    ccrs = pytest.importorskip("cartopy.crs")
    cartopy_util = pytest.importorskip("cartopy.util")

    lon = np.linspace(0.0, 355.0, 72)
    lat = np.linspace(-80.0, 80.0, 33)
    lon2d, lat2d = np.meshgrid(lon, lat)
    # Blobs straddling BOTH lon=180 (Robinson(0) seam) and lon=0 (0..360 array seam)
    z = (
        _gaussian_blob(lon2d, lat2d, 180.0, 20.0, amp=1.0)
        + _gaussian_blob(lon2d, lat2d, 0.0, 20.0, amp=1.0)
        + _gaussian_blob(lon2d, lat2d, 180.0, -25.0, amp=-1.0)
        + _gaussian_blob(lon2d, lat2d, 0.0, -25.0, amp=-1.0)
    )
    z_cyc, lon_cyc = cartopy_util.add_cyclic_point(z, coord=lon)

    fig = plt.figure(figsize=(8, 4), dpi=100)
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.Robinson(central_longitude=0))
    ax.set_global()

    cs = arrow_contour(
        lon_cyc,
        lat,
        z_cyc,
        levels=[-0.5, 0.5],
        ax=ax,
        transform=ccrs.PlateCarree(),
        arrow_count=2,
        arrow_style=arrow_style,
        colors="black",
    )
    truth_polylines = _projected_truth_polylines(cs)
    _assert_all_arrows_on_projected_contours(cs, ax, truth_polylines)

    line_artists = [
        a
        for a in cs._skyborn_arrow_contour_artists
        if getattr(a, "_skyborn_contour_kind", None) == "arrow_contour"
    ]
    assert len(line_artists) == 2
    by_level = {a._skyborn_contour_level: a for a in line_artists}
    assert by_level[0.5]._skyborn_contour_direction == "clockwise"
    assert by_level[-0.5]._skyborn_contour_direction == "counterclockwise"
    # Each level has 1 reunited lon=0 loop + 2 antimeridian-split lon=180 arcs = 3 paths
    assert by_level[0.5]._skyborn_contour_path_count == 3
    assert by_level[-0.5]._skyborn_contour_path_count == 3

    # Verify the two antimeridian-split arcs of the positive blob both move clockwise:
    # left map edge (Eastern half, x < 0) moves downward (dy < 0);
    # right map edge (Western half, x > 0) moves upward (dy > 0).
    left_dy = []
    right_dy = []
    x_mid = 0.5 * (ax.get_xlim()[0] + ax.get_xlim()[1])
    x_span = ax.get_xlim()[1] - ax.get_xlim()[0]
    for start, end in by_level[0.5]._skyborn_contour_arrow_segments:
        mx = 0.5 * (start[0] + end[0])
        dy = end[1] - start[1]
        if mx < x_mid - 0.3 * x_span:
            left_dy.append(dy)
        elif mx > x_mid + 0.3 * x_span:
            right_dy.append(dy)
    assert left_dy and all(dy < 0.0 for dy in left_dy)
    assert right_dy and all(dy > 0.0 for dy in right_dy)

    labels = arrow_contour_clabel(cs, fontsize=8, inline=False)
    assert len(labels) >= 4

    fig.canvas.draw()
    plt.close(fig)


@pytest.mark.parametrize(
    "proj_factory",
    [
        lambda ccrs: ccrs.PlateCarree(central_longitude=0),
        lambda ccrs: ccrs.PlateCarree(central_longitude=180),
        lambda ccrs: ccrs.Mollweide(central_longitude=180),
        lambda ccrs: ccrs.Orthographic(120, 20),
    ],
)
def test_arrow_contour_additional_cartopy_projections_and_clabel(proj_factory):
    ccrs = pytest.importorskip("cartopy.crs")
    lon_cyc, lat, z_cyc = _global_wave_cyclic()

    fig = plt.figure(figsize=(8, 4), dpi=100)
    ax = fig.add_subplot(1, 1, 1, projection=proj_factory(ccrs))
    ax.set_global()

    cs = arrow_contour(
        lon_cyc,
        lat,
        z_cyc,
        levels=[-0.8, -0.4, 0.4, 0.8],
        ax=ax,
        transform=ccrs.PlateCarree(),
        arrow_count=2,
        colors="black",
        negative_linestyles="dashed",
    )
    truth_polylines = _projected_truth_polylines(cs)
    _assert_all_arrows_on_projected_contours(cs, ax, truth_polylines)

    # Verify negative contour lines remain dashed while arrowhead barbs are solid
    for artist in cs._skyborn_arrow_contour_artists:
        if isinstance(artist, LineCollection):
            n_main = artist._skyborn_contour_path_count
            styles = artist.get_linestyles()
            if artist._skyborn_contour_level < 0.0:
                for ls in styles[:n_main]:
                    assert ls[1] is not None
            for ls in styles[n_main:]:
                assert ls[1] is None

    labels = arrow_contour_clabel(cs, fontsize=8, inline=False)
    assert len(labels) > 0

    fig.canvas.draw()

    # Remove hook cleans all batched Cartopy artists
    created = list(cs._skyborn_arrow_contour_artists)
    cs.remove()
    assert cs._skyborn_arrow_contour_artists == []
    assert all(artist.axes is None for artist in created)
    plt.close(fig)


def test_arrow_contour_batched_collections_and_clabel_on_plain_axes():
    x = np.linspace(-3.0, 3.0, 60)
    y = np.linspace(-3.0, 3.0, 60)
    xx, yy = np.meshgrid(x, y)
    zz = np.sin(xx * 2.5) * np.cos(yy * 2.5)

    fig, ax = plt.subplots(figsize=(6, 4), dpi=100)
    cs = arrow_contour(xx, yy, zz, levels=[-0.5, 0.5], ax=ax, arrow_count=2)

    raw_seg_count = sum(len(segs) for segs in cs.allsegs)
    assert raw_seg_count > 4
    # Batched by (level, direction): at most 2 directions per level
    assert len(cs._skyborn_arrow_contour_artists) <= 4

    # Label positions cover every individual contour path inside batched collections
    positions = _arrow_contour_label_positions(cs)
    assert len(positions) == raw_seg_count
    labels = arrow_contour_clabel(cs, fontsize=7, inline=False)
    assert len(labels) == raw_seg_count

    fig.canvas.draw()
    plt.close(fig)


def test_arrow_contour_rejects_nonfinite_options_and_handles_nan_geometry():
    x = np.linspace(-2.0, 2.0, 20)
    y = np.linspace(-2.0, 2.0, 20)
    xx, yy = np.meshgrid(x, y)
    zz = xx**2 + yy**2 - 1.0

    fig, ax = plt.subplots()
    for bad_kwargs in (
        {"arrow_size": float("nan")},
        {"arrow_size": float("inf")},
        {"arrow_length_points": float("nan")},
        {"arrow_min_spacing": float("inf")},
    ):
        with pytest.raises(ValueError, match="positive"):
            arrow_contour(xx, yy, zz, levels=[0.5], ax=ax, **bad_kwargs)
    plt.close(fig)

    nan_loop = np.array([[0.0, 0.0], [1.0, np.nan], [1.0, 1.0], [0.0, 0.0]])
    assert _signed_area(nan_loop) == 0.0
    from matplotlib.transforms import IdentityTransform

    oriented = _orient_closed_vertices(nan_loop, True, IdentityTransform())
    np.testing.assert_equal(oriented, nan_loop)


def test_shadow_contourf_cartopy_western_hemisphere_transform_first_and_blur():
    ccrs = pytest.importorskip("cartopy.crs")
    pytest.importorskip("scipy")

    lon = np.linspace(0.0, 360.0, 73)
    lat = np.linspace(-80.0, 80.0, 33)
    lon2d, lat2d = np.meshgrid(lon, lat)
    # Interior Gaussian blob centered at lon=270 (-90W, Western Hemisphere)
    z = np.exp(-(((lon2d - 270.0) / 15.0) ** 2 + (lat2d / 15.0) ** 2))

    fig = plt.figure(figsize=(6, 3), dpi=100)
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree(central_longitude=0))
    ax.set_global()
    cs = shadow_contourf(
        lon,
        lat,
        z,
        levels=[0.3, 0.6, 0.9],
        ax=ax,
        transform=ccrs.PlateCarree(),
        shadow_color="navy",
        shadow_blur=1.2,
    )
    # Both interior bands must receive shadows (2 shadows + 2 fills = 4 artists)
    assert len(cs._skyborn_shadow_artists) == 4
    fig.canvas.draw()
    plt.close(fig)

    # Cartopy transform_first=True with shadow_backend="fast" falls back cleanly
    fig = plt.figure(figsize=(6, 3), dpi=100)
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.Robinson(central_longitude=180))
    ax.set_global()
    cs_tf = shadow_contourf(
        lon2d,
        lat2d,
        z,
        levels=[0.3, 0.6, 0.9],
        ax=ax,
        transform=ccrs.PlateCarree(),
        transform_first=True,
        shadow_backend="fast",
        shadow_blur=0.8,
    )
    assert cs_tf._skyborn_shadow_backend == "standard"
    fig.canvas.draw()
    plt.close(fig)


def test_shadow_contourf_blur_filter_tight_bbox_and_validation():
    pytest.importorskip("scipy")

    # 1-channel float32 alpha blur with tight bbox cropping & uniform RGB color
    blur_fn = _blur_filter_factory(1.0, color="red")
    assert blur_fn is not None
    img = np.zeros((100, 100, 4), dtype=np.float64)
    img[40:50, 40:50, 0] = 1.0
    img[40:50, 40:50, 3] = 0.5
    out, ox, oy = blur_fn(img, 72.0)
    assert out.dtype == np.float32
    assert out.shape[0] < 100 and out.shape[1] < 100
    assert ox > 0 and oy > 0
    np.testing.assert_allclose(out[..., 0], 1.0)
    np.testing.assert_allclose(out[..., 1], 0.0)
    np.testing.assert_allclose(out[..., 2], 0.0)
    assert float(out[..., 3].max()) > 0.0

    # Empty alpha image returns untouched without crashing
    empty = np.zeros((20, 20, 4), dtype=np.float64)
    out_empty, ex, ey = blur_fn(empty, 72.0)
    assert out_empty is empty and ex == 0 and ey == 0

    # Non-finite blur disabled cleanly; non-finite offset & levels rejected
    assert _blur_filter_factory(float("nan")) is None
    with pytest.raises(ValueError, match="finite"):
        _validate_contourpy_levels(np.array([0.0, np.nan, 2.0]))

    fig, ax = plt.subplots()
    z = np.arange(9.0).reshape(3, 3)
    with pytest.raises(ValueError, match="finite"):
        shadow_contourf(ax, z, shadow_offset=(float("nan"), 1.0))
    plt.close(fig)
