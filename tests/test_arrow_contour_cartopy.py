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
                assert np.all(np.isfinite(seg)), "Found non-finite LineCollection vertex"
        if hasattr(artist, "get_paths"):
            for path in artist.get_paths():
                assert np.all(np.isfinite(path.vertices)), "Found non-finite PolyCollection vertex"
        for start, end in getattr(artist, "_skyborn_contour_arrow_segments", []):
            tip_count += 1
            assert np.all(np.isfinite(start))
            assert np.all(np.isfinite(end))
            tip_disp = atr.transform(np.atleast_2d(end))[0]
            assert np.all(np.isfinite(tip_disp))
            dist = min(_point_to_polyline_dist(tip_disp, poly) for poly in truth_polylines)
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

    # Positive seam-split loops (+0.5, +0.9) must be oriented clockwise and
    # negative closed loops (-0.5, -0.9) counterclockwise.
    line_artists = [
        a
        for a in cs._skyborn_arrow_contour_artists
        if getattr(a, "_skyborn_contour_kind", None) == "arrow_contour"
    ]
    by_level = {a._skyborn_contour_level: a for a in line_artists}
    assert by_level[0.5]._skyborn_contour_direction == "clockwise"
    assert by_level[0.9]._skyborn_contour_direction == "clockwise"
    assert by_level[-0.5]._skyborn_contour_direction == "counterclockwise"
    assert by_level[-0.9]._skyborn_contour_direction == "counterclockwise"

    # Right-edge Western arcs of the positive seam-split cell move upward (dy > 0)
    x_mid = 0.5 * (ax.get_xlim()[0] + ax.get_xlim()[1])
    x_span = ax.get_xlim()[1] - ax.get_xlim()[0]
    right_arc_dy = [
        end[1] - start[1]
        for lvl in (0.5, 0.9)
        for start, end in by_level[lvl]._skyborn_contour_arrow_segments
        if 0.5 * (start[0] + end[0]) > x_mid + 0.3 * x_span
    ]
    assert right_arc_dy and all(dy > 0.0 for dy in right_arc_dy)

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


def test_arrow_contour_robinson_0_neg180_to_180_and_zonal_ring_stays_open():
    ccrs = pytest.importorskip("cartopy.crs")

    # -180..180 grid with closed positive blob straddling ±180° (array & map seam)
    lon = np.linspace(-180.0, 180.0, 73)
    lat = np.linspace(-80.0, 80.0, 33)
    lon2d, lat2d = np.meshgrid(lon, lat)
    z_blob = _gaussian_blob(lon2d, lat2d, 180.0, 20.0, amp=1.0)

    fig = plt.figure(figsize=(8, 4), dpi=100)
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.Robinson(central_longitude=0))
    ax.set_global()
    cs = arrow_contour(
        lon,
        lat,
        z_blob,
        levels=[0.5],
        ax=ax,
        transform=ccrs.PlateCarree(),
        arrow_count=2,
        colors="black",
    )
    truth = _projected_truth_polylines(cs)
    _assert_all_arrows_on_projected_contours(cs, ax, truth)
    assert len(cs._skyborn_arrow_contour_artists) == 1
    artist = cs._skyborn_arrow_contour_artists[0]
    assert artist._skyborn_contour_direction == "clockwise"
    x_mid = 0.5 * (ax.get_xlim()[0] + ax.get_xlim()[1])
    x_span = ax.get_xlim()[1] - ax.get_xlim()[0]
    left_dy = [
        e[1] - s[1]
        for s, e in artist._skyborn_contour_arrow_segments
        if 0.5 * (s[0] + e[0]) < x_mid - 0.3 * x_span
    ]
    right_dy = [
        e[1] - s[1]
        for s, e in artist._skyborn_contour_arrow_segments
        if 0.5 * (s[0] + e[0]) > x_mid + 0.3 * x_span
    ]
    assert left_dy and all(dy < 0.0 for dy in left_dy)
    assert right_dy and all(dy > 0.0 for dy in right_dy)
    plt.close(fig)

    # 360° zonal ring (net longitude shift ±360 != 0) must remain open ("forward")
    # and orient consistently westward (dx < 0) for both ascending and descending lat.
    for lat_order, z_zonal in (
        (lat, np.sin(np.deg2rad(lat2d))),
        (lat[::-1], np.sin(np.deg2rad(lat2d[::-1, :]))),
    ):
        fig = plt.figure(figsize=(8, 4), dpi=100)
        ax = fig.add_subplot(1, 1, 1, projection=ccrs.Robinson(central_longitude=180))
        ax.set_global()
        cs_z = arrow_contour(
            lon,
            lat_order,
            z_zonal,
            levels=[0.3],
            ax=ax,
            transform=ccrs.PlateCarree(),
            arrow_count=2,
            positive_direction="clockwise",
            colors="black",
        )
        assert len(cs_z._skyborn_arrow_contour_artists) == 1
        z_artist = cs_z._skyborn_arrow_contour_artists[0]
        assert z_artist._skyborn_contour_direction == "forward"
        assert len(z_artist._skyborn_contour_arrow_segments) > 0
        for start, end in z_artist._skyborn_contour_arrow_segments:
            sd = ax.transData.transform([start])[0]
            ed = ax.transData.transform([end])[0]
            assert ed[0] - sd[0] < 0.0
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


def _make_batched_rust_stubs(call_counts: dict[str, int]):
    """Build exact reference Python stubs matching the 3 batched Rust kernels."""
    import skybornplot._core.contour_arrows as arrow_mod

    def stitch_stub(
        vertices,
        poly_offsets,
        segment_ids,
        group_ids,
        raw_closed_flags,
        orient_modes,
        tol_px=1e-2,
        min_length_px=0.5,
    ):
        call_counts["stitch"] += 1
        assert vertices.dtype == np.float64 and vertices.flags["C_CONTIGUOUS"]
        assert vertices.ndim == 2 and vertices.shape[1] == 2
        assert poly_offsets.dtype == np.intp
        assert segment_ids.dtype == np.intp
        assert group_ids.dtype == np.intp
        assert raw_closed_flags.dtype == bool
        assert orient_modes.dtype == np.int8
        n_polys = len(poly_offsets) - 1
        assert len(segment_ids) == n_polys
        assert len(group_ids) == n_polys
        assert len(raw_closed_flags) == n_polys
        assert len(orient_modes) == n_polys

        # Group polygons by (group_id, segment_id) preserving input order
        by_group: dict[int, list[tuple[np.ndarray, bool, int]]] = {}
        seg_order: list[tuple[int, int]] = []
        seg_polys: dict[tuple[int, int], list[np.ndarray]] = {}
        seg_meta: dict[tuple[int, int], tuple[bool, int]] = {}
        for i in range(n_polys):
            key = (int(group_ids[i]), int(segment_ids[i]))
            if key not in seg_polys:
                seg_order.append(key)
                seg_polys[key] = []
                seg_meta[key] = (bool(raw_closed_flags[i]), int(orient_modes[i]))
            seg_polys[key].append(vertices[int(poly_offsets[i]) : int(poly_offsets[i + 1])])

        for gid, sid in seg_order:
            raw_cl, omode = seg_meta[(gid, sid)]
            stitched = arrow_mod._stitch_contiguous_display_subpaths(
                seg_polys[(gid, sid)], tol=tol_px, min_length=min_length_px
            )
            by_group.setdefault(gid, [])
            for sp in stitched:
                by_group[gid].append((sp, raw_cl, omode))

        out_verts_list = []
        out_offsets = [0]
        out_gids = []
        out_raw_closed = []
        out_closed = []
        out_lengths = []
        for gid, items in by_group.items():
            omode = items[0][2]
            reunited = arrow_mod._stitch_level_cyclic_subpaths([(p, rc) for p, rc, _ in items], tol=tol_px)
            for pts, rc in reunited:
                closed = arrow_mod._is_closed_path(pts)
                if closed and omode != 0:
                    area = arrow_mod._signed_area(pts)
                    if area != 0.0 and (area < 0.0) != (omode < 0):
                        pts = np.ascontiguousarray(pts[::-1], dtype=np.float64)
                length = arrow_mod._segment_total_length(pts)
                if np.isfinite(length) and length > min_length_px:
                    out_verts_list.append(pts)
                    out_offsets.append(out_offsets[-1] + pts.shape[0])
                    out_gids.append(gid)
                    out_raw_closed.append(rc)
                    out_closed.append(closed)
                    out_lengths.append(length)

        out_vertices = (
            np.ascontiguousarray(np.concatenate(out_verts_list, axis=0), dtype=np.float64)
            if out_verts_list
            else np.empty((0, 2), dtype=np.float64)
        )
        return (
            out_vertices,
            np.asarray(out_offsets, dtype=np.intp),
            np.asarray(out_gids, dtype=np.intp),
            np.asarray(out_raw_closed, dtype=bool),
            np.asarray(out_closed, dtype=bool),
            np.asarray(out_lengths, dtype=np.float64),
        )

    def build_arrows_batch_stub(
        vertices,
        path_offsets,
        arrow_style,
        arrow_count,
        arrow_lengths,
        arrow_size,
        arrow_angle=22.5,
        min_spacing_override=None,
    ):
        call_counts["arrows"] += 1
        assert vertices.dtype == np.float64 and vertices.flags["C_CONTIGUOUS"]
        assert path_offsets.dtype == np.intp
        assert arrow_lengths.dtype == np.float64
        n_paths = len(path_offsets) - 1
        assert arrow_lengths.shape == (n_paths,)
        assert arrow_style in {"swept", "line", "filled"}

        heads_list = []
        head_offsets = [0]
        meta_list = []
        meta_offsets = [0]
        for i in range(n_paths):
            pts = vertices[int(path_offsets[i]) : int(path_offsets[i + 1])]
            total_length = arrow_mod._segment_total_length(pts)
            h, m = arrow_mod._build_display_arrows(
                pts,
                total_length,
                arrow_count,
                float(arrow_lengths[i]),
                arrow_size,
                arrow_style,
                arrow_angle,
                min_spacing_override,
            )
            if h.size:
                heads_list.append(h)
                head_offsets.append(head_offsets[-1] + h.shape[0])
            else:
                head_offsets.append(head_offsets[-1])
            if m.size:
                m_arr = m.reshape(-1, 2, 2)
                meta_list.append(m_arr)
                meta_offsets.append(meta_offsets[-1] + m_arr.shape[0])
            else:
                meta_offsets.append(meta_offsets[-1])

        empty_h_shape = (0, 3, 2) if arrow_style == "filled" else (0, 2, 2)
        heads = (
            np.concatenate(heads_list, axis=0) if heads_list else np.empty(empty_h_shape, dtype=np.float64)
        )
        meta = np.concatenate(meta_list, axis=0) if meta_list else np.empty((0, 2, 2), dtype=np.float64)
        return (
            heads,
            np.asarray(head_offsets, dtype=np.intp),
            meta,
            np.asarray(meta_offsets, dtype=np.intp),
        )

    def select_anchors_batch_stub(
        vertices,
        path_offsets,
        arrow_midpoints,
        midpoint_offsets,
        closed_flags,
        n_candidates=200,
    ):
        call_counts["labels"] += 1
        assert vertices.dtype == np.float64 and vertices.flags["C_CONTIGUOUS"]
        assert path_offsets.dtype == np.intp
        assert arrow_midpoints.dtype == np.float64 and arrow_midpoints.flags["C_CONTIGUOUS"]
        assert midpoint_offsets.dtype == np.intp
        assert closed_flags.dtype == bool
        assert n_candidates == 200
        n_paths = len(path_offsets) - 1
        assert len(midpoint_offsets) == n_paths + 1
        assert len(closed_flags) == n_paths

        anchors = np.full((n_paths, 2), np.nan, dtype=np.float64)
        valid = np.zeros(n_paths, dtype=bool)
        for i in range(n_paths):
            pts = vertices[int(path_offsets[i]) : int(path_offsets[i + 1])]
            mids = arrow_midpoints[int(midpoint_offsets[i]) : int(midpoint_offsets[i + 1])]
            anchor = arrow_mod._label_anchor_away_from_arrows(pts, mids, bool(closed_flags[i]))
            if anchor is not None and np.all(np.isfinite(anchor)):
                anchors[i] = anchor
                valid[i] = True
        return anchors, valid

    return stitch_stub, build_arrows_batch_stub, select_anchors_batch_stub


@pytest.mark.parametrize("arrow_style", ["swept", "line", "filled"])
def test_batched_rust_dispatch_matches_python_fallback_on_cartopy(monkeypatch, arrow_style):
    import skybornplot._core.contour_arrows as arrow_mod

    ccrs = pytest.importorskip("cartopy.crs")
    lon_cyc, lat, z_cyc = _global_wave_cyclic()

    # Baseline: pure-Python fallback path
    monkeypatch.setattr(arrow_mod, "_native_stitch_display_contour_subpaths", None)
    monkeypatch.setattr(arrow_mod, "_native_build_contour_arrows_batch", None)
    monkeypatch.setattr(arrow_mod, "_native_select_contour_label_anchors_batch", None)
    fig_py = plt.figure(figsize=(8, 4), dpi=100)
    ax_py = fig_py.add_subplot(1, 1, 1, projection=ccrs.Robinson(central_longitude=180))
    ax_py.set_global()
    cs_py = arrow_contour(
        lon_cyc,
        lat,
        z_cyc,
        levels=[-0.9, -0.5, 0.5, 0.9],
        ax=ax_py,
        transform=ccrs.PlateCarree(),
        arrow_count=2,
        arrow_style=arrow_style,
        colors="black",
    )
    pos_py = _arrow_contour_label_positions(cs_py)

    # Batched Rust-dispatch path via exact-contract stubs
    counts = {"stitch": 0, "arrows": 0, "labels": 0}
    stitch_stub, arrows_stub, labels_stub = _make_batched_rust_stubs(counts)
    monkeypatch.setattr(arrow_mod, "_native_stitch_display_contour_subpaths", stitch_stub)
    monkeypatch.setattr(arrow_mod, "_native_build_contour_arrows_batch", arrows_stub)
    monkeypatch.setattr(arrow_mod, "_native_select_contour_label_anchors_batch", labels_stub)
    fig_rs = plt.figure(figsize=(8, 4), dpi=100)
    ax_rs = fig_rs.add_subplot(1, 1, 1, projection=ccrs.Robinson(central_longitude=180))
    ax_rs.set_global()
    cs_rs = arrow_contour(
        lon_cyc,
        lat,
        z_cyc,
        levels=[-0.9, -0.5, 0.5, 0.9],
        ax=ax_rs,
        transform=ccrs.PlateCarree(),
        arrow_count=2,
        arrow_style=arrow_style,
        colors="black",
    )
    pos_rs = _arrow_contour_label_positions(cs_rs)

    # Exactly 1 batched FFI call for each kernel
    assert counts == {"stitch": 1, "arrows": 1, "labels": 1}

    # Exact parity in artists, geometry, metadata, and label anchor positions
    assert len(cs_rs._skyborn_arrow_contour_artists) == len(cs_py._skyborn_arrow_contour_artists)
    for a_rs, a_py in zip(cs_rs._skyborn_arrow_contour_artists, cs_py._skyborn_arrow_contour_artists):
        assert a_rs._skyborn_contour_level == a_py._skyborn_contour_level
        assert a_rs._skyborn_contour_direction == a_py._skyborn_contour_direction
        assert a_rs._skyborn_contour_kind == a_py._skyborn_contour_kind
        if hasattr(a_py, "get_segments"):
            segs_rs = a_rs.get_segments()
            segs_py = a_py.get_segments()
            assert len(segs_rs) == len(segs_py)
            for s_rs, s_py in zip(segs_rs, segs_py):
                np.testing.assert_allclose(s_rs, s_py, rtol=1e-12, atol=1e-12)
        if hasattr(a_py, "get_paths"):
            paths_rs = a_rs.get_paths()
            paths_py = a_py.get_paths()
            assert len(paths_rs) == len(paths_py)
            for p_rs, p_py in zip(paths_rs, paths_py):
                np.testing.assert_allclose(p_rs.vertices, p_py.vertices, rtol=1e-12, atol=1e-12)
        meta_rs = getattr(a_rs, "_skyborn_contour_arrow_segments", [])
        meta_py = getattr(a_py, "_skyborn_contour_arrow_segments", [])
        np.testing.assert_allclose(meta_rs, meta_py, rtol=1e-12, atol=1e-12)

    np.testing.assert_allclose(pos_rs, pos_py, rtol=1e-12, atol=1e-12)
    plt.close(fig_py)
    plt.close(fig_rs)


def test_batched_rust_dispatch_respects_monkeypatches_and_warns_on_bad_transform(
    monkeypatch,
):
    import warnings
    from unittest.mock import Mock

    import skybornplot._core.contour_arrows as arrow_mod

    x = np.linspace(-2.0, 2.0, 30)
    y = np.linspace(-2.0, 2.0, 30)
    xx, yy = np.meshgrid(x, y)
    zz = np.sin(xx * 2.0) * np.cos(yy * 2.0)

    counts = {"stitch": 0, "arrows": 0, "labels": 0}
    stitch_stub, arrows_stub, labels_stub = _make_batched_rust_stubs(counts)
    monkeypatch.setattr(arrow_mod, "_native_stitch_display_contour_subpaths", stitch_stub)
    monkeypatch.setattr(arrow_mod, "_native_build_contour_arrows_batch", arrows_stub)
    monkeypatch.setattr(arrow_mod, "_native_select_contour_label_anchors_batch", labels_stub)

    # Plain XY axes should NOT call stitch_stub, SHOULD call arrows_stub & labels_stub
    fig, ax = plt.subplots()
    cs = arrow_contour(xx, yy, zz, levels=[-0.4, 0.4], ax=ax, arrow_count=2)
    pos = _arrow_contour_label_positions(cs)
    assert counts == {"stitch": 0, "arrows": 1, "labels": 1}
    assert len(pos) > 0

    # Monkeypatching _build_arrow_segments_python bypasses batched Rust for "line"
    monkeypatch.setattr(
        arrow_mod,
        "_build_arrow_segments_python",
        lambda *args: (np.empty((0, 2, 2)), np.empty((0, 2, 2))),
    )
    arrow_contour(xx, yy, zz, levels=[0.4], ax=ax, arrow_count=1, arrow_style="line")
    assert counts["arrows"] == 1  # Still 1; bypassed for monkeypatched "line"

    # Corrupt one artist's inverse transform under batched label anchor dispatch:
    # must warn and skip only that artist without crashing the remaining ones.
    bad_inv = Mock()
    bad_inv.transform.side_effect = ValueError("Inverse transform failure")
    bad_tr = Mock()
    good_tr = cs._skyborn_arrow_contour_artists[0].get_transform()
    bad_tr.transform.side_effect = good_tr.transform
    bad_tr.inverted.return_value = bad_inv
    cs._skyborn_arrow_contour_artists[0].get_transform = lambda: bad_tr

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        partial_pos = _arrow_contour_label_positions(cs)
    assert len(partial_pos) < len(pos)
    assert any(
        "Failed to compute label position" in str(item.message)
        for item in caught
        if issubclass(item.category, RuntimeWarning)
    )
    plt.close(fig)


@pytest.mark.parametrize(
    "proj_factory",
    [
        lambda ccrs: ccrs.PlateCarree(),
        lambda ccrs: ccrs.Mercator(),
        lambda ccrs: ccrs.LambertConformal(central_longitude=0.0, central_latitude=0.0),
        lambda ccrs: ccrs.Robinson(),
    ],
)
@pytest.mark.parametrize("lat_order", ["asc", "desc"])
@pytest.mark.parametrize("positive_direction", ["clockwise", "counterclockwise"])
def test_arrow_contour_regional_cartopy_open_and_closed_rust_python_parity(
    monkeypatch, proj_factory, lat_order, positive_direction
):
    import skybornplot._core.contour_arrows as arrow_mod

    ccrs = pytest.importorskip("cartopy.crs")
    lon = np.linspace(-20.0, 20.0, 41)
    lat = np.linspace(-10.0, 10.0, 29)
    lon2d, lat2d = np.meshgrid(lon, lat)
    z = 6.0 * np.exp(-(((lon2d + 10.0) / 14.0) ** 2 + (lat2d / 14.0) ** 2)) - 6.0 * np.exp(
        -(((lon2d - 10.0) / 14.0) ** 2 + (lat2d / 14.0) ** 2)
    )
    if lat_order == "desc":
        lat = lat[::-1]
        z = z[::-1, :]

    def _run_case(use_rust_stubs: bool):
        if use_rust_stubs:
            counts = {"stitch": 0, "arrows": 0, "labels": 0}
            stitch_stub, arrows_stub, labels_stub = _make_batched_rust_stubs(counts)
            monkeypatch.setattr(arrow_mod, "_native_stitch_display_contour_subpaths", stitch_stub)
            monkeypatch.setattr(arrow_mod, "_native_build_contour_arrows_batch", arrows_stub)
            monkeypatch.setattr(arrow_mod, "_native_select_contour_label_anchors_batch", labels_stub)
        else:
            monkeypatch.setattr(arrow_mod, "_native_stitch_display_contour_subpaths", None)
            monkeypatch.setattr(arrow_mod, "_native_build_contour_arrows_batch", None)
            monkeypatch.setattr(arrow_mod, "_native_select_contour_label_anchors_batch", None)

        proj = proj_factory(ccrs)
        fig = plt.figure(figsize=(5, 4), dpi=100)
        ax = fig.add_subplot(1, 1, 1, projection=proj)
        ax.set_extent([-20.0, 20.0, -10.0, 10.0], crs=ccrs.PlateCarree())
        cs = arrow_contour(
            lon,
            lat,
            z,
            levels=[-4.0, -2.0, 2.0, 4.0],
            ax=ax,
            transform=ccrs.PlateCarree(),
            arrow_count=2,
            positive_direction=positive_direction,
            colors="black",
        )
        c_pos = ax.transData.transform(proj.transform_point(-10.0, 0.0, ccrs.PlateCarree()))
        c_neg = ax.transData.transform(proj.transform_point(10.0, 0.0, ccrs.PlateCarree()))
        by_level = {}
        for artist in cs._skyborn_arrow_contour_artists:
            lvl = float(artist._skyborn_contour_level)
            is_pos = lvl > 0.0
            want_cw = positive_direction == "clockwise" if is_pos else positive_direction != "clockwise"
            expected_dir = ("clockwise" if want_cw else "counterclockwise") if abs(lvl) == 4.0 else "forward"
            assert artist._skyborn_contour_direction == expected_dir
            center = c_pos if is_pos else c_neg
            segs = artist._skyborn_contour_arrow_segments
            assert len(segs) > 0
            for start, end in segs:
                sd = ax.transData.transform([start])[0]
                ed = ax.transData.transform([end])[0]
                md = 0.5 * (sd + ed)
                cross = (md[0] - center[0]) * (ed[1] - sd[1]) - (md[1] - center[1]) * (ed[0] - sd[0])
                assert cross < 0.0 if want_cw else cross > 0.0
            by_level[lvl] = (
                artist._skyborn_contour_direction,
                [np.asarray(s, dtype=float) for s in artist.get_segments()],
                np.asarray(segs, dtype=float),
            )
        plt.close(fig)
        return by_level

    py_out = _run_case(use_rust_stubs=False)
    rs_out = _run_case(use_rust_stubs=True)
    assert set(py_out) == set(rs_out) == {-4.0, -2.0, 2.0, 4.0}
    for lvl in (-4.0, -2.0, 2.0, 4.0):
        assert rs_out[lvl][0] == py_out[lvl][0]
        assert len(rs_out[lvl][1]) == len(py_out[lvl][1])
        for s_rs, s_py in zip(rs_out[lvl][1], py_out[lvl][1]):
            np.testing.assert_allclose(s_rs, s_py, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(rs_out[lvl][2], py_out[lvl][2], rtol=1e-12, atol=1e-12)


def test_cyclic_stitching_rust_python_parity_on_complex_seams():
    """Native Rust and Python fallback cyclic stitchers must match on chains, loops, pinches, and saddles."""
    import skybornplot._core.contour_arrows as arrow_mod

    native_stitch = arrow_mod._native_stitch_display_contour_subpaths
    assert native_stitch is not None

    subpaths: list[tuple[np.ndarray, bool]] = []

    # 30 multi-piece open chains (5 pieces each = 150 segments) in reversed piece order
    for chain in range(30):
        y = float(chain) * 15.0
        for piece in reversed(range(5)):
            x0 = float(piece) * 10.0
            x1 = x0 + 5.0
            x2 = x0 + 10.0 + (0.002 if piece < 4 else 0.0)
            pts = np.array([[x0, y], [x1, y], [x2, y]], dtype=np.float64)
            subpaths.append((pts, piece == 2))

    # 15 closed circular loops split into 4 smooth arcs each (60 segments)
    for loop_idx in range(15):
        cx = 200.0 + float(loop_idx) * 40.0
        cy = 100.0
        r = 12.0
        n_total = 40
        for arc in range(4):
            ks = np.arange(arc * 10, arc * 10 + 11) % n_total
            th = 2.0 * np.pi * ks / float(n_total)
            pts = np.column_stack((cx + r * np.cos(th), cy + r * np.sin(th)))
            subpaths.append((pts, True))

    # Pinch point: 3 open segments sharing a junction (degree > 2 -> must not merge)
    subpaths.append((np.array([[-50.0, 0.0], [-40.0, 0.0]], dtype=np.float64), False))
    subpaths.append((np.array([[-40.001, 0.0], [-30.0, 1.0]], dtype=np.float64), False))
    subpaths.append((np.array([[-39.999, 0.0], [-30.0, -1.0]], dtype=np.float64), False))

    # Saddle crossing: 90-degree turn (dot <= 0.5 -> must not merge)
    subpaths.append((np.array([[-50.0, 50.0], [-40.0, 50.0]], dtype=np.float64), False))
    subpaths.append((np.array([[-40.0, 50.002], [-40.0, 60.0]], dtype=np.float64), False))

    # Pre-closed loop
    subpaths.append(
        (
            np.array([[-100.0, -100.0], [-90.0, -100.0], [-90.0, -90.0], [-100.0, -100.0]], dtype=np.float64),
            True,
        )
    )

    # Extreme synthetic coordinates exceeding 2^52 and i64::MAX cell bounds
    for base, step in ((1e16, 1e12), (1e25, 1e21)):
        subpaths.append(
            (
                np.array([[base, 0.0], [base + step, 0.0], [base + 2.0 * step, 0.0]], dtype=np.float64),
                False,
            )
        )
        subpaths.append(
            (
                np.array(
                    [[base + 2.0 * step, 0.0], [base + 3.0 * step, 0.0], [base + 4.0 * step, 0.0]],
                    dtype=np.float64,
                ),
                False,
            )
        )

    py_stitched = arrow_mod._stitch_level_cyclic_subpaths(subpaths, tol=1e-2)

    packed = np.ascontiguousarray(np.concatenate([p for p, _ in subpaths], axis=0), dtype=np.float64)
    offsets = np.empty(len(subpaths) + 1, dtype=np.intp)
    offsets[0] = 0
    np.cumsum([p.shape[0] for p, _ in subpaths], out=offsets[1:])
    seg_ids = np.arange(len(subpaths), dtype=np.intp)
    grp_ids = np.zeros(len(subpaths), dtype=np.intp)
    raw_closed = np.asarray([rc for _, rc in subpaths], dtype=bool)
    orient_modes = np.zeros(len(subpaths), dtype=np.int8)

    rs_verts, rs_offsets, _, rs_raw_closed, _, _ = native_stitch(
        packed,
        offsets,
        seg_ids,
        grp_ids,
        raw_closed,
        orient_modes,
        1e-2,
        0.5,
    )
    rs_stitched = [
        (rs_verts[int(rs_offsets[i]) : int(rs_offsets[i + 1])], bool(rs_raw_closed[i]))
        for i in range(len(rs_offsets) - 1)
    ]

    # 30 chains + 15 closed loops + 3 pinch + 2 saddle + 1 pre-closed + 2 extreme chains = 53
    assert len(py_stitched) == 53
    assert len(rs_stitched) == len(py_stitched)
    for (p_py, rc_py), (p_rs, rc_rs) in zip(py_stitched, rs_stitched):
        assert rc_py == rc_rs
        np.testing.assert_allclose(p_rs, p_py, rtol=1e-12, atol=1e-12)


def test_prepare_projected_level_segments_constant_transform_calls_and_fallback():
    """_prepare_projected_level_segments must vectorize orientation probes to O(1) transform calls per level."""
    import skybornplot._core.contour_arrows as arrow_mod

    class _CountingNonAffineTransform:
        is_affine = False

        def __init__(self, *, flip_y: bool = False, fail_large_query: bool = False) -> None:
            self.calls = 0
            self.flip_y = flip_y
            self.fail_large_query = fail_large_query

        def transform(self, pts: np.ndarray) -> np.ndarray:
            self.calls += 1
            arr = np.asarray(pts, dtype=float)
            if self.fail_large_query and arr.shape[0] > 3:
                raise ValueError("simulated vectorized domain error")
            x = arr[:, 0] * 1.5 + 0.01 * np.sin(np.deg2rad(arr[:, 1]))
            y = (-arr[:, 1] if self.flip_y else arr[:, 1]) * 1.2
            return np.column_stack((x, y))

    # Build a level with 25 closed loops, 20 cyclic-wrap ±360° loops (40 open segments),
    # and 25 remaining open segments = 90 segments total.
    segments: list[np.ndarray] = []
    for i in range(25):
        cx = -140.0 + i * 10.0
        cy = -50.0 + (i % 5) * 20.0
        # CCW square (positive raw signed area)
        segments.append(
            np.array(
                [[cx, cy], [cx + 4.0, cy], [cx + 4.0, cy + 4.0], [cx, cy + 4.0], [cx, cy]],
                dtype=float,
            )
        )
    for i in range(20):
        lat0 = -70.0 + i * 7.0
        lat1 = lat0 + 2.0
        # Two open arcs forming a closed CCW loop split across 0°/360° seam
        seg_east = np.array([[0.0, lat0], [5.0, lat0], [5.0, lat1], [0.0, lat1]], dtype=float)
        seg_west = np.array([[360.0, lat1], [355.0, lat1], [355.0, lat0], [360.0, lat0]], dtype=float)
        segments.append(seg_east)
        segments.append(seg_west)
    for i in range(25):
        lat0 = -60.0 + i * 4.5
        segments.append(np.array([[-100.0, lat0], [-80.0, lat0 + 1.0], [-60.0, lat0]], dtype=float))

    tr = _CountingNonAffineTransform(flip_y=False)
    prepared = arrow_mod._prepare_projected_level_segments(
        segments,
        level=1.0,
        clockwise=True,
        transform=tr,
        positive_clockwise=True,
        grid_orientation_sign=1.0,
    )
    # Must invoke transform.transform at most once per level (not once per segment).
    assert tr.calls == 1
    assert len(prepared) == len(segments)
    # All 25 originally closed + 40 cyclic-wrap members = 65 raw_closed=True, 25 remaining open
    assert sum(1 for _, rc in prepared if rc) == 65
    assert sum(1 for _, rc in prepared if not rc) == 25

    # Verify fallback to per-segment probing when the vectorized transform raises a domain error
    # produces identical results.
    tr_fallback = _CountingNonAffineTransform(flip_y=False, fail_large_query=True)
    prepared_fallback = arrow_mod._prepare_projected_level_segments(
        segments,
        level=1.0,
        clockwise=True,
        transform=tr_fallback,
        positive_clockwise=True,
        grid_orientation_sign=1.0,
    )
    assert tr_fallback.calls > 1
    assert len(prepared_fallback) == len(prepared)
    for (p_vec, rc_vec), (p_fb, rc_fb) in zip(prepared, prepared_fallback):
        assert rc_vec == rc_fb
        np.testing.assert_allclose(p_vec, p_fb, rtol=1e-12, atol=1e-12)

    # Zero contour level still detects cyclic-wrap loops with zero transform calls.
    tr_zero = _CountingNonAffineTransform(flip_y=False)
    prepared_zero = arrow_mod._prepare_projected_level_segments(
        segments,
        level=0.0,
        clockwise=True,
        transform=tr_zero,
        positive_clockwise=True,
        grid_orientation_sign=1.0,
    )
    assert tr_zero.calls == 0
    assert sum(1 for _, rc in prepared_zero if rc) == 65


def test_arrow_contour_and_shadow_contourf_auto_cyclic_global_dataarray():
    ccrs = pytest.importorskip("cartopy.crs")
    xr = pytest.importorskip("xarray")

    lon = np.linspace(0.0, 355.0, 72)
    lat = np.linspace(-80.0, 80.0, 33)
    lon2d, lat2d = np.meshgrid(lon, lat)
    z = _gaussian_blob(lon2d, lat2d, 0.0, 15.0, amp=1.0) - _gaussian_blob(lon2d, lat2d, 180.0, -20.0, amp=0.9)
    da = xr.DataArray(z.copy(), dims=("lat", "lon"), coords={"lat": lat.copy(), "lon": lon.copy()})

    # arrow_contour with unwrapped DataArray closes prime meridian seam automatically
    fig = plt.figure(figsize=(8, 4), dpi=100)
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.Robinson(central_longitude=0))
    ax.set_global()
    cs_auto = arrow_contour(
        ax,
        da,
        levels=[-0.5, 0.5],
        transform=ccrs.PlateCarree(),
        arrow_count=2,
        colors="black",
    )
    truth_polylines = _projected_truth_polylines(cs_auto)
    _assert_all_arrows_on_projected_contours(cs_auto, ax, truth_polylines)
    # Positive blob at lon=0 must be reunited into a single closed loop (1 path)
    pos_artist = next(
        a for a in cs_auto._skyborn_arrow_contour_artists if a._skyborn_contour_level == pytest.approx(0.5)
    )
    assert pos_artist._skyborn_contour_path_count == 1
    assert pos_artist._skyborn_contour_direction == "clockwise"
    # Verify arrow_contour_clabel remains compatible with wrapped QuadContourSet
    labels = arrow_contour_clabel(cs_auto, fontsize=8, inline=False)
    assert len(labels) >= 2
    fig.canvas.draw()
    plt.close(fig)

    # shadow_contourf with unwrapped DataArray closes prime meridian seam automatically
    fig = plt.figure(figsize=(8, 4), dpi=100)
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.Robinson(central_longitude=0))
    ax.set_global()
    captured_shapes: list[tuple[int, ...]] = []
    orig_contourf = ax.contourf

    def spy_contourf(*cargs, **ckwargs):
        captured_shapes.append(tuple(np.asarray(cargs[0]).shape))
        captured_shapes.append(tuple(np.asarray(cargs[2]).shape))
        assert "cyclic" not in ckwargs
        assert "period_x" not in ckwargs
        return orig_contourf(*cargs, **ckwargs)

    ax.contourf = spy_contourf
    csf_auto = shadow_contourf(
        ax,
        da,
        levels=[-0.8, -0.4, 0.4, 0.8],
        transform=ccrs.PlateCarree(),
    )
    assert captured_shapes == [(73,), (33, 73)]
    assert len(csf_auto._skyborn_shadow_artists) > 0
    fig.canvas.draw()
    plt.close(fig)

    # Caller-owned DataArray was not mutated in place
    assert da.shape == (33, 72)
    assert da.coords["lon"].shape == (72,)
    np.testing.assert_array_equal(da.values, z)


def test_cartopy_cyclic_already_closed_false_regional_descending_and_curvilinear():
    ccrs = pytest.importorskip("cartopy.crs")

    lat = np.linspace(-80.0, 80.0, 17)

    # 1. Already-closed 0..360 grid must not duplicate longitude column under "auto" or True
    lon_closed = np.linspace(0.0, 360.0, 73)
    lon2d_c, lat2d_c = np.meshgrid(lon_closed, lat)
    z_closed = _gaussian_blob(lon2d_c, lat2d_c, 0.0, 10.0)
    for cyclic_mode in ("auto", True):
        fig = plt.figure(figsize=(6, 3))
        ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
        seen_nx: list[int] = []
        orig_contour = ax.contour

        def spy_contour(*cargs, _orig=orig_contour, _seen=seen_nx, **ckwargs):
            _seen.append(np.asarray(cargs[0]).shape[-1])
            return _orig(*cargs, **ckwargs)

        ax.contour = spy_contour
        arrow_contour(
            ax,
            lon_closed,
            lat,
            z_closed,
            levels=[0.3, 0.6],
            transform=ccrs.PlateCarree(),
            cyclic=cyclic_mode,
        )
        assert seen_nx == [73]
        plt.close(fig)

    # 2. cyclic=False disables wrapping on global unwrapped Cartopy grid
    lon_open = np.linspace(0.0, 355.0, 72)
    lon2d_o, lat2d_o = np.meshgrid(lon_open, lat)
    z_open = _gaussian_blob(lon2d_o, lat2d_o, 0.0, 10.0)
    fig = plt.figure(figsize=(6, 3))
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
    seen_nx_false: list[int] = []
    orig_contourf = ax.contourf

    def spy_contourf(*cargs, **ckwargs):
        seen_nx_false.append(np.asarray(cargs[0]).shape[-1])
        return orig_contourf(*cargs, **ckwargs)

    ax.contourf = spy_contourf
    shadow_contourf(
        ax,
        lon_open,
        lat,
        z_open,
        levels=[0.2, 0.5, 0.8],
        transform=ccrs.PlateCarree(),
        cyclic=False,
    )
    assert seen_nx_false == [72]
    plt.close(fig)

    # 3. Regional Cartopy grid stays unwrapped under cyclic="auto"
    lon_reg = np.linspace(70.0, 140.0, 29)
    lat_reg = np.linspace(10.0, 55.0, 19)
    lon2d_r, lat2d_r = np.meshgrid(lon_reg, lat_reg)
    z_reg = _gaussian_blob(lon2d_r, lat2d_r, 105.0, 32.0)
    fig = plt.figure(figsize=(6, 3))
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
    seen_nx_reg: list[int] = []
    orig_contour = ax.contour

    def spy_reg(*cargs, **ckwargs):
        seen_nx_reg.append(np.asarray(cargs[0]).shape[-1])
        return orig_contour(*cargs, **ckwargs)

    ax.contour = spy_reg
    arrow_contour(ax, lon_reg, lat_reg, z_reg, levels=[0.3, 0.6], transform=ccrs.PlateCarree())
    assert seen_nx_reg == [29]
    plt.close(fig)

    # 4. Descending global longitude grid (355..0) wraps to append -5.0 under cyclic="auto"
    lon_desc = lon_open[::-1].copy()
    z_desc = z_open[:, ::-1].copy()
    fig = plt.figure(figsize=(6, 3))
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.Robinson(central_longitude=0))
    ax.set_global()
    seen_x_desc: list[np.ndarray] = []
    orig_contour = ax.contour

    def spy_desc(*cargs, **ckwargs):
        seen_x_desc.append(np.asarray(cargs[0], dtype=float))
        return orig_contour(*cargs, **ckwargs)

    ax.contour = spy_desc
    arrow_contour(ax, lon_desc, lat, z_desc, levels=[0.3, 0.6], transform=ccrs.PlateCarree())
    assert len(seen_x_desc) == 1
    assert seen_x_desc[0].shape == (73,)
    assert seen_x_desc[0][-1] == pytest.approx(-5.0)
    plt.close(fig)

    # 5. Curvilinear 2D grid on Cartopy GeoAxes skips auto-wrapping without error
    x_curv = lon2d_o + 2.0 * np.sin(np.deg2rad(lat2d_o))
    y_curv = lat2d_o + 1.0 * np.cos(np.deg2rad(lon2d_o))
    fig = plt.figure(figsize=(6, 3))
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
    seen_curv_shape: list[tuple[int, ...]] = []
    orig_contour = ax.contour

    def spy_curv(*cargs, **ckwargs):
        seen_curv_shape.append(tuple(np.asarray(cargs[0]).shape))
        return orig_contour(*cargs, **ckwargs)

    ax.contour = spy_curv
    arrow_contour(ax, x_curv, y_curv, z_open, levels=[0.3, 0.6], transform=ccrs.PlateCarree())
    assert seen_curv_shape == [x_curv.shape]
    plt.close(fig)


def test_contour_geoaxes_missing_transform_warning_and_no_cyclic_wrap():
    import warnings

    ccrs = pytest.importorskip("cartopy.crs")
    xr = pytest.importorskip("xarray")

    lon = np.linspace(0.0, 355.0, 72)
    lat = np.linspace(-80.0, 80.0, 33)
    lon2d, lat2d = np.meshgrid(lon, lat)
    z = np.cos(np.deg2rad(lon2d)) * np.cos(np.deg2rad(lat2d))
    z_da = xr.DataArray(
        z,
        dims=("lat", "lon"),
        coords={
            "lon": ("lon", lon, {"standard_name": "longitude", "units": "degrees_east"}),
            "lat": ("lat", lat, {"standard_name": "latitude", "units": "degrees_north"}),
        },
    )
    proj_da = xr.DataArray(
        z,
        dims=("y", "x"),
        coords={
            "x": (
                "x",
                np.linspace(-30.0, 30.0, 72),
                {"standard_name": "projection_x_coordinate", "units": "m"},
            ),
            "y": (
                "y",
                np.linspace(-20.0, 20.0, 33),
                {"standard_name": "projection_y_coordinate", "units": "m"},
            ),
        },
    )

    fig = plt.figure(figsize=(8, 4), dpi=100)
    ax_proj = fig.add_subplot(1, 2, 1, projection=ccrs.Robinson())
    ax_geo = fig.add_subplot(1, 2, 2, projection=ccrs.PlateCarree())
    ax_proj.set_global()
    ax_geo.set_global()
    try:
        # 1. Missing transform on projected GeoAxes warns AND does not append cyclic column
        seen_nx_arrow: list[int] = []
        orig_contour = ax_proj.contour

        def spy_contour(*cargs, **ckwargs):
            seen_nx_arrow.append(np.asarray(cargs[0]).shape[-1])
            return orig_contour(*cargs, **ckwargs)

        ax_proj.contour = spy_contour
        with pytest.warns(UserWarning) as rec_arrow:
            arrow_contour(ax_proj, lon, lat, z, levels=[-0.5, 0.5], arrows=False)
        msg_arrow = str(rec_arrow[0].message)
        assert "arrow_contour()" in msg_arrow
        assert "Robinson" in msg_arrow
        assert "transform=ccrs.PlateCarree()" in msg_arrow
        assert "transform=ax.projection" in msg_arrow
        assert seen_nx_arrow == [72]

        seen_nx_shadow: list[int] = []
        orig_contourf = ax_proj.contourf

        def spy_contourf(*cargs, **ckwargs):
            seen_nx_shadow.append(np.asarray(cargs[0]).shape[-1])
            return orig_contourf(*cargs, **ckwargs)

        ax_proj.contourf = spy_contourf
        with pytest.warns(UserWarning) as rec_shadow:
            shadow_contourf(ax_proj, lon, lat, z, levels=[-0.5, 0.0, 0.5], shadow=False)
        msg_shadow = str(rec_shadow[0].message)
        assert "shadow_contourf()" in msg_shadow
        assert "Robinson" in msg_shadow
        assert "transform=ccrs.PlateCarree()" in msg_shadow
        assert seen_nx_shadow == [72]

        # DataArray shorthand with CF geographic metadata also warns
        with pytest.warns(UserWarning, match=r"arrow_contour\(\).*Robinson"):
            arrow_contour(ax_proj, z_da, [-0.5, 0.5], arrows=False)
        with pytest.warns(UserWarning, match=r"shadow_contourf\(\).*Robinson"):
            shadow_contourf(ax_proj, z_da, [-0.5, 0.0, 0.5], shadow=False)

        # 2. Explicit transform=ccrs.PlateCarree() emits zero warnings AND wraps cyclic seam (72 -> 73)
        seen_nx_arrow.clear()
        seen_nx_shadow.clear()
        with warnings.catch_warnings(record=True) as silent_rec:
            warnings.simplefilter("always", UserWarning)
            arrow_contour(
                ax_proj, lon, lat, z, levels=[-0.5, 0.5], transform=ccrs.PlateCarree(), arrows=False
            )
            shadow_contourf(
                ax_proj, lon, lat, z, levels=[-0.5, 0.0, 0.5], transform=ccrs.PlateCarree(), shadow=False
            )
            assert seen_nx_arrow == [73]
            assert seen_nx_shadow == [73]

            # 3. Silent cases: transform=ax.projection, projected meters, projected CF metadata, PlateCarree axes
            arrow_contour(
                ax_proj, lon, lat, z, levels=[-0.5, 0.5], transform=ax_proj.projection, arrows=False
            )
            shadow_contourf(
                ax_proj, lon, lat, z, levels=[-0.5, 0.0, 0.5], transform=ax_proj.projection, shadow=False
            )
            arrow_contour(
                ax_proj,
                np.linspace(-2.0e6, 2.0e6, 72),
                np.linspace(-1.0e6, 1.0e6, 33),
                z,
                levels=[-0.5, 0.5],
                arrows=False,
            )
            shadow_contourf(
                ax_proj,
                np.linspace(-2.0e6, 2.0e6, 72),
                np.linspace(-1.0e6, 1.0e6, 33),
                z,
                levels=[-0.5, 0.0, 0.5],
                shadow=False,
            )
            arrow_contour(ax_proj, proj_da, [-0.5, 0.5], arrows=False)
            shadow_contourf(ax_proj, proj_da, [-0.5, 0.0, 0.5], shadow=False)
            arrow_contour(ax_geo, lon, lat, z, levels=[-0.5, 0.5], arrows=False)
            shadow_contourf(ax_geo, lon, lat, z, levels=[-0.5, 0.0, 0.5], shadow=False)
        user_warns = [w for w in silent_rec if issubclass(w.category, UserWarning)]
        assert not user_warns, [str(w.message) for w in user_warns]
    finally:
        plt.close(fig)
