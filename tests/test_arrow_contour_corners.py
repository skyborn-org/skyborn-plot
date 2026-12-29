"""Tests for contour arrow corner handling, incoming tangent parity, and short loops."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from skybornplot._core.contour_arrows import (
    _INCOMING_TANGENT_PROBE_FRACTION,
    _build_arrow_segments_python,
    _build_arrow_triangles_python,
    _incoming_arrow_tangent,
    _segment_total_length,
)
from skybornplot._core.contour_arrows_core import (
    build_filled_arrow_triangles,
    build_line_arrow_segments,
    select_arrow_end_distances,
)
from skybornplot._plot_rs.contour_arrows import build_contour_arrows_batch
from skybornplot.contour import arrow_contour, arrow_contour_clabel
from skybornplot.contour_core import build_arrow_segments, build_swept_arrow_segments
from tests._reference_oracles import _build_arrow_segments_swept_python

_MRE_DIAMOND = np.array(
    [
        [225.95, 332.40],
        [226.66, 331.89],
        [228.71, 327.28],
        [225.95, 323.05],
        [223.67, 327.28],
        [225.31, 331.89],
        [225.95, 332.40],
    ],
    dtype=np.float64,
)


def _cross2d(a: np.ndarray, b: np.ndarray) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def _vertex_arc_lengths(vertices: np.ndarray) -> np.ndarray:
    deltas = np.diff(vertices, axis=0)
    lengths = np.hypot(deltas[:, 0], deltas[:, 1])
    return np.concatenate(([0.0], np.cumsum(lengths)))


def _incoming_edge_direction(vertices: np.ndarray, point: np.ndarray) -> np.ndarray:
    """Return the unit direction of the polyline edge closest to ``point``."""
    best_dist = np.inf
    best_dir = None
    for i in range(len(vertices) - 1):
        p0 = vertices[i]
        p1 = vertices[i + 1]
        edge = p1 - p0
        edge_len_sq = float(edge[0] * edge[0] + edge[1] * edge[1])
        if edge_len_sq <= 0.0:
            continue
        t = float(np.clip(np.dot(point - p0, edge) / edge_len_sq, 0.0, 1.0))
        proj = p0 + t * edge
        dist = float(np.hypot(point[0] - proj[0], point[1] - proj[1]))
        if dist < best_dist - 1e-12:
            best_dist = dist
            best_dir = edge / np.sqrt(edge_len_sq)
    assert best_dir is not None
    return best_dir


def _assert_swept_barbs_symmetric(
    vertices: np.ndarray,
    heads: np.ndarray,
    arrow_angle: float,
    angle_tol_deg: float = 1.0,
) -> None:
    """Assert swept arrowhead barb pairs sit symmetrically about the incoming edge."""
    heads_arr = np.asarray(heads, dtype=np.float64)
    assert heads_arr.ndim == 3 and heads_arr.shape[1:] == (2, 2)
    assert heads_arr.shape[0] >= 2 and heads_arr.shape[0] % 2 == 0

    for idx in range(0, heads_arr.shape[0], 2):
        tip_l, end_l = heads_arr[idx]
        tip_r, end_r = heads_arr[idx + 1]
        np.testing.assert_allclose(tip_l, tip_r, rtol=1e-13, atol=1e-13)

        incoming = _incoming_edge_direction(vertices, tip_l)
        back = -incoming
        barb_l = end_l - tip_l
        barb_r = end_r - tip_r

        cross_l = _cross2d(incoming, barb_l)
        cross_r = _cross2d(incoming, barb_r)
        assert cross_l * cross_r < 0.0

        for barb in (barb_l, barb_r):
            norm = float(np.hypot(barb[0], barb[1]))
            assert norm > 0.0
            cos_ang = float(np.clip(np.dot(back, barb) / norm, -1.0, 1.0))
            angle_deg = float(np.degrees(np.arccos(cos_ang)))
            assert abs(angle_deg - arrow_angle) <= angle_tol_deg


def _expected_line_v_head(
    vertices: np.ndarray,
    end_distance: float,
    start: np.ndarray,
    end: np.ndarray,
    arrow_length: float,
    arrow_size: float,
) -> np.ndarray:
    vector = end - start
    vector_length = float(np.hypot(vector[0], vector[1]))
    tangent = _incoming_arrow_tangent(
        vertices,
        end_distance,
        end,
        arrow_length * _INCOMING_TANGENT_PROBE_FRACTION,
    )
    if tangent is None:
        tangent = vector / vector_length
    normal = np.array([-tangent[1], tangent[0]], dtype=np.float64)
    width = vector_length * arrow_size
    return np.array(
        [
            [end, start + normal * width * 0.5],
            [end, start - normal * width * 0.5],
        ],
        dtype=np.float64,
    )


def test_mre_diamond_rust_python_parity_and_barb_symmetry():
    """Verify Rust == Python parity and symmetric swept barbs on the 6-edge diamond."""
    total_length = _segment_total_length(_MRE_DIAMOND)
    arrow_count = 1
    arrow_length = min(4.0, total_length * 0.25)
    arrow_size = 0.45
    arrow_angle = 22.5
    offsets = np.array([0, len(_MRE_DIAMOND)], dtype=np.intp)
    lengths = np.array([arrow_length], dtype=np.float64)

    # Swept style: batch vs single vs Python fallback
    py_swept_heads, py_swept_meta = _build_arrow_segments_swept_python(
        _MRE_DIAMOND, total_length, arrow_count, arrow_length, arrow_size, arrow_angle
    )
    rs_swept_heads, rs_swept_meta = build_swept_arrow_segments(
        _MRE_DIAMOND, total_length, arrow_count, arrow_length, arrow_size, arrow_angle
    )
    batch_swept_heads, _, batch_swept_meta, _ = build_contour_arrows_batch(
        _MRE_DIAMOND,
        offsets,
        "swept",
        arrow_count,
        lengths,
        arrow_size,
        arrow_angle,
        None,
    )
    np.testing.assert_allclose(rs_swept_heads, py_swept_heads, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(rs_swept_meta, py_swept_meta, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(
        batch_swept_heads, py_swept_heads, rtol=1e-13, atol=1e-13
    )
    np.testing.assert_allclose(batch_swept_meta, py_swept_meta, rtol=1e-13, atol=1e-13)
    _assert_swept_barbs_symmetric(_MRE_DIAMOND, rs_swept_heads, arrow_angle)

    # Line style: batch vs single vs Python fallback
    py_line_heads, py_line_meta = _build_arrow_segments_python(
        _MRE_DIAMOND, total_length, arrow_count, arrow_length, arrow_size
    )
    rs_line_heads, rs_line_meta = build_line_arrow_segments(
        _MRE_DIAMOND, total_length, arrow_count, arrow_length, arrow_size
    )
    batch_line_heads, _, batch_line_meta, _ = build_contour_arrows_batch(
        _MRE_DIAMOND,
        offsets,
        "line",
        arrow_count,
        lengths,
        arrow_size,
        arrow_angle,
        None,
    )
    np.testing.assert_allclose(rs_line_heads, py_line_heads, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(rs_line_meta, py_line_meta, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(batch_line_heads, py_line_heads, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(batch_line_meta, py_line_meta, rtol=1e-13, atol=1e-13)

    # Filled style: batch vs single vs Python fallback
    py_filled_heads, py_filled_meta = _build_arrow_triangles_python(
        _MRE_DIAMOND, total_length, arrow_count, arrow_length, arrow_size
    )
    py_filled_heads = np.asarray(py_filled_heads, dtype=np.float64)
    rs_filled_heads, rs_filled_meta = build_filled_arrow_triangles(
        _MRE_DIAMOND, total_length, arrow_count, arrow_length, arrow_size
    )
    batch_filled_heads, _, batch_filled_meta, _ = build_contour_arrows_batch(
        _MRE_DIAMOND,
        offsets,
        "filled",
        arrow_count,
        lengths,
        arrow_size,
        arrow_angle,
        None,
    )
    np.testing.assert_allclose(rs_filled_heads, py_filled_heads, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(rs_filled_meta, py_filled_meta, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(
        batch_filled_heads, py_filled_heads, rtol=1e-13, atol=1e-13
    )
    np.testing.assert_allclose(
        batch_filled_meta, py_filled_meta, rtol=1e-13, atol=1e-13
    )

    # Legacy contour_core.build_arrow_segments uses midpoint for arrow_count=1
    legacy_heads, legacy_meta = build_arrow_segments(
        _MRE_DIAMOND, arrow_count, arrow_length, arrow_size
    )
    assert legacy_heads.shape == (2, 2, 2)
    assert legacy_meta.shape == (1, 2, 2)
    expected_legacy = _expected_line_v_head(
        _MRE_DIAMOND,
        total_length * 0.5,
        legacy_meta[0, 0],
        legacy_meta[0, 1],
        arrow_length,
        arrow_size,
    )
    np.testing.assert_allclose(legacy_heads, expected_legacy, rtol=1e-13, atol=1e-13)
    incoming_mid = _incoming_edge_direction(_MRE_DIAMOND, legacy_meta[0, 1])
    assert (
        _cross2d(incoming_mid, legacy_heads[0, 1] - legacy_heads[0, 0])
        * _cross2d(incoming_mid, legacy_heads[1, 1] - legacy_heads[1, 0])
        < 0.0
    )


@pytest.mark.parametrize(
    "polygon",
    [
        np.array(
            [[0.0, 0.0], [40.0, 0.0], [40.0, 40.0], [0.0, 40.0], [0.0, 0.0]],
            dtype=np.float64,
        ),
        np.array(
            [[20.0, 0.0], [40.0, 20.0], [20.0, 40.0], [0.0, 20.0], [20.0, 0.0]],
            dtype=np.float64,
        ),
    ],
    ids=["square_40x40", "diamond_40x40"],
)
@pytest.mark.parametrize("arrow_count", [1, 2, 4, 8])
def test_coarse_polygon_avoids_vertex_corners(polygon: np.ndarray, arrow_count: int):
    """Ensure arrow tips stay away from corners by at least 0.25 * arrow_length."""
    arrow_length = 4.0
    total_length = _segment_total_length(polygon)
    vertex_dists = _vertex_arc_lengths(polygon)

    selected = select_arrow_end_distances(
        polygon, total_length, arrow_count, arrow_length, None
    )
    assert len(selected) == arrow_count

    min_clearance = 0.25 * arrow_length
    for dist in selected:
        nearest_vertex_gap = float(np.min(np.abs(vertex_dists - float(dist))))
        assert nearest_vertex_gap >= min_clearance - 1e-9


def _coarse_gaussian_grid():
    x = np.linspace(-3.0, 3.0, 15)
    y = np.linspace(-3.0, 3.0, 15)
    xx, yy = np.meshgrid(x, y)
    z = 3.04 * np.exp(-(xx**2 + yy**2) / 3.0)
    return x, y, z, [1.0, 2.0, 3.0]


def test_arrow_contour_tiny_closed_extremum_loop():
    """Verify short-loop skipping, override behavior, and clabel compatibility."""
    x, y, z, levels = _coarse_gaussian_grid()

    # Default arrow_min_path_length=None skips arrowheads on level=3.0 only.
    fig, ax = plt.subplots(figsize=(3.0, 3.0), dpi=100)
    try:
        cs = arrow_contour(x, y, z, levels=levels, ax=ax)
        by_level = {
            round(float(a._skyborn_contour_level), 6): a
            for a in cs._skyborn_arrow_contour_artists
        }
        assert set(by_level) == {1.0, 2.0, 3.0}
        assert by_level[3.0]._skyborn_contour_path_count == 1
        assert len(by_level[3.0].get_segments()) == 1
        assert len(by_level[3.0]._skyborn_contour_arrow_segments) == 0
        assert len(by_level[1.0]._skyborn_contour_arrow_segments) >= 1
        assert len(by_level[2.0]._skyborn_contour_arrow_segments) >= 1

        labels = arrow_contour_clabel(cs)
        assert isinstance(labels, list)
    finally:
        plt.close(fig)

    # arrow_min_path_length=0.0 forces arrowheads onto the tiny level=3.0 loop,
    # and its swept barbs must stay symmetric on opposite sides of the edge.
    fig, ax = plt.subplots(figsize=(3.0, 3.0), dpi=100)
    try:
        cs_zero = arrow_contour(
            x, y, z, levels=levels, ax=ax, arrow_min_path_length=0.0
        )
        artist_3 = next(
            a
            for a in cs_zero._skyborn_arrow_contour_artists
            if np.isclose(a._skyborn_contour_level, 3.0)
        )
        assert artist_3._skyborn_contour_path_count == 1
        assert len(artist_3._skyborn_contour_arrow_segments) == 1
        segs = artist_3.get_segments()
        assert len(segs) == 3

        main_disp = ax.transData.transform(segs[0])
        head_disp = np.asarray(
            [ax.transData.transform(seg) for seg in segs[1:]], dtype=np.float64
        )
        _assert_swept_barbs_symmetric(main_disp, head_disp, arrow_angle=22.5)
    finally:
        plt.close(fig)

    # Large arrow_min_path_length keeps every contour line drawn with 0 arrows.
    fig, ax = plt.subplots(figsize=(3.0, 3.0), dpi=100)
    try:
        cs_high = arrow_contour(
            x, y, z, levels=levels, ax=ax, arrow_min_path_length=500.0
        )
        assert len(cs_high._skyborn_arrow_contour_artists) == 3
        for artist in cs_high._skyborn_arrow_contour_artists:
            assert artist._skyborn_contour_path_count == 1
            assert len(artist.get_segments()) == 1
            assert len(artist._skyborn_contour_arrow_segments) == 0
    finally:
        plt.close(fig)


@pytest.mark.parametrize("bad_value", [-1.0, float("nan"), float("inf"), float("-inf")])
def test_arrow_min_path_length_validation(bad_value: float):
    """Reject negative and non-finite arrow_min_path_length values."""
    x, y, z, levels = _coarse_gaussian_grid()
    fig, ax = plt.subplots(figsize=(3.0, 3.0), dpi=100)
    try:
        with pytest.raises(ValueError, match="non-negative"):
            arrow_contour(
                x, y, z, levels=levels, ax=ax, arrow_min_path_length=bad_value
            )
    finally:
        plt.close(fig)
