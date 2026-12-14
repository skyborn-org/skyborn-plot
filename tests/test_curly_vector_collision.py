"""Tests for optional path-overlap and collision avoidance in curly_vector."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from skybornplot._core import native as _native_helpers
from skybornplot._core.vector_engine import _curly_vector_ncl_impl
from skybornplot.nclcurly_core import filter_non_overlapping_curves
from skybornplot.vector import curly_vector, curly_vector_key


def _segments_intersect_or_close(
    seg_a: np.ndarray, seg_b: np.ndarray, min_dist: float
) -> bool:
    """Exact 2D polyline pair check for test verification."""
    tol_sq = min_dist * min_dist

    def _orient(ax, ay, bx, by, cx, cy):
        return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)

    def _pt_seg_sq(px, py, x0, y0, x1, y1):
        dx = x1 - x0
        dy = y1 - y0
        len_sq = dx * dx + dy * dy
        if len_sq <= 1e-30:
            return (px - x0) ** 2 + (py - y0) ** 2
        t = min(1.0, max(0.0, ((px - x0) * dx + (py - y0) * dy) / len_sq))
        return (px - (x0 + t * dx)) ** 2 + (py - (y0 + t * dy)) ** 2

    for i in range(len(seg_a) - 1):
        ax0, ay0 = seg_a[i]
        ax1, ay1 = seg_a[i + 1]
        ax_min = min(ax0, ax1) - min_dist
        ax_max = max(ax0, ax1) + min_dist
        ay_min = min(ay0, ay1) - min_dist
        ay_max = max(ay0, ay1) + min_dist
        for j in range(len(seg_b) - 1):
            bx0, by0 = seg_b[j]
            bx1, by1 = seg_b[j + 1]
            if (
                ax_max < min(bx0, bx1)
                or max(bx0, bx1) < ax_min
                or ay_max < min(by0, by1)
                or max(by0, by1) < ay_min
            ):
                continue
            o1 = _orient(ax0, ay0, ax1, ay1, bx0, by0)
            o2 = _orient(ax0, ay0, ax1, ay1, bx1, by1)
            o3 = _orient(bx0, by0, bx1, by1, ax0, ay0)
            o4 = _orient(bx0, by0, bx1, by1, ax1, ay1)
            if ((o1 > 0 and o2 < 0) or (o1 < 0 and o2 > 0)) and (
                (o3 > 0 and o4 < 0) or (o3 < 0 and o4 > 0)
            ):
                return True
            d_sq = min(
                _pt_seg_sq(ax0, ay0, bx0, by0, bx1, by1),
                _pt_seg_sq(ax1, ay1, bx0, by0, bx1, by1),
                _pt_seg_sq(bx0, by0, ax0, ay0, ax1, ay1),
                _pt_seg_sq(bx1, by1, ax0, ay0, ax1, ay1),
            )
            if d_sq < tol_sq:
                return True
    return False


def _count_colliding_pairs(
    curves: list[np.ndarray], min_dist: float, *, limit: int | None = None
) -> int:
    bounds = [
        (
            float(np.min(c[:, 0])) - min_dist,
            float(np.max(c[:, 0])) + min_dist,
            float(np.min(c[:, 1])) - min_dist,
            float(np.max(c[:, 1])) + min_dist,
        )
        for c in curves
    ]
    count = 0
    for i in range(len(curves)):
        ax0, ax1, ay0, ay1 = bounds[i]
        for j in range(i + 1, len(curves)):
            bx0, bx1, by0, by1 = bounds[j]
            if ax1 < bx0 or bx1 < ax0 or ay1 < by0 or by1 < ay0:
                continue
            if _segments_intersect_or_close(curves[i], curves[j], min_dist):
                count += 1
                if limit is not None and count >= limit:
                    return count
    return count


def _extract_display_shafts(result, ax) -> list[np.ndarray]:
    segments = result.lines.get_segments()
    # Open arrowheads append 3-vertex V-polylines immediately after each shaft.
    shafts = segments[0::2] if result.arrowstyle == "->" else segments
    bbox = ax.bbox
    width = max(float(bbox.width), 1.0)
    height = max(float(bbox.height), 1.0)
    normalized = []
    for seg in shafts:
        disp = ax.transData.transform(np.asarray(seg, dtype=float))
        norm = np.empty_like(disp)
        norm[:, 0] = (disp[:, 0] - float(bbox.x0)) / width
        norm[:, 1] = (disp[:, 1] - float(bbox.y0)) / height
        normalized.append(norm)
    return normalized


class TestNativeCollisionKernel:
    def test_crossing_x_and_parallel_spacing(self):
        # Crossing X-segments, close parallel, and well-separated parallel
        pts = np.array(
            [
                [10.0, 50.0],
                [90.0, 50.0],
                [50.0, 10.0],
                [50.0, 90.0],
                [10.0, 52.0],
                [90.0, 52.0],
                [10.0, 70.0],
                [90.0, 70.0],
            ],
            dtype=float,
        )
        offsets = np.array([0, 2, 4, 6, 8], dtype=np.intp)
        kept = filter_non_overlapping_curves(pts, offsets, 0.0, 0.0, 100.0, 100.0, 0.05)
        np.testing.assert_array_equal(kept, np.array([0, 3], dtype=np.intp))


class TestCurlyVectorCollisionAvoidance:
    def test_legacy_parity_and_zero_calls_when_disabled(self, monkeypatch):
        x = np.linspace(-10.0, 10.0, 18)
        y = np.linspace(-8.0, 8.0, 14)
        xx, yy = np.meshgrid(x, y, indexing="xy")
        u = np.cos(0.25 * yy) + 0.5
        v = np.sin(0.25 * xx)

        calls = []

        def _fail_if_called(*args, **kwargs):
            calls.append((args, kwargs))
            raise AssertionError("collision filter should not be called when disabled")

        monkeypatch.setattr(
            _native_helpers,
            "_call_native_filter_non_overlapping_curves",
            _fail_if_called,
        )

        fig1, ax1 = plt.subplots(figsize=(6, 4))
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        try:
            res_default = curly_vector(ax1, x, y, u, v, density=1.2)
            res_zero = curly_vector(
                ax2, x, y, u, v, density=1.2, avoid_overlap=True, min_path_distance=0.0
            )
            assert calls == []
            segs_default = res_default.lines.get_segments()
            segs_zero = res_zero.lines.get_segments()
            assert len(segs_default) == len(segs_zero)
            for s1, s2 in zip(segs_default, segs_zero):
                np.testing.assert_allclose(s1, s2, rtol=1e-13, atol=1e-13)
        finally:
            plt.close(fig1)
            plt.close(fig2)

    def test_dense_confluent_jet_and_multi_vortex_reduce_overlap(self):
        x = np.linspace(-12.0, 12.0, 36)
        y = np.linspace(-10.0, 10.0, 30)
        xx, yy = np.meshgrid(x, y, indexing="xy")
        # Confluent jet + twin counter-rotating vortices
        u = 8.0 * np.exp(-0.08 * yy**2) - 2.5 * (yy - 3.0) * np.exp(
            -0.12 * ((xx + 3.0) ** 2 + (yy - 3.0) ** 2)
        )
        v = -1.6 * yy * np.exp(-0.06 * xx**2) + 2.5 * (xx + 3.0) * np.exp(
            -0.12 * ((xx + 3.0) ** 2 + (yy - 3.0) ** 2)
        )

        fig1, ax1 = plt.subplots(figsize=(6, 4))
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        try:
            res_off = curly_vector(
                ax1, x, y, u, v, density=2.2, ref_length=0.14, arrowstyle="->"
            )
            res_on = curly_vector(
                ax2,
                x,
                y,
                u,
                v,
                density=2.2,
                ref_length=0.14,
                arrowstyle="->",
                avoid_overlap=True,
                min_path_distance=0.025,
            )
            shafts_off = _extract_display_shafts(res_off, ax1)
            shafts_on = _extract_display_shafts(res_on, ax2)

            assert len(shafts_on) > 0
            assert len(shafts_on) < len(shafts_off)
            assert _count_colliding_pairs(shafts_off, 0.025, limit=1) > 0
            assert _count_colliding_pairs(shafts_on, 0.025) == 0
        finally:
            plt.close(fig1)
            plt.close(fig2)

    def test_surviving_glyphs_are_not_shortened_and_key_matches(self):
        x = np.linspace(0.0, 10.0, 24)
        y = np.linspace(0.0, 10.0, 24)
        xx, yy = np.meshgrid(x, y, indexing="xy")
        u = 3.0 + 0.5 * np.cos(0.4 * yy)
        v = 1.5 * np.sin(0.5 * xx)

        fig1, ax1 = plt.subplots(figsize=(6, 4))
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        try:
            res_off = curly_vector(
                ax1, x, y, u, v, density=1.5, ref_length=0.12, ref_magnitude=4.0
            )
            res_on = curly_vector(
                ax2,
                x,
                y,
                u,
                v,
                density=1.5,
                ref_length=0.12,
                ref_magnitude=4.0,
                avoid_overlap=True,
            )
            key_off = curly_vector_key(ax1, res_off, U=2.5)
            key_on = curly_vector_key(ax2, res_on, U=2.5)

            assert res_on.glyph_length_axes_fraction(2.5) == pytest.approx(
                res_off.glyph_length_axes_fraction(2.5)
            )
            assert key_on.arrow_length == pytest.approx(key_off.arrow_length)

            shafts_off = [np.asarray(s) for s in res_off.lines.get_segments()[0::2]]
            shafts_on = [np.asarray(s) for s in res_on.lines.get_segments()[0::2]]
            assert 0 < len(shafts_on) <= len(shafts_off)

            # Surviving shafts in `res_on` must match un-shortened shafts in `res_off`.
            for s_on in shafts_on:
                assert any(
                    s_on.shape == s_off.shape and np.allclose(s_on, s_off, atol=1e-12)
                    for s_off in shafts_off
                )
        finally:
            plt.close(fig1)
            plt.close(fig2)

    def test_resize_and_zoom_refresh_preserves_collision_avoidance(self):
        x = np.linspace(-8.0, 8.0, 28)
        y = np.linspace(-8.0, 8.0, 28)
        xx, yy = np.meshgrid(x, y, indexing="xy")
        u = -yy + 2.0
        v = xx - 1.0

        fig, ax = plt.subplots(figsize=(5, 4))
        try:
            res = curly_vector(
                ax,
                x,
                y,
                u,
                v,
                density=1.8,
                ref_length=0.14,
                arrowstyle="-|>",
                color=np.hypot(u, v),
                avoid_overlap=True,
                min_path_distance=0.03,
            )
            fig.canvas.draw()
            shafts_initial = _extract_display_shafts(res, ax)
            assert _count_colliding_pairs(shafts_initial, 0.03) == 0

            # Resize figure and zoom in to trigger _VectorGeometry.refresh()
            fig.set_size_inches(7.5, 5.5, forward=True)
            ax.set_xlim(-5.0, 5.0)
            ax.set_ylim(-5.0, 5.0)
            fig.canvas.draw()

            shafts_after = _extract_display_shafts(res, ax)
            assert len(shafts_after) > 0
            assert _count_colliding_pairs(shafts_after, 0.03) == 0
            assert len(res.arrows[0].get_paths()) == len(shafts_after)
        finally:
            plt.close(fig)

    @pytest.mark.parametrize(
        "bad_value",
        [-0.01, -1e-6, np.nan, np.inf, -np.inf, True, "bad"],
    )
    def test_invalid_min_path_distance_raises_value_error(self, bad_value):
        x = np.linspace(0.0, 4.0, 6)
        y = np.linspace(0.0, 4.0, 6)
        u = np.ones((6, 6))
        v = np.ones((6, 6))

        fig, ax = plt.subplots(figsize=(4, 3))
        try:
            with pytest.raises(ValueError, match="min_path_distance"):
                curly_vector(ax, x, y, u, v, min_path_distance=bad_value)
        finally:
            plt.close(fig)

    def test_non_packed_fallback_path_supports_collision_culling(self):
        x = np.linspace(0.0, 10.0, 12)
        y = np.linspace(0.0, 10.0, 12)
        u = np.ones((12, 12))
        v = np.zeros((12, 12))

        def _fake_build_curve(**kwargs):
            sx, sy = kwargs["start_point"]
            curve = np.array([[sx, sy], [sx + 3.0, sy]], dtype=float)
            disp = kwargs["transform"].transform(curve)
            return curve, disp

        fig, ax = plt.subplots(figsize=(5, 4))
        try:
            ax.set_xlim(0.0, 10.0)
            ax.set_ylim(0.0, 10.0)
            fig.canvas.draw()

            start_points = np.array([[2.0, 5.0], [2.0, 5.05], [2.0, 8.0]], dtype=float)
            res = _curly_vector_ncl_impl(
                axes=ax,
                x=x,
                y=y,
                u=u,
                v=v,
                start_points=start_points,
                avoid_overlap=True,
                min_path_distance=0.05,
                prepare_ncl_display_sampler_fn=lambda g, t: None,
                prepare_ncl_native_trace_context_fn=lambda **kw: None,
                select_ncl_centers_fn=lambda **kw: [
                    (pt, 1.0) for pt in start_points
                ],
                build_ncl_curve_fn=_fake_build_curve,
                build_open_arrow_segments_batch_fn=lambda **kw: (
                    np.empty((0, 3, 2)),
                    np.empty(0, dtype=int),
                ),
                result_cls=__import__(
                    "skybornplot._core.result", fromlist=["CurlyVectorPlotSet"]
                ).CurlyVectorPlotSet,
            )
            # First and third remain; second (~0.005 viewport apart) is culled.
            assert len(res.lines.get_segments()) == 2
        finally:
            plt.close(fig)

    def test_auto_clearance_formula_and_dataset_forwarding(self, monkeypatch):
        xr = pytest.importorskip("xarray")
        x = np.linspace(0.0, 10.0, 16)
        y = np.linspace(0.0, 10.0, 16)
        xx, yy = np.meshgrid(x, y, indexing="xy")
        ds = xr.Dataset(
            {
                "u": (("y", "x"), np.cos(0.3 * yy) + 1.0),
                "v": (("y", "x"), np.sin(0.3 * xx)),
            },
            coords={"x": x, "y": y},
        )

        captured = []
        orig = _native_helpers._call_native_filter_non_overlapping_curves

        def _spy(*args, **kwargs):
            captured.append(kwargs.get("min_clearance_frac"))
            return orig(*args, **kwargs)

        monkeypatch.setattr(
            _native_helpers,
            "_call_native_filter_non_overlapping_curves",
            _spy,
        )

        fig, ax = plt.subplots(figsize=(5, 4))
        try:
            res = curly_vector(
                ds,
                x="x",
                y="y",
                u="u",
                v="v",
                ax=ax,
                density=1.0,
                avoid_overlap=True,
            )
            # density=1.0 -> spacing_frac = 0.03 -> 0.5 * 0.03 = 0.015
            assert len(captured) == 1
            assert captured[0] == pytest.approx(0.015)
            assert len(res.lines.get_segments()) > 0
        finally:
            plt.close(fig)

    def test_avoid_overlap_with_color_along_curve_on_cartopy_projection(self):
        ccrs = pytest.importorskip("cartopy.crs")

        lon = np.linspace(-30.0, 30.0, 24)
        lat = np.linspace(20.0, 65.0, 18)
        xx, yy = np.meshgrid(lon, lat, indexing="xy")
        u = 8.0 + 3.0 * np.cos(np.deg2rad(yy) * 3.0)
        v = 4.0 * np.sin(np.deg2rad(xx) * 2.0)
        temp = 20.0 - 0.3 * yy + 0.1 * xx

        fig = plt.figure(figsize=(6, 4.5))
        ax = fig.add_subplot(1, 1, 1, projection=ccrs.LambertConformal())
        try:
            ax.set_extent([-25.0, 25.0, 25.0, 60.0], crs=ccrs.PlateCarree())
            fig.canvas.draw()
            res = curly_vector(
                ax,
                lon,
                lat,
                u,
                v,
                transform=ccrs.PlateCarree(),
                density=2.2,
                color=temp,
                color_along_curve=True,
                avoid_overlap=True,
                min_path_distance=0.025,
            )
            arr = res.lines.get_array()
            segs = res.lines.get_segments()
            assert len(segs) > 0
            assert arr is not None
            assert len(arr) == len(segs)
            assert np.all(np.isfinite(arr))
        finally:
            plt.close(fig)
