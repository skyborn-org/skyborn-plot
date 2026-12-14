"""Tests for per-segment continuous scalar coloring along curly_vector paths."""

from __future__ import annotations

from unittest.mock import Mock

import matplotlib
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.collections import PolyCollection

from skybornplot import curly_vector
from skybornplot._artists.vector_artists import (
    _assemble_colored_open_head_segments,
    _expand_curves_to_colored_segments,
)
from skybornplot._core.result import CurlyVectorPlotSet
from skybornplot._core.vector_engine import _curly_vector_ncl_impl

matplotlib.use("Agg")


def _make_curved_vortex_field(nx: int = 25, ny: int = 25):
    x = np.linspace(-4.0, 4.0, nx)
    y = np.linspace(-4.0, 4.0, ny)
    xx, yy = np.meshgrid(x, y, indexing="xy")
    u = -yy
    v = xx
    scalar = xx + 0.5 * yy
    return x, y, u, v, scalar


class TestExpandCurvesToColoredSegments:
    def test_segment_scalars_tip_scalars_and_linewidth_expansion(self):
        shaft_points = np.array(
            [
                [0.0, 0.0],
                [1.0, 0.0],
                [2.0, 0.0],
                [0.0, 2.0],
                [0.5, 2.5],
                [1.0, 3.0],
                [1.5, 3.5],
            ],
            dtype=float,
        )
        curve_offsets = np.array([0, 3, 7], dtype=np.intp)
        vertex_scalars = np.array([1.0, 3.0, 5.0, 10.0, np.nan, np.inf, 14.0])
        glyph_linewidths = np.array([1.2, 2.4], dtype=float)

        shaft_segments, seg_scalars, tip_scalars, seg_linewidths = (
            _expand_curves_to_colored_segments(
                shaft_points=shaft_points,
                curve_offsets=curve_offsets,
                vertex_scalars=vertex_scalars,
                color_default=-99.0,
                glyph_linewidths=glyph_linewidths,
            )
        )

        assert shaft_segments.shape == (5, 2, 2)
        assert shaft_segments.flags["C_CONTIGUOUS"]
        np.testing.assert_allclose(
            shaft_segments[0],
            [[0.0, 0.0], [1.0, 0.0]],
        )
        np.testing.assert_allclose(
            shaft_segments[2],
            [[0.0, 2.0], [0.5, 2.5]],
        )
        # Segment scalars: mean of finite endpoints, single finite endpoint, or default
        np.testing.assert_allclose(
            seg_scalars,
            [2.0, 4.0, 10.0, -99.0, 14.0],
        )
        np.testing.assert_allclose(tip_scalars, [5.0, 14.0])
        np.testing.assert_allclose(
            seg_linewidths,
            [1.2, 1.2, 2.4, 2.4, 2.4],
        )

    def test_tip_scalar_falls_back_to_last_finite_or_default(self):
        shaft_points = np.array(
            [
                [0.0, 0.0],
                [1.0, 0.0],
                [2.0, 0.0],
                [3.0, 0.0],
                [4.0, 0.0],
            ],
            dtype=float,
        )
        curve_offsets = np.array([0, 3, 5], dtype=np.intp)
        vertex_scalars = np.array([2.0, 6.0, np.nan, np.nan, np.nan])

        _, seg_scalars, tip_scalars, seg_linewidths = (
            _expand_curves_to_colored_segments(
                shaft_points=shaft_points,
                curve_offsets=curve_offsets,
                vertex_scalars=vertex_scalars,
                color_default=-5.0,
                glyph_linewidths=None,
            )
        )

        np.testing.assert_allclose(seg_scalars, [4.0, 6.0, -5.0])
        np.testing.assert_allclose(tip_scalars, [6.0, -5.0])
        assert seg_linewidths is None

    def test_empty_input_returns_typed_empty_buffers(self):
        segs, seg_sc, tip_sc, seg_lw = _expand_curves_to_colored_segments(
            shaft_points=np.empty((0, 2), dtype=float),
            curve_offsets=np.zeros(1, dtype=np.intp),
            vertex_scalars=np.empty(0, dtype=float),
            color_default=0.0,
            glyph_linewidths=np.empty(0, dtype=float),
        )
        assert segs.shape == (0, 2, 2)
        assert seg_sc.shape == (0,)
        assert tip_sc.shape == (0,)
        assert seg_lw.shape == (0,)

    def test_assemble_colored_open_head_segments_checks_source_shape(self):
        with pytest.raises(ValueError, match="source_positions must match"):
            _assemble_colored_open_head_segments(
                shaft_segments=np.zeros((2, 2, 2), dtype=float),
                seg_scalars=np.zeros(2, dtype=float),
                seg_linewidths=None,
                tip_scalars=np.zeros(1, dtype=float),
                glyph_linewidths=None,
                head_segments=np.zeros((1, 3, 2), dtype=float),
                source_positions=np.array([0, 1], dtype=np.intp),
                use_linewidth_field=False,
            )


class TestCurlyVectorContinuousColor:
    def test_default_color_along_curve_false_exact_parity(self):
        x, y, u, v, scalar = _make_curved_vortex_field()
        fig1, ax1 = plt.subplots(figsize=(5, 4))
        fig2, ax2 = plt.subplots(figsize=(5, 4))
        try:
            res_default = curly_vector(ax1, x, y, u, v, color=scalar, density=0.8)
            res_false = curly_vector(
                ax2, x, y, u, v, color=scalar, density=0.8, color_along_curve=False
            )

            segs_default = res_default.lines.get_segments()
            segs_false = res_false.lines.get_segments()
            assert len(segs_default) == len(segs_false)
            for s1, s2 in zip(segs_default, segs_false, strict=True):
                np.testing.assert_array_equal(s1, s2)
            np.testing.assert_array_equal(
                res_default.lines.get_array(), res_false.lines.get_array()
            )
            np.testing.assert_array_equal(
                res_default.lines.get_linewidth(), res_false.lines.get_linewidth()
            )
        finally:
            plt.close(fig1)
            plt.close(fig2)

    def test_smooth_scalar_variation_matches_local_gradient_open_heads(self):
        x, y, u, v, scalar = _make_curved_vortex_field()
        start_points = np.array([[2.0, 0.0], [0.0, 2.0]], dtype=float)
        fig, ax = plt.subplots(figsize=(6, 6))
        try:
            res = curly_vector(
                ax,
                x,
                y,
                u,
                v,
                c=scalar,
                start_points=start_points,
                ref_length=0.25,
                arrowstyle="->",
                color_along_curve=True,
                cmap="viridis",
            )
            assert res.arrows == ()
            assert res.lines.get_joinstyle() == "round"
            assert res.lines.get_capstyle() == "butt"

            segments = res.lines.get_segments()
            scalars = np.asarray(res.lines.get_array(), dtype=float)
            assert len(segments) == len(scalars)

            shaft_segs = [seg for seg in segments if len(seg) == 2]
            head_segs = [seg for seg in segments if len(seg) == 3]
            assert len(head_segs) == 2
            assert len(shaft_segs) > 4

            # Verify segment scalars strictly match the linear scalar field x + 0.5*y
            shaft_arr = np.asarray(shaft_segs, dtype=float)
            expected_shaft = (
                0.5 * (shaft_arr[:, 0, 0] + shaft_arr[:, 1, 0])
                + 0.25 * (shaft_arr[:, 0, 1] + shaft_arr[:, 1, 1])
            )
            np.testing.assert_allclose(
                scalars[: len(shaft_segs)], expected_shaft, atol=1e-10
            )
            # Each glyph's segments vary smoothly along the curve
            assert np.ptp(scalars[: len(shaft_segs)]) > 0.5

            # Open 3-vertex V-polylines have apex at index 1 and scalar matching tip
            head_arr = np.asarray(head_segs, dtype=float)
            expected_tips = head_arr[:, 1, 0] + 0.5 * head_arr[:, 1, 1]
            np.testing.assert_allclose(
                scalars[len(shaft_segs) :], expected_tips, atol=1e-10
            )
        finally:
            plt.close(fig)

    def test_filled_arrowheads_tip_matched_and_explicit_colors(self):
        x, y, u, v, scalar = _make_curved_vortex_field()
        start_points = np.array([[2.0, 0.0], [-2.0, 0.0]], dtype=float)
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        try:
            # Default tip-colored face and edge
            res_auto = curly_vector(
                axes[0],
                x,
                y,
                u,
                v,
                color=scalar,
                start_points=start_points,
                ref_length=0.25,
                arrowstyle="-|>",
                color_along_curve=True,
                cmap="plasma",
            )
            assert len(res_auto.arrows) == 1
            heads = res_auto.arrows[0]
            assert isinstance(heads, PolyCollection)
            segs = res_auto.lines.get_segments()
            assert all(len(seg) == 2 for seg in segs)
            verts = np.asarray([path.vertices[:3] for path in heads.get_paths()])
            tip_points = verts[:, 0, :]
            expected_tips = tip_points[:, 0] + 0.5 * tip_points[:, 1]
            expected_rgba = res_auto.lines.cmap(res_auto.lines.norm(expected_tips))
            np.testing.assert_allclose(heads.get_facecolor(), expected_rgba, atol=1e-6)
            np.testing.assert_allclose(heads.get_edgecolor(), expected_rgba, atol=1e-6)

            # Explicit facecolor and edgecolor="face"
            res_face_edge = curly_vector(
                axes[1],
                x,
                y,
                u,
                v,
                color=scalar,
                start_points=start_points,
                ref_length=0.25,
                arrowstyle="-|>",
                facecolor="gold",
                edgecolor="face",
                color_along_curve=True,
            )
            heads_fe = res_face_edge.arrows[0]
            expected_gold = mcolors.to_rgba("gold")
            np.testing.assert_allclose(
                heads_fe.get_facecolor()[0], expected_gold, atol=1e-6
            )
            np.testing.assert_allclose(
                heads_fe.get_edgecolor()[0], expected_gold, atol=1e-6
            )

            # Explicit edgecolor overriding automatic tip color
            res_edge = curly_vector(
                axes[2],
                x,
                y,
                u,
                v,
                color=scalar,
                start_points=start_points,
                ref_length=0.25,
                arrowstyle="-|>",
                edgecolor="navy",
                color_along_curve=True,
            )
            heads_e = res_edge.arrows[0]
            expected_navy = mcolors.to_rgba("navy")
            np.testing.assert_allclose(
                heads_e.get_edgecolor()[0], expected_navy, atol=1e-6
            )
            np.testing.assert_allclose(
                heads_e.get_facecolor(),
                res_edge.lines.cmap(res_edge.lines.norm(expected_tips)),
                atol=1e-6,
            )
        finally:
            plt.close(fig)

    @pytest.mark.parametrize(
        "norm_factory",
        [
            lambda: mcolors.BoundaryNorm([-6.0, -2.0, 0.0, 2.0, 6.0], ncolors=256),
            lambda: mcolors.TwoSlopeNorm(vmin=-6.0, vcenter=0.0, vmax=6.0),
        ],
    )
    def test_norms_vmin_vmax_and_alpha_applied(self, norm_factory):
        x, y, u, v, scalar = _make_curved_vortex_field()
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 4))
        try:
            norm = norm_factory()
            res_norm = curly_vector(
                ax1,
                x,
                y,
                u,
                v,
                color=scalar,
                norm=norm,
                cmap="coolwarm",
                alpha=0.55,
                arrowstyle="-|>",
                density=0.7,
                color_along_curve=True,
            )
            assert res_norm.lines.norm is norm
            assert res_norm.lines.get_alpha() == pytest.approx(0.55)
            assert res_norm.arrows[0].get_alpha() == pytest.approx(0.55)
            assert np.allclose(
                res_norm.arrows[0].get_facecolor()[:, 3], 0.55, atol=1e-6
            )

            res_bounds = curly_vector(
                ax2,
                x,
                y,
                u,
                v,
                color=scalar,
                vmin=-2.0,
                vmax=2.0,
                cmap="viridis",
                arrowstyle="->",
                density=0.7,
                color_along_curve=True,
            )
            assert res_bounds.lines.norm.vmin == pytest.approx(-2.0)
            assert res_bounds.lines.norm.vmax == pytest.approx(2.0)
        finally:
            plt.close(fig)

    def test_scalar_and_2d_linewidth_field_with_continuous_color(self):
        x, y, u, v, scalar = _make_curved_vortex_field()
        lw_field = 1.0 + 0.5 * (y[:, None] - y[0]) * np.ones((1, len(x)))
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        try:
            res_scalar_lw = curly_vector(
                axes[0],
                x,
                y,
                u,
                v,
                color=scalar,
                linewidth=2.25,
                arrowstyle="->",
                density=0.7,
                color_along_curve=True,
            )
            np.testing.assert_allclose(res_scalar_lw.lines.get_linewidth(), [2.25])

            res_open_2d = curly_vector(
                axes[1],
                x,
                y,
                u,
                v,
                color=scalar,
                linewidth=lw_field,
                arrowstyle="->",
                density=0.7,
                color_along_curve=True,
            )
            widths_open = np.asarray(res_open_2d.lines.get_linewidth(), dtype=float)
            assert len(widths_open) == len(res_open_2d.lines.get_segments())
            assert np.ptp(widths_open) > 0.5

            res_filled_2d = curly_vector(
                axes[2],
                x,
                y,
                u,
                v,
                color=scalar,
                linewidth=lw_field,
                arrowstyle="-|>",
                density=0.7,
                color_along_curve=True,
            )
            widths_filled = np.asarray(res_filled_2d.lines.get_linewidth(), dtype=float)
            assert len(widths_filled) == len(res_filled_2d.lines.get_segments())
            head_lws = np.asarray(res_filled_2d.arrows[0].get_linewidth(), dtype=float)
            assert len(head_lws) == len(res_filled_2d.arrows[0].get_paths())
            assert np.all(head_lws >= 0.5)
        finally:
            plt.close(fig)

    def test_uniform_color_noop_for_string_and_constant_field(self):
        x, y, u, v, _ = _make_curved_vortex_field()
        const_field = np.full_like(u, 3.25)
        fig1, ax1 = plt.subplots(figsize=(5, 4))
        fig2, ax2 = plt.subplots(figsize=(5, 4))
        fig3, ax3 = plt.subplots(figsize=(5, 4))
        try:
            res_str_off = curly_vector(ax1, x, y, u, v, color="crimson", density=0.7)
            res_str_on = curly_vector(
                ax2, x, y, u, v, color="crimson", density=0.7, color_along_curve=True
            )
            assert len(res_str_off.lines.get_segments()) == len(
                res_str_on.lines.get_segments()
            )
            for s1, s2 in zip(
                res_str_off.lines.get_segments(),
                res_str_on.lines.get_segments(),
                strict=True,
            ):
                np.testing.assert_array_equal(s1, s2)
            assert res_str_on.lines.get_array() is None

            res_const = curly_vector(
                ax3,
                x,
                y,
                u,
                v,
                color=const_field,
                density=0.7,
                arrowstyle="-|>",
                color_along_curve=True,
            )
            np.testing.assert_allclose(res_const.lines.get_array(), 3.25)
            expected_rgba = res_const.lines.cmap(res_const.lines.norm(3.25))
            np.testing.assert_allclose(
                res_const.arrows[0].get_facecolor(),
                np.broadcast_to(
                    expected_rgba, res_const.arrows[0].get_facecolor().shape
                ),
                atol=1e-6,
            )
        finally:
            plt.close(fig1)
            plt.close(fig2)
            plt.close(fig3)

    def test_cartopy_projection_samples_source_grid_coordinates(self):
        ccrs = pytest.importorskip("cartopy.crs")
        lon = np.linspace(-60.0, 60.0, 25)
        lat = np.linspace(-30.0, 60.0, 19)
        lon2d, lat2d = np.meshgrid(lon, lat, indexing="xy")
        u = np.full_like(lon2d, 10.0)
        v = np.full_like(lat2d, 5.0)
        # Scalar field is bounded strictly in [-30, 60] (latitude), unlike meters (~1e6)
        scalar = lat2d.copy()

        fig = plt.figure(figsize=(8, 4))
        ax1 = fig.add_subplot(1, 2, 1, projection=ccrs.Robinson())
        ax2 = fig.add_subplot(1, 2, 2, projection=ccrs.Robinson())
        try:
            for ax in (ax1, ax2):
                ax.set_extent([-60, 60, -30, 60], crs=ccrs.PlateCarree())
            res_open = curly_vector(
                ax1,
                lon,
                lat,
                u,
                v,
                color=scalar,
                transform=ccrs.PlateCarree(),
                density=0.6,
                arrowstyle="->",
                color_along_curve=True,
            )
            res_filled = curly_vector(
                ax2,
                lon,
                lat,
                u,
                v,
                color=scalar,
                transform=ccrs.PlateCarree(),
                density=0.6,
                arrowstyle="-|>",
                color_along_curve=True,
            )
            for res in (res_open, res_filled):
                arr = np.asarray(res.lines.get_array(), dtype=float)
                assert arr.size > 0
                assert np.all((arr >= -30.0 - 1e-6) & (arr <= 60.0 + 1e-6))
                assert np.ptp(arr) > 1.0
        finally:
            plt.close(fig)

    def test_vector_geometry_refresh_preserves_continuous_coloring(self):
        x, y, u, v, scalar = _make_curved_vortex_field()
        fig, (ax_open, ax_filled) = plt.subplots(1, 2, figsize=(8, 4))
        try:
            res_open = curly_vector(
                ax_open,
                x,
                y,
                u,
                v,
                color=scalar,
                linewidth=1.0 + 0.2 * np.abs(scalar),
                density=0.8,
                arrowstyle="->",
                color_along_curve=True,
            )
            res_filled = curly_vector(
                ax_filled,
                x,
                y,
                u,
                v,
                color=scalar,
                linewidth=1.0 + 0.2 * np.abs(scalar),
                density=0.8,
                arrowstyle="-|>",
                color_along_curve=True,
            )

            for ax, res in ((ax_open, res_open), (ax_filled, res_filled)):
                ax.set_xlim(-2.0, 2.0)
                ax.set_ylim(-2.0, 2.0)
                fig.canvas.draw()
                segs = res.lines.get_segments()
                arr = np.asarray(res.lines.get_array(), dtype=float)
                assert len(segs) == len(arr)
                assert arr.size > 0
                # Rebuilt segments remain 2-point shaft segments (+ 3-point open heads)
                shaft_segs = [s for s in segs if len(s) == 2]
                assert len(shaft_segs) > 0
                shaft_arr = np.asarray(shaft_segs, dtype=float)
                expected = (
                    0.5 * (shaft_arr[:, 0, 0] + shaft_arr[:, 1, 0])
                    + 0.25 * (shaft_arr[:, 0, 1] + shaft_arr[:, 1, 1])
                )
                np.testing.assert_allclose(arr[: len(shaft_segs)], expected, atol=1e-9)
                widths = np.asarray(res.lines.get_linewidth(), dtype=float)
                assert len(widths) == len(segs)
            # Filled heads also remain tip-matched after refresh
            verts = np.asarray(
                [p.vertices[:3] for p in res_filled.arrows[0].get_paths()]
            )
            tips = verts[:, 0, :]
            expected_rgba = res_filled.lines.cmap(
                res_filled.lines.norm(tips[:, 0] + 0.5 * tips[:, 1])
            )
            np.testing.assert_allclose(
                res_filled.arrows[0].get_facecolor(), expected_rgba, atol=1e-6
            )
        finally:
            plt.close(fig)

    def test_custom_field_sampler_fallbacks_and_non_packed_curves(self):
        x = np.array([0.0, 1.0, 2.0])
        y = np.array([0.0, 1.0, 2.0])
        u = np.ones((3, 3))
        v = np.ones((3, 3))
        color = np.array([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]])
        curve = np.array([[0.25, 0.25], [0.75, 0.75], [1.25, 1.25]], dtype=float)
        open_head = np.array([[[1.2, 1.25], [1.25, 1.25], [1.25, 1.2]]], dtype=float)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 4))
        try:
            array_sampler = Mock(return_value=np.array([1.0, 3.0, 5.0]))
            res_arr = _curly_vector_ncl_impl(
                ax1,
                x,
                y,
                u,
                v,
                color=color,
                color_along_curve=True,
                prepare_ncl_display_sampler_fn=lambda grid, transform: None,
                prepare_ncl_native_trace_context_fn=lambda **kwargs: None,
                select_ncl_centers_fn=lambda **kwargs: [(np.array([0.75, 0.75]), 1.0)],
                build_ncl_curve_fn=lambda **kwargs: (curve, curve),
                sample_grid_field_array_fn=array_sampler,
                build_open_arrow_segments_batch_fn=lambda **kwargs: (
                    open_head,
                    np.array([0], dtype=int),
                ),
                build_filled_arrow_polygons_batch_fn=lambda **kwargs: (
                    np.empty((0, 3, 2), dtype=float),
                    np.empty(0, dtype=int),
                ),
                display_points_to_data_fn=lambda *args, **kwargs: None,
                result_cls=CurlyVectorPlotSet,
            )
            array_sampler.assert_called_once()
            np.testing.assert_allclose(res_arr.lines.get_array(), [2.0, 4.0, 5.0])

            scalar_calls = []

            def _scalar_sampler(grid, field, xd, yd):
                scalar_calls.append((xd, yd))
                return float(xd + 2.0 * yd)

            res_scalar = _curly_vector_ncl_impl(
                ax2,
                x,
                y,
                u,
                v,
                color=color,
                color_along_curve=True,
                prepare_ncl_display_sampler_fn=lambda grid, transform: None,
                prepare_ncl_native_trace_context_fn=lambda **kwargs: None,
                select_ncl_centers_fn=lambda **kwargs: [(np.array([0.75, 0.75]), 1.0)],
                build_ncl_curve_fn=lambda **kwargs: (curve, curve),
                sample_grid_field_fn=_scalar_sampler,
                build_open_arrow_segments_batch_fn=lambda **kwargs: (
                    open_head,
                    np.array([0], dtype=int),
                ),
                build_filled_arrow_polygons_batch_fn=lambda **kwargs: (
                    np.empty((0, 3, 2), dtype=float),
                    np.empty(0, dtype=int),
                ),
                display_points_to_data_fn=lambda *args, **kwargs: None,
                result_cls=CurlyVectorPlotSet,
            )
            assert len(scalar_calls) == 3
            # curve vertices have xd + 2*yd = [0.75, 2.25, 3.75]
            np.testing.assert_allclose(res_scalar.lines.get_array(), [1.5, 3.0, 3.75])
        finally:
            plt.close(fig)

    def test_xarray_dataset_and_non_uniform_grid_support(self):
        xr = pytest.importorskip("xarray")
        x = np.array([0.0, 1.0, 3.0, 6.0, 10.0])
        y = np.array([0.0, 1.0, 3.0, 6.0, 10.0])
        xx, yy = np.meshgrid(x, y, indexing="xy")
        ds = xr.Dataset(
            {
                "u": (("y", "x"), np.ones_like(xx)),
                "v": (("y", "x"), 0.5 * np.ones_like(yy)),
                "temp": (("y", "x"), xx + yy),
            },
            coords={"x": x, "y": y},
        )
        fig, ax = plt.subplots(figsize=(5, 5))
        try:
            res = curly_vector(
                ds,
                x="x",
                y="y",
                u="u",
                v="v",
                ax=ax,
                color=ds["temp"],
                allow_non_uniform_grid=True,
                density=0.8,
                color_along_curve=True,
            )
            arr = np.asarray(res.lines.get_array(), dtype=float)
            assert arr.size > 0
            assert np.ptp(arr) > 0.5
        finally:
            plt.close(fig)
