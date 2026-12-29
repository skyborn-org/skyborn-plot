"""Parity tests comparing Pure-Rust ``skybornplot._plot_rs`` against v0.1.0 C oracle."""

from __future__ import annotations

import importlib.util
import os
import sysconfig
from pathlib import Path

import numpy as np
import pytest

from skybornplot._core import contour_arrows_core as rs_contour_arrows
from skybornplot._core.contour_arrows import (
    _build_arrow_segments_python,
    _build_arrow_triangles_python,
    _segment_total_length,
)
from skybornplot._core.native import (
    _call_native_trace_ncl_direction_with_display,
    _call_native_validate_display_curve,
)
from skybornplot._core.thinning import _NCLNativeTraceContext
from skybornplot._core.vector_engine import Grid, _build_ncl_curve
from skybornplot.contour_core import _contour_core as rs_contour
from skybornplot.nclcurly_core import _ncl_curly_core as rs_nclcurly
from tests._reference_oracles import _build_arrow_segments_swept_python

def _load_c_oracle(rel_dir: str, module_name: str):
    oracle_dir = os.environ.get("SKYBORN_PLOT_C_ORACLE_DIR", "").strip()
    if not oracle_dir:
        pytest.skip("v0.1.0 C oracle not configured; set SKYBORN_PLOT_C_ORACLE_DIR")
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    candidate = Path(oracle_dir) / rel_dir / f"{module_name}{ext_suffix}"
    if not candidate.exists():
        pytest.skip(f"v0.1.0 C oracle not present at {candidate}")
    spec = importlib.util.spec_from_file_location(module_name, str(candidate))
    if spec is None or spec.loader is None:
        pytest.skip(f"Unable to load C oracle spec from {candidate}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_sample_grid_and_fields():
    ny, nx = 24, 32
    xs = np.linspace(-20.0, 40.0, nx)
    ys = np.linspace(-15.0, 30.0, ny)
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    u = 6.0 * np.cos(0.08 * yy) + 1.5 * np.sin(0.05 * xx)
    v = 4.0 * np.sin(0.07 * xx) - 1.2 * np.cos(0.04 * yy)
    # Linear-plus-mild-warp display coordinates (600x400 px)
    dx_px = 600.0 * (xx - xs[0]) / (xs[-1] - xs[0]) + 4.0 * np.sin(0.05 * yy) + 50.0
    dy_px = 400.0 * (yy - ys[0]) / (ys[-1] - ys[0]) + 3.0 * np.cos(0.05 * xx) + 40.0
    display_grid = np.stack([dx_px, dy_px], axis=-1)
    return xs, ys, u, v, display_grid


def test_nclcurly_11_functions_parity_against_c_oracle():
    c_mod = _load_c_oracle("nclcurly_core", "_ncl_curly_core")
    xs, ys, u, v, display_grid = _make_sample_grid_and_fields()
    x_origin = float(xs[0])
    y_origin = float(ys[0])
    dx = float(xs[1] - xs[0])
    dy = float(ys[1] - ys[0])

    # 1. sample_grid_field
    for px, py in [(-5.0, 2.0), (12.3, -4.1), (40.0, 30.0), (-99.0, 0.0)]:
        c_val = c_mod.sample_grid_field(u, x_origin, y_origin, dx, dy, px, py)
        r_val = rs_nclcurly.sample_grid_field(u, x_origin, y_origin, dx, dy, px, py)
        if c_val is None:
            assert r_val is None
        else:
            assert r_val == pytest.approx(c_val, rel=1e-14, abs=1e-14)

    # 2. sample_grid_field_array
    pts = np.array(
        [[-10.0, 0.0], [5.5, 11.2], [39.0, 29.0], [100.0, 100.0]], dtype=float
    )
    c_arr = c_mod.sample_grid_field_array(u, x_origin, y_origin, dx, dy, pts)
    r_arr = rs_nclcurly.sample_grid_field_array(u, x_origin, y_origin, dx, dy, pts)
    np.testing.assert_allclose(r_arr, c_arr, rtol=1e-14, atol=1e-14, equal_nan=True)

    c_1d = c_mod.sample_grid_field_array(
        u, x_origin, y_origin, dx, dy, np.array([5.5, 11.2])
    )
    r_1d = rs_nclcurly.sample_grid_field_array(
        u, x_origin, y_origin, dx, dy, np.array([5.5, 11.2])
    )
    np.testing.assert_allclose(r_1d, c_1d, rtol=1e-14, atol=1e-14)

    # 3. compute_display_cell_valid
    disp_nan = display_grid.copy()
    disp_nan[3, 4, 0] = np.nan
    c_valid = c_mod.compute_display_cell_valid(disp_nan)
    r_valid = rs_nclcurly.compute_display_cell_valid(disp_nan)
    np.testing.assert_array_equal(r_valid, c_valid)

    # 4. sample_display_grid (with & without jacobian)
    c_dpts, c_jac, c_v = c_mod.sample_display_grid(
        disp_nan, c_valid, x_origin, y_origin, dx, dy, pts, include_jacobian=True
    )
    r_dpts, r_jac, r_v = rs_nclcurly.sample_display_grid(
        disp_nan, r_valid, x_origin, y_origin, dx, dy, pts, include_jacobian=True
    )
    np.testing.assert_array_equal(r_v, c_v)
    np.testing.assert_allclose(r_dpts, c_dpts, rtol=1e-13, atol=1e-13, equal_nan=True)
    np.testing.assert_allclose(r_jac, c_jac, rtol=1e-13, atol=1e-13, equal_nan=True)

    c_dpts2, c_jac2, c_v2 = c_mod.sample_display_grid(
        disp_nan, c_valid, x_origin, y_origin, dx, dy, pts, include_jacobian=False
    )
    r_dpts2, r_jac2, r_v2 = rs_nclcurly.sample_display_grid(
        disp_nan, r_valid, x_origin, y_origin, dx, dy, pts, include_jacobian=False
    )
    assert c_jac2 is None and r_jac2 is None
    np.testing.assert_array_equal(r_v2, c_v2)
    np.testing.assert_allclose(r_dpts2, c_dpts2, rtol=1e-13, atol=1e-13, equal_nan=True)

    # 5. thin_mapped_candidates
    rng = np.random.default_rng(42)
    mapped_pts = rng.uniform(0.0, 1.0, size=(500, 2))
    mapped_pts[5] = [np.nan, 0.2]
    mapped_pts[17] = [0.5, np.inf]
    c_thin = c_mod.thin_mapped_candidates(mapped_pts, 0.05)
    r_thin = rs_nclcurly.thin_mapped_candidates(mapped_pts, 0.05)
    np.testing.assert_array_equal(r_thin, c_thin)

    # 6. thin_display_candidates (v0.1.0 C oracle used anisotropic independent scaling)
    disp_pts = rng.uniform(40.0, 620.0, size=(500, 2))
    c_dthin = c_mod.thin_display_candidates(disp_pts, 50.0, 40.0, 600.0, 400.0, 0.04)
    r_dthin = rs_nclcurly.thin_display_candidates(
        disp_pts, 50.0, 40.0, 600.0, 400.0, 0.04, isotropic=False
    )
    np.testing.assert_array_equal(r_dthin, c_dthin)

    # 7. generate_cell_candidates
    corners = np.array(
        [
            [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            [[2.0, 1.0], [3.0, 1.0], [3.0, 2.0], [2.0, 2.0]],
        ],
        dtype=float,
    )
    mapped_corners = np.array(
        [
            [[0.0, 0.0], [0.1, 0.0], [0.1, 0.1], [0.0, 0.1]],
            [[0.2, 0.1], [np.nan, 0.1], [0.3, 0.2], [0.2, 0.2]],
        ],
        dtype=float,
    )
    src_pts = np.array([[0.5, 0.5], [2.5, 1.5]], dtype=float)
    c_cands, c_pos = c_mod.generate_cell_candidates(
        corners, mapped_corners, src_pts, 0.03
    )
    r_cands, r_pos = rs_nclcurly.generate_cell_candidates(
        corners, mapped_corners, src_pts, 0.03
    )
    np.testing.assert_allclose(r_cands, c_cands, rtol=1e-14, atol=1e-14)
    np.testing.assert_array_equal(r_pos, c_pos)

    # 8 & 9. trace_ncl_direction + validate_display_curve
    cell_valid = rs_nclcurly.compute_display_cell_valid(display_grid)
    c_curve, c_disp = c_mod.trace_ncl_direction(
        u=u,
        v=v,
        display_grid=display_grid,
        cell_valid=cell_valid,
        x_origin=x_origin,
        y_origin=y_origin,
        dx=dx,
        dy=dy,
        start_x=5.0,
        start_y=4.0,
        max_length_px=45.0,
        direction_sign=1.0,
        step_px=3.0,
        speed_scale=8.0,
        viewport_x0=50.0,
        viewport_y0=40.0,
        viewport_x1=650.0,
        viewport_y1=440.0,
        max_steps=512,
        return_display=True,
    )
    r_curve, r_disp = rs_nclcurly.trace_ncl_direction(
        u=u,
        v=v,
        display_grid=display_grid,
        cell_valid=cell_valid,
        x_origin=x_origin,
        y_origin=y_origin,
        dx=dx,
        dy=dy,
        start_x=5.0,
        start_y=4.0,
        max_length_px=45.0,
        direction_sign=1.0,
        step_px=3.0,
        speed_scale=8.0,
        viewport_x0=50.0,
        viewport_y0=40.0,
        viewport_x1=650.0,
        viewport_y1=440.0,
        max_steps=512,
        return_display=True,
    )
    np.testing.assert_allclose(r_curve, c_curve, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(r_disp, c_disp, rtol=1e-13, atol=1e-13)

    assert rs_nclcurly.validate_display_curve(
        r_disp, 600.0, 400.0
    ) == c_mod.validate_display_curve(c_disp, 600.0, 400.0)

    # 10 & 11. build_open_arrow_segments + build_filled_arrow_polygons
    curve2 = c_disp[: max(2, len(c_disp) // 2)]
    packed = np.vstack([c_disp, curve2])
    offsets = np.array([0, len(c_disp), len(c_disp) + len(curve2)], dtype=np.intp)
    hlen = np.array([10.0, 8.0], dtype=float)
    hwid = np.array([6.0, 5.0], dtype=float)

    c_open_segs, c_open_src = c_mod.build_open_arrow_segments(
        packed, offsets, hlen, hwid
    )
    r_open_segs, r_open_src = rs_nclcurly.build_open_arrow_segments(
        packed, offsets, hlen, hwid
    )
    np.testing.assert_allclose(r_open_segs, c_open_segs, rtol=1e-14, atol=1e-14)
    np.testing.assert_array_equal(r_open_src, c_open_src)

    c_fill_poly, c_fill_src = c_mod.build_filled_arrow_polygons(
        packed, offsets, hlen, hwid
    )
    r_fill_poly, r_fill_src = rs_nclcurly.build_filled_arrow_polygons(
        packed, offsets, hlen, hwid
    )
    np.testing.assert_allclose(r_fill_poly, c_fill_poly, rtol=1e-14, atol=1e-14)
    np.testing.assert_array_equal(r_fill_src, c_fill_src)


def test_contour_arrows_4_functions_parity_against_c_oracle():
    c_mod = _load_c_oracle("_core", "contour_arrows_core")
    theta = np.linspace(0.0, 1.5 * np.pi, 80, dtype=np.float64)
    verts = np.column_stack([20.0 * np.cos(theta), 20.0 * np.sin(theta)])
    total_len = _segment_total_length(verts)

    for dist in [0.0, 5.5, total_len * 0.5, total_len + 10.0]:
        c_pt = c_mod.point_at_distance(verts, dist)
        r_pt = rs_contour_arrows.point_at_distance(verts, dist)
        np.testing.assert_allclose(r_pt, c_pt, rtol=1e-14, atol=1e-14)

        c_tan = c_mod.local_tangent_at_distance(verts, dist, total_len, 2.5)
        r_tan = rs_contour_arrows.local_tangent_at_distance(verts, dist, total_len, 2.5)
        np.testing.assert_allclose(r_tan, c_tan, rtol=1e-14, atol=1e-14)

        c_score = c_mod.local_straightness_score(verts, dist, 6.0)
        r_score = rs_contour_arrows.local_straightness_score(verts, dist, 6.0)
        assert r_score == pytest.approx(c_score, rel=1e-14, abs=1e-14)

    for spacing_override in [None, 18.0]:
        c_dists = c_mod.select_arrow_end_distances(
            verts, total_len, 4, 6.0, spacing_override
        )
        r_dists = rs_contour_arrows.select_arrow_end_distances(
            verts, total_len, 4, 6.0, spacing_override
        )
        np.testing.assert_allclose(r_dists, c_dists, rtol=1e-14, atol=1e-14)


def test_contour_build_arrow_segments_parity_against_c_oracle():
    c_mod = _load_c_oracle("contour_core", "_contour_core")
    theta = np.linspace(0.0, 2.0 * np.pi, 100, dtype=np.float64)
    verts = np.column_stack([100.0 * np.cos(theta), 100.0 * np.sin(theta)])

    for count in [1, 3, 5]:
        c_heads, c_meta = c_mod.build_arrow_segments(verts, count, 12.0, 0.45)
        r_heads, r_meta = rs_contour.build_arrow_segments(verts, count, 12.0, 0.45)
        np.testing.assert_allclose(r_heads, c_heads, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(r_meta, c_meta, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("anchor", ["center", "tail", "head"])
def test_trace_ncl_glyphs_batch_matches_single_curve_loop(anchor):
    xs, ys, u, v, display_grid = _make_sample_grid_and_fields()
    grid = Grid(xs, ys)
    cell_valid = rs_nclcurly.compute_display_cell_valid(display_grid)
    vx0, vy0, vx1, vy1 = 50.0, 40.0, 650.0, 440.0
    vw, vh = vx1 - vx0, vy1 - vy0

    class _DummySampler:
        def __init__(self, dg, cv):
            self.display_grid = dg
            self.cell_valid = cv

    class _DummyViewport:
        x0 = vx0
        y0 = vy0
        x1 = vx1
        y1 = vy1
        width = vw
        height = vh

    ctx = _NCLNativeTraceContext(
        grid=grid,
        u=u,
        v=v,
        viewport=_DummyViewport(),
        display_sampler=_DummySampler(display_grid, cell_valid),
    )

    centers = np.array(
        [
            [-10.0, -5.0],
            [0.0, 0.0],
            [12.5, 8.0],
            [25.0, 15.0],
            [35.0, 25.0],
            [-19.5, -14.5],
        ],
        dtype=float,
    )
    target_lengths = np.array([25.0, 35.0, 45.0, 30.0, 20.0, 15.0], dtype=float)
    step_px = 2.5
    speed_scale = 8.0

    def _trace_dir(
        start_point,
        max_length_px,
        direction_sign,
        grid,
        u,
        v,
        transform,
        step_px,
        speed_scale,
        viewport,
        display_sampler=None,
        native_trace_context=None,
    ):
        del grid, u, v, transform, viewport, display_sampler
        return _call_native_trace_ncl_direction_with_display(
            rs_nclcurly.trace_ncl_direction,
            native_trace_context,
            start_point,
            max_length_px,
            direction_sign,
            step_px,
            speed_scale,
        )

    def _trace_curve(
        start_point,
        total_length_px,
        anchor,
        grid,
        u,
        v,
        transform,
        step_px,
        speed_scale,
        viewport,
        display_sampler=None,
        native_trace_context=None,
    ):
        if total_length_px <= 0:
            return None
        if anchor == "center":
            bwd = _trace_dir(
                start_point,
                total_length_px / 2.0,
                -1.0,
                grid,
                u,
                v,
                transform,
                step_px,
                speed_scale,
                viewport,
                display_sampler,
                native_trace_context,
            )
            fwd = _trace_dir(
                start_point,
                total_length_px / 2.0,
                1.0,
                grid,
                u,
                v,
                transform,
                step_px,
                speed_scale,
                viewport,
                display_sampler,
                native_trace_context,
            )
            if bwd is None and fwd is None:
                return None
            if bwd is None:
                return fwd
            if fwd is None:
                return bwd[0][::-1], bwd[1][::-1]
            return np.vstack([bwd[0][::-1], fwd[0][1:]]), np.vstack(
                [bwd[1][::-1], fwd[1][1:]]
            )
        if anchor == "tail":
            return _trace_dir(
                start_point,
                total_length_px,
                1.0,
                grid,
                u,
                v,
                transform,
                step_px,
                speed_scale,
                viewport,
                display_sampler,
                native_trace_context,
            )
        bwd = _trace_dir(
            start_point,
            total_length_px,
            -1.0,
            grid,
            u,
            v,
            transform,
            step_px,
            speed_scale,
            viewport,
            display_sampler,
            native_trace_context,
        )
        if bwd is None:
            return None
        return bwd[0][::-1], bwd[1][::-1]

    expected = []
    for idx in range(len(centers)):
        built = _build_ncl_curve(
            start_point=centers[idx],
            total_length_px=target_lengths[idx],
            anchor=anchor,
            grid=grid,
            u=u,
            v=v,
            transform=None,
            step_px=step_px,
            speed_scale=speed_scale,
            viewport=_DummyViewport(),
            native_trace_context=ctx,
            trace_ncl_curve_fn=_trace_curve,
            evaluate_ncl_display_curve_fn=lambda curve, transform, viewport=None, display_curve=None: (
                (display_curve, False)
                if display_curve is not None
                and len(curve) >= 2
                and _call_native_validate_display_curve(
                    rs_nclcurly.validate_display_curve, display_curve, viewport
                )
                else (None, False)
            ),
        )
        if built is not None and len(built[0]) >= 2:
            expected.append((idx, built[0], built[1]))

    data_pts, disp_pts, offsets, valid_indices, _ = rs_nclcurly.trace_ncl_glyphs_batch(
        u=u,
        v=v,
        display_grid=display_grid,
        cell_valid=cell_valid,
        x_origin=float(xs[0]),
        y_origin=float(ys[0]),
        dx=float(xs[1] - xs[0]),
        dy=float(ys[1] - ys[0]),
        centers=centers,
        target_lengths_px=target_lengths,
        anchor=anchor,
        step_px=step_px,
        speed_scale=speed_scale,
        viewport_x0=vx0,
        viewport_y0=vy0,
        viewport_x1=vx1,
        viewport_y1=vy1,
    )

    assert [int(i) for i in valid_indices] == [item[0] for item in expected]
    for pos, (_, exp_curve, exp_disp) in enumerate(expected):
        s, e = int(offsets[pos]), int(offsets[pos + 1])
        np.testing.assert_allclose(data_pts[s:e], exp_curve, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(disp_pts[s:e], exp_disp, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("min_spacing", [None, 25.0])
@pytest.mark.parametrize("arrow_count", [1, 3, 5])
def test_build_swept_arrow_segments_matches_python_reference(
    arrow_count, min_spacing
):
    theta = np.linspace(0.0, 1.75 * np.pi, 90, dtype=np.float64)
    verts = np.column_stack([120.0 * np.cos(theta), 90.0 * np.sin(theta)])
    total_len = _segment_total_length(verts)

    py_heads, py_meta = _build_arrow_segments_swept_python(
        verts, total_len, arrow_count, 12.0, 0.45, 22.5, min_spacing
    )
    rs_heads, rs_meta = rs_contour.build_swept_arrow_segments(
        verts, total_len, arrow_count, 12.0, 0.45, 22.5, min_spacing
    )
    np.testing.assert_allclose(rs_heads, py_heads, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(rs_meta, py_meta, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("min_spacing", [None, 25.0])
@pytest.mark.parametrize("arrow_count", [1, 3, 5])
def test_build_filled_and_line_arrow_builders_match_python_reference(
    arrow_count, min_spacing
):
    theta = np.linspace(0.0, 1.75 * np.pi, 90, dtype=np.float64)
    verts = np.column_stack([120.0 * np.cos(theta), 90.0 * np.sin(theta)])
    total_len = _segment_total_length(verts)

    py_tri, py_tri_meta = _build_arrow_triangles_python(
        verts, total_len, arrow_count, 12.0, 0.45, min_spacing
    )
    rs_tri, rs_tri_meta = rs_contour_arrows.build_filled_arrow_triangles(
        verts, total_len, arrow_count, 12.0, 0.45, min_spacing
    )
    np.testing.assert_allclose(
        rs_tri, np.asarray(py_tri, dtype=float), rtol=1e-13, atol=1e-13
    )
    np.testing.assert_allclose(rs_tri_meta, py_tri_meta, rtol=1e-13, atol=1e-13)

    py_line, py_line_meta = _build_arrow_segments_python(
        verts, total_len, arrow_count, 12.0, 0.45, min_spacing
    )
    rs_line, rs_line_meta = rs_contour_arrows.build_line_arrow_segments(
        verts, total_len, arrow_count, 12.0, 0.45, min_spacing
    )
    np.testing.assert_allclose(rs_line, py_line, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(rs_line_meta, py_line_meta, rtol=1e-13, atol=1e-13)


def test_vector_engine_batches_2d_color_and_linewidth_field_sampling(monkeypatch):
    import matplotlib.pyplot as plt
    from skybornplot import vector as vector_mod
    from skybornplot._core import native as native_mod

    x = np.linspace(0.0, 4.0, 5)
    y = np.linspace(0.0, 3.0, 4)
    u = np.ones((4, 5), dtype=float)
    v = np.full((4, 5), 0.5, dtype=float)
    cfield = np.arange(20, dtype=float).reshape(4, 5)
    wfield = np.linspace(0.8, 2.2, 20).reshape(4, 5)

    scalar_calls = []
    batch_calls = []
    orig_scalar = native_mod._call_native_sample_grid_field
    orig_batch = native_mod._call_native_sample_grid_field_array

    def spy_scalar(*args, **kwargs):
        scalar_calls.append(args)
        return orig_scalar(*args, **kwargs)

    def spy_batch(*args, **kwargs):
        batch_calls.append(args)
        return orig_batch(*args, **kwargs)

    monkeypatch.setattr(native_mod, "_call_native_sample_grid_field", spy_scalar)
    monkeypatch.setattr(native_mod, "_call_native_sample_grid_field_array", spy_batch)

    fig, ax = plt.subplots(figsize=(4, 3))
    try:
        res = vector_mod._curly_vector_ncl(
            ax,
            x,
            y,
            u,
            v,
            density=1.0,
            color=cfield,
            linewidth=wfield,
        )
        assert len(res.lines.get_segments()) > 0
        # Scalar sampler should NOT be invoked in the per-glyph attribute loop;
        # batch sampler is called once for centers/thinning/linewidth/color.
        assert len(scalar_calls) == 0
        assert len(batch_calls) >= 3
    finally:
        plt.close(fig)


def test_bug3_compute_display_cell_valid_anisotropic_and_log_pressure():
    import matplotlib.pyplot as plt
    from skybornplot import curly_vector

    # 1) Anisotropic grid: 360 lon x 17 pressure levels (pixel aspect ratio > 12)
    lon = np.linspace(0.0, 359.0, 360)
    plev = np.array(
        [
            1000,
            925,
            850,
            700,
            600,
            500,
            400,
            300,
            250,
            200,
            150,
            100,
            70,
            50,
            30,
            20,
            10,
        ],
        dtype=float,
    )
    xx, _ = np.meshgrid(lon, plev, indexing="xy")
    disp_aniso = np.stack([xx * 2.0, np.arange(17)[:, None] * 30.0 + 0.0 * xx], axis=-1)
    valid_aniso = rs_nclcurly.compute_display_cell_valid(disp_aniso)
    assert valid_aniso.shape == (16, 359)
    assert bool(valid_aniso.all())

    u_aniso = np.ones((17, 360), dtype=float)
    v_aniso = np.full((17, 360), 0.2, dtype=float)
    fig, ax = plt.subplots(figsize=(8, 5))
    try:
        cv = curly_vector(ax, lon, plev, u_aniso, v_aniso, density=0.8)
        assert len(cv.lines.get_segments()) > 0
    finally:
        plt.close(fig)

    # 2) Log-pressure vertical profile (1000 -> 10 hPa) must keep upper levels valid
    lat = np.linspace(-90.0, 90.0, 37)
    u_prof = np.ones((17, 37), dtype=float)
    v_prof = np.full((17, 37), -0.3, dtype=float)
    fig, ax = plt.subplots(figsize=(6, 4))
    try:
        ax.set_yscale("log")
        ax.set_ylim(1000.0, 10.0)
        fig.canvas.draw()
        p_uniform = np.linspace(10.0, 1000.0, 17)
        gx, gy = np.meshgrid(lat, p_uniform, indexing="xy")
        disp_log = ax.transData.transform(
            np.column_stack([gx.ravel(), gy.ravel()])
        ).reshape(17, 37, 2)
        valid_log = rs_nclcurly.compute_display_cell_valid(disp_log)
        assert bool(valid_log.all())

        cv_log = curly_vector(ax, lat, plev, u_prof, v_prof, density=1.0)
        segs = cv_log.lines.get_segments()
        assert len(segs) > 0
        min_pressure_drawn = min(float(np.min(seg[:, 1])) for seg in segs)
        assert min_pressure_drawn < 80.0
    finally:
        plt.close(fig)

    # 3) Antimeridian wrap seam is still rejected
    disp_wrap = np.empty((3, 3, 2), dtype=float)
    for iy in range(3):
        disp_wrap[iy, :, 0] = [498.0, 500.0, 2.0]
        disp_wrap[iy, :, 1] = iy * 2.0
    valid_wrap = rs_nclcurly.compute_display_cell_valid(disp_wrap)
    assert bool(valid_wrap[:, 0].all())
    assert not bool(valid_wrap[:, 1].any())


def test_bug10_out_of_viewport_trace_rejects_stubs():
    ny, nx = 10, 10
    u = np.ones((ny, nx), dtype=float)
    v = np.zeros((ny, nx), dtype=float)
    gx, gy = np.meshgrid(np.arange(nx, dtype=float), np.arange(ny, dtype=float))
    display_grid = np.stack([gx * 100.0, gy * 100.0], axis=-1)
    cell_valid = rs_nclcurly.compute_display_cell_valid(display_grid)

    # Out-of-viewport seed stepping toward viewport [300, 600] x [300, 600]
    assert (
        rs_nclcurly.trace_ncl_direction(
            u,
            v,
            display_grid,
            cell_valid,
            0.0,
            0.0,
            1.0,
            1.0,
            1.0,
            4.5,
            40.0,
            1.0,
            5.0,
            1.0,
            300.0,
            300.0,
            600.0,
            600.0,
            64,
            True,
        )
        is None
    )

    centers = np.array([[1.0, 4.5], [8.0, 4.5], [4.5, 4.5]], dtype=float)
    lengths = np.array([40.0, 40.0, 40.0], dtype=float)
    data_pts, disp_pts, offsets, valid_idx, _ = rs_nclcurly.trace_ncl_glyphs_batch(
        u,
        v,
        display_grid,
        cell_valid,
        0.0,
        0.0,
        1.0,
        1.0,
        centers,
        lengths,
        "center",
        5.0,
        1.0,
        300.0,
        300.0,
        600.0,
        600.0,
    )
    assert valid_idx.tolist() == [2]
    assert offsets.tolist() == [0, len(data_pts)]
    assert bool(
        np.all((disp_pts[:, 0] >= 300.0 - 1e-9) & (disp_pts[:, 0] <= 600.0 + 1e-9))
    )


def test_bug16_rust_parameter_validation_guards():
    line = np.array([[0.0, 0.0], [100.0, 0.0]], dtype=float)
    for bad_len in [-5.0, 0.0, float("nan"), float("inf")]:
        assert (
            rs_contour_arrows.select_arrow_end_distances(
                line, 100.0, 3, bad_len, None
            ).size
            == 0
        )
        assert not np.isfinite(
            rs_contour_arrows.local_straightness_score(line, 50.0, bad_len)
        )

    for bad_spacing in [float("nan"), -1.0, 0.0, float("inf")]:
        assert (
            rs_contour_arrows.select_arrow_end_distances(
                line, 100.0, 3, 5.0, bad_spacing
            ).size
            == 0
        )
        h_f, m_f = rs_contour_arrows.build_filled_arrow_triangles(
            line, 100.0, 3, 5.0, 0.45, bad_spacing
        )
        assert h_f.shape == (0, 3, 2) and m_f.shape == (0, 2, 2)
        h_l, m_l = rs_contour_arrows.build_line_arrow_segments(
            line, 100.0, 3, 5.0, 0.45, bad_spacing
        )
        assert h_l.shape == (0, 2, 2) and m_l.shape == (0, 2, 2)
        h_s, m_s = rs_contour.build_swept_arrow_segments(
            line, 100.0, 3, 5.0, 0.45, 22.5, bad_spacing
        )
        assert h_s.shape == (0, 2, 2) and m_s.shape == (0, 2, 2)

    field = np.array([[10.0, 20.0], [30.0, 40.0]], dtype=float)
    disp = np.array(
        [[[0.0, 0.0], [10.0, 0.0]], [[0.0, 10.0], [10.0, 10.0]]], dtype=float
    )
    cv = np.ones((1, 1), dtype=bool)
    for bad_dx, bad_dy in [
        (float("inf"), 1.0),
        (1.0, float("inf")),
        (float("nan"), 1.0),
        (0.0, 1.0),
        (-1.0, 1.0),
    ]:
        assert (
            rs_nclcurly.sample_grid_field(
                field, 0.0, 0.0, bad_dx, bad_dy, 0.5, 0.5
            )
            is None
        )
        arr = rs_nclcurly.sample_grid_field_array(
            field, 0.0, 0.0, bad_dx, bad_dy, np.array([[0.5, 0.5]])
        )
        assert np.isnan(arr[0])
        _, _, valid = rs_nclcurly.sample_display_grid(
            disp, cv, 0.0, 0.0, bad_dx, bad_dy, np.array([[0.5, 0.5]]), True
        )
        assert not bool(valid[0])

    curve = np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]], dtype=float)
    offsets = np.array([0, 3], dtype=np.intp)
    for hl, hw in [
        (4.0, 0.0),
        (4.0, -2.0),
        (4.0, float("nan")),
        (0.0, 2.0),
        (-2.0, 2.0),
    ]:
        o_v, o_p = rs_nclcurly.build_open_arrow_segments(
            curve, offsets, np.array([hl]), np.array([hw])
        )
        assert o_v.shape == (0, 3, 2) and o_p.size == 0
        f_v, f_p = rs_nclcurly.build_filled_arrow_polygons(
            curve, offsets, np.array([hl]), np.array([hw])
        )
        assert f_v.shape == (0, 3, 2) and f_p.size == 0


def test_p1_6_thinning_online_spatial_hash_oracle_parity():
    rng = np.random.default_rng(12345)
    pts = rng.uniform(-0.4, 1.4, size=(450, 2))
    pts[10] = [np.nan, 0.3]
    pts[25] = pts[1]  # exact duplicate
    pts[40] = [0.5, np.inf]

    for spacing in [0.1, 0.002]:
        got = rs_nclcurly.thin_mapped_candidates(pts, spacing)
        spacing_sq = spacing * spacing
        culled = np.zeros(len(pts), dtype=bool)
        oracle = []
        for i in range(len(pts)):
            if culled[i] or not np.all(np.isfinite(pts[i])):
                continue
            oracle.append(i)
            dx = pts[i, 0] - pts[i + 1 :, 0]
            dy = pts[i, 1] - pts[i + 1 :, 1]
            hit = np.isfinite(dx) & np.isfinite(dy) & ((dx * dx + dy * dy) < spacing_sq)
            culled[i + 1 :] |= hit
        np.testing.assert_array_equal(got, np.asarray(oracle, dtype=np.intp))


def test_p0_4_stipple_linear_row_interp_and_p1_9_ffi_buffers():
    # Twisted quads exercising 1x1, 4x6, and invalid fallback
    corners = np.array(
        [
            [[0.0, 0.0], [2.0, 0.4], [2.2, 3.1], [-0.3, 2.5]],
            [[5.0, 5.0], [6.0, 5.0], [6.0, 6.0], [5.0, 6.0]],
            [[8.0, 8.0], [9.0, 8.0], [9.0, 9.0], [8.0, 9.0]],
        ],
        dtype=np.float32,  # also exercises contiguous f32 fast conversion
    )
    mapped = np.array(
        [
            [[0.0, 0.0], [0.11, 0.0], [0.11, 0.17], [0.0, 0.17]],
            [[0.0, 0.0], [0.01, 0.0], [0.01, 0.01], [0.0, 0.01]],
            [[0.0, 0.0], [np.nan, 0.0], [0.1, 0.1], [0.0, 0.1]],
        ],
        dtype=np.float64,
    )
    src = np.array([[1.0, 1.5], [5.5, 5.5], [8.5, 8.5]], dtype=np.float64)
    pts, pos = rs_nclcurly.generate_cell_candidates(corners, mapped, src, 0.03)
    assert pos.tolist() == [0] * (4 * 6) + [1, 2]
    np.testing.assert_allclose(pts[-2], [5.5, 5.5], rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(pts[-1], [8.5, 8.5], rtol=1e-13, atol=1e-13)

    # Non-contiguous strided slice, Python list input, and 5D invalid shape error
    strided = np.arange(40, dtype=np.float32).reshape(10, 4)[::2, ::2]
    assert not strided.flags["C_CONTIGUOUS"]
    kept = rs_nclcurly.thin_mapped_candidates(strided, 0.5)
    assert kept.ndim == 1 and kept.size > 0
    kept_list = rs_nclcurly.thin_mapped_candidates([[0.0, 0.0], [0.5, 0.5]], 0.1)
    assert kept_list.tolist() == [0, 1]
    with pytest.raises(ValueError):
        rs_nclcurly.thin_mapped_candidates(np.zeros((1, 1, 1, 1, 2)), 0.1)


@pytest.mark.parametrize("arrow_style", ["swept", "line", "filled"])
@pytest.mark.parametrize("min_spacing", [None, 30.0])
def test_build_contour_arrows_batch_matches_references(arrow_style, min_spacing):
    from skybornplot._plot_rs import contour_arrows as rs_ca_mod

    # 20 smooth curves (>= 16 triggers Rayon parallel chunk path) + 1 degenerate curve
    curves = []
    for k in range(20):
        theta = np.linspace(0.0, 1.6 * np.pi, 50 + (k % 5) * 10, dtype=np.float64)
        rx = 90.0 + k * 4.0
        ry = 70.0 + k * 3.0
        curves.append(
            np.column_stack(
                [
                    rx * np.cos(theta) + 6.0 * np.sin(2.0 * theta + 0.3 * k),
                    ry * np.sin(theta) + 4.0 * np.cos(3.0 * theta),
                ]
            )
        )
    curves.append(np.array([[1.0, 1.0], [1.0, 1.0]], dtype=np.float64))  # degenerate

    packed = np.ascontiguousarray(np.concatenate(curves, axis=0), dtype=np.float64)
    offsets = np.cumsum([0, *[len(c) for c in curves]], dtype=np.intp)
    arrow_lengths = np.full(len(curves), 12.0, dtype=np.float64)

    heads, head_offsets, meta, meta_offsets = rs_ca_mod.build_contour_arrows_batch(
        packed,
        offsets,
        arrow_style,
        3,
        arrow_lengths,
        0.45,
        22.5,
        min_spacing,
    )
    assert len(head_offsets) == len(curves) + 1
    assert len(meta_offsets) == len(curves) + 1

    for idx, curve in enumerate(curves):
        deltas = np.diff(curve, axis=0)
        total_len = float(sum(np.sqrt(deltas[:, 0] ** 2 + deltas[:, 1] ** 2)))
        h0, h1 = int(head_offsets[idx]), int(head_offsets[idx + 1])
        m0, m1 = int(meta_offsets[idx]), int(meta_offsets[idx + 1])
        if total_len <= 0.0:
            assert h0 == h1 and m0 == m1
            continue

        if arrow_style == "swept":
            ref_h, ref_m = _build_arrow_segments_swept_python(
                curve, total_len, 3, 12.0, 0.45, 22.5, min_spacing
            )
        elif arrow_style == "line":
            ref_h, ref_m = _build_arrow_segments_python(
                curve, total_len, 3, 12.0, 0.45, min_spacing
            )
        else:
            ref_h_list, ref_m = _build_arrow_triangles_python(
                curve, total_len, 3, 12.0, 0.45, min_spacing
            )
            ref_h = np.asarray(ref_h_list, dtype=float)

        np.testing.assert_allclose(heads[h0:h1], ref_h, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(meta[m0:m1], ref_m, rtol=1e-13, atol=1e-13)

    # Validation checks
    with pytest.raises(ValueError):
        rs_ca_mod.build_contour_arrows_batch(
            packed, offsets, "invalid", 3, arrow_lengths, 0.45
        )
    with pytest.raises(ValueError):
        rs_ca_mod.build_contour_arrows_batch(
            packed, offsets, "swept", -1, arrow_lengths, 0.45
        )
    # Invalid min_spacing_override returns empty batch
    eh, eho, em, emo = rs_ca_mod.build_contour_arrows_batch(
        packed, offsets, arrow_style, 3, arrow_lengths, 0.45, 22.5, float("nan")
    )
    assert eh.shape[0] == 0 and em.shape[0] == 0
    assert bool(np.all(eho == 0)) and bool(np.all(emo == 0))


def test_stitch_display_contour_subpaths_and_label_anchors_batch():
    from skybornplot._core.contour_arrows import _label_anchor_away_from_arrows
    from skybornplot._plot_rs import contour_arrows as rs_ca_mod

    # 1) stitch_display_contour_subpaths:
    # - Group 0 (seg 0, orient=-1 CW): CCW square split across 2 polygons + NaN break
    # - Group 1 (seg 1 & 2, orient=0): open smooth seam pair reunited across cyclic seam
    # - Group 1 (seg 3): sharp-turn non-merge pair (dot <= 0.5) stays separate
    # - Group 1 (seg 4): degenerate stub < 0.5 px filtered out
    p0 = np.array(
        [[0.0, 0.0], [10.0, 0.0], [np.nan, np.nan], [10.0, 0.0], [10.0, 10.0]]
    )
    p1 = np.array([[10.0, 10.0], [0.0, 10.0], [0.0, 0.0]])
    p2 = np.array([[0.0, 50.0], [20.0, 50.0]])
    p3 = np.array([[20.004, 50.0], [40.0, 50.0]])
    p4 = np.array([[0.0, 80.0], [10.0, 80.0]])
    p5 = np.array([[10.0, 80.0], [10.0, 90.0]])  # 90 deg turn -> no merge
    p6 = np.array([[100.0, 100.0], [100.2, 100.0]])  # stub < 0.5 px

    polys = [p0, p1, p2, p3, p4, p5, p6]
    packed = np.ascontiguousarray(np.concatenate(polys, axis=0), dtype=np.float64)
    poly_offsets = np.cumsum([0, *[len(p) for p in polys]], dtype=np.intp)
    seg_ids = np.array([0, 0, 1, 2, 3, 4, 5], dtype=np.intp)
    grp_ids = np.array([0, 0, 1, 1, 1, 1, 1], dtype=np.intp)
    raw_closed = np.array([True, True, False, True, False, False, False], dtype=bool)
    orient_modes = np.array([-1, -1, 0, 0, 0, 0, 0], dtype=np.int8)

    out_v, out_off, out_grp, out_rc, out_cl, out_len = (
        rs_ca_mod.stitch_display_contour_subpaths(
            packed,
            poly_offsets,
            seg_ids,
            grp_ids,
            raw_closed,
            orient_modes,
            1e-2,
            0.5,
        )
    )
    assert out_grp.tolist() == [0, 1, 1, 1]
    assert out_cl.tolist() == [True, False, False, False]
    assert out_rc.tolist() == [True, True, False, False]
    # Check CW reversal on group 0 closed square
    sq = out_v[int(out_off[0]) : int(out_off[1])]
    area = 0.5 * (
        np.sum(sq[:-1, 0] * sq[1:, 1] - sq[1:, 0] * sq[:-1, 1])
        + sq[-1, 0] * sq[0, 1]
        - sq[0, 0] * sq[-1, 1]
    )
    assert area < 0.0
    assert out_len[0] == pytest.approx(40.0, abs=1e-12)
    assert out_len[1] == pytest.approx(40.0, abs=1e-2)

    # 2) select_contour_label_anchors_batch parity vs _label_anchor_away_from_arrows
    paths = []
    mids_list = []
    closed_list = []
    for k in range(20):
        if k % 2 == 0:
            th = np.linspace(0.0, 2.0 * np.pi, 80, dtype=np.float64)
            path = np.column_stack([40.0 * np.cos(th) + k * 5.0, 30.0 * np.sin(th)])
            mids = np.array([[40.0 + k * 5.0, 0.0], [k * 5.0, 30.0]], dtype=np.float64)
            is_cl = True
        else:
            xs = np.linspace(0.0, 100.0, 60, dtype=np.float64)
            path = np.column_stack([xs, 8.0 * np.sin(0.05 * xs) + k * 3.0])
            mids = (
                np.empty((0, 2), dtype=np.float64)
                if k % 4 == 1
                else np.array([[45.0, 8.0 * np.sin(0.05 * 45.0) + k * 3.0]])
            )
            is_cl = False
        paths.append(path)
        mids_list.append(mids)
        closed_list.append(is_cl)

    packed_p = np.ascontiguousarray(np.concatenate(paths, axis=0), dtype=np.float64)
    p_offs = np.cumsum([0, *[len(p) for p in paths]], dtype=np.intp)
    non_empty_mids = [m for m in mids_list if len(m)]
    packed_m = np.ascontiguousarray(
        np.concatenate(non_empty_mids, axis=0), dtype=np.float64
    )
    m_offs = np.cumsum([0, *[len(m) for m in mids_list]], dtype=np.intp)
    cl_arr = np.asarray(closed_list, dtype=bool)

    anchors, valid = rs_ca_mod.select_contour_label_anchors_batch(
        packed_p, p_offs, packed_m, m_offs, cl_arr, 200
    )
    assert anchors.shape == (len(paths), 2)
    assert bool(valid.all())

    for idx, (path, mids, is_cl) in enumerate(zip(paths, mids_list, closed_list)):
        ref_anchor = _label_anchor_away_from_arrows(path, list(mids), is_cl)
        assert ref_anchor is not None
        np.testing.assert_allclose(anchors[idx], ref_anchor, rtol=1e-12, atol=1e-12)
