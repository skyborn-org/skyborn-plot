"""Comprehensive tests for NCL-faithful streamlines (Issue #42)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pytest
import skybornplot as plot_module
import xarray as xr
from matplotlib.collections import LineCollection, PolyCollection
from skybornplot import StreamlinePlotSet, streamline

PRESSURE_17 = np.array(
    [
        1000.0,
        925.0,
        850.0,
        700.0,
        600.0,
        500.0,
        400.0,
        300.0,
        250.0,
        200.0,
        150.0,
        100.0,
        70.0,
        50.0,
        30.0,
        20.0,
        10.0,
    ],
    dtype=float,
)


def _hadley_profile_fields(descending_pressure: bool = True):
    """Build a Hadley/Ferrel overturning field on 17 irregular pressure levels."""
    lat = np.linspace(-60.0, 60.0, 49)
    p = PRESSURE_17.copy() if descending_pressure else PRESSURE_17[::-1].copy()
    lat2d, p2d = np.meshgrid(lat, p, indexing="xy")
    log_norm = np.log(1000.0 / p2d) / np.log(1000.0 / 10.0)
    # Two-cell overturning circulation spanning surface to stratosphere.
    v_merid = np.sin(np.pi * lat2d / 30.0) * np.cos(np.pi * log_norm) * 5.0
    omega_disp = -np.cos(np.pi * lat2d / 30.0) * np.sin(np.pi * log_norm) * 5.0
    return lat, p, v_merid, omega_disp


def _extract_shaft_polylines(result: StreamlinePlotSet, ax) -> list[np.ndarray]:
    """Return display-space shaft polylines, excluding 3-vertex open-V arrowheads."""
    segments = [np.asarray(seg, dtype=float) for seg in result.lines.get_segments()]
    if result.arrowstyle == "->":
        # Open-V heads are 3-vertex polylines; longer shafts (>3 pts) or matching
        # endpoints distinguish shafts from 3-vertex arrowheads cleanly.
        shafts = []
        for seg in segments:
            if len(seg) == 3:
                # Open-V head has a sharp apex at index 1 with symmetric small wings.
                d0 = np.hypot(*(seg[1] - seg[0]))
                d1 = np.hypot(*(seg[2] - seg[1]))
                v0 = seg[1] - seg[0]
                v1 = seg[2] - seg[1]
                dot = float(np.dot(v0, v1)) / max(d0 * d1, 1e-12)
                if d0 < 30.0 and d1 < 30.0 and dot < 0.0:
                    continue
            shafts.append(seg)
    else:
        shafts = segments
    return [ax.transData.transform(seg) for seg in shafts if len(seg) >= 2]


def _pair_polyline_dist_and_crossings(ci: np.ndarray, cj: np.ndarray) -> tuple[float, int]:
    """Vectorized exact 2D segment-segment distance and crossing count for (ci, cj)."""
    a0 = ci[:-1, None, :]  # (M, 1, 2)
    a1 = ci[1:, None, :]
    b0 = cj[None, :-1, :]  # (1, N, 2)
    b1 = cj[None, 1:, :]

    da = a1 - a0
    db = b1 - b0

    def _orient(p, q, r):
        return (q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1]) - (q[..., 1] - p[..., 1]) * (
            r[..., 0] - p[..., 0]
        )

    o1 = _orient(a0, a1, b0)
    o2 = _orient(a0, a1, b1)
    o3 = _orient(b0, b1, a0)
    o4 = _orient(b0, b1, a1)
    crossed = ((o1 > 0) & (o2 < 0) | (o1 < 0) & (o2 > 0)) & ((o3 > 0) & (o4 < 0) | (o3 < 0) & (o4 > 0))
    crossings = int(np.count_nonzero(crossed))
    if crossings > 0:
        return 0.0, crossings

    def _pt_seg_sq(p, s0, ds):
        len_sq = np.maximum(ds[..., 0] ** 2 + ds[..., 1] ** 2, 1e-24)
        dot = (p[..., 0] - s0[..., 0]) * ds[..., 0] + (p[..., 1] - s0[..., 1]) * ds[..., 1]
        t = np.clip(dot / len_sq, 0.0, 1.0)
        dx = p[..., 0] - (s0[..., 0] + t * ds[..., 0])
        dy = p[..., 1] - (s0[..., 1] + t * ds[..., 1])
        return dx * dx + dy * dy

    d_sq = np.minimum(
        np.minimum(_pt_seg_sq(a0, b0, db), _pt_seg_sq(a1, b0, db)),
        np.minimum(_pt_seg_sq(b0, a0, da), _pt_seg_sq(b1, a0, da)),
    )
    return float(np.sqrt(np.min(d_sq))), 0


def _min_pairwise_polyline_distance(curves: list[np.ndarray]) -> tuple[float, int]:
    """Return (min_dist_px, crossing_count) across distinct display polylines."""
    bounds = [
        (
            float(np.min(c[:, 0])),
            float(np.max(c[:, 0])),
            float(np.min(c[:, 1])),
            float(np.max(c[:, 1])),
        )
        for c in curves
    ]
    min_dist = float("inf")
    crossings = 0
    for i in range(len(curves)):
        ax0, ax1, ay0, ay1 = bounds[i]
        ci = curves[i]
        if len(ci) < 2:
            continue
        for j in range(i + 1, len(curves)):
            bx0, bx1, by0, by1 = bounds[j]
            if min_dist < float("inf") and (
                ax1 + min_dist < bx0 or bx1 + min_dist < ax0 or ay1 + min_dist < by0 or by1 + min_dist < ay0
            ):
                continue
            cj = curves[j]
            if len(cj) < 2:
                continue
            d, c = _pair_polyline_dist_and_crossings(ci, cj)
            crossings += c
            min_dist = min(min_dist, d)
    return min_dist, crossings


def _count_arrow_heads(result: StreamlinePlotSet) -> int:
    """Count rendered arrowhead primitives across supported arrow styles."""
    if result.arrows:
        total = 0
        for artist in result.arrows:
            if hasattr(artist, "get_paths"):
                total += len(artist.get_paths())
            elif hasattr(artist, "get_segments"):
                total += len(artist.get_segments())
        return total

    # Open-V ("->") or open-chevron heads stored inside result.lines
    count = 0
    for seg in result.lines.get_segments():
        arr = np.asarray(seg, dtype=float)
        if len(arr) in (3, 4):
            d0 = float(np.hypot(*(arr[1] - arr[0])))
            d1 = float(np.hypot(*(arr[2] - arr[1])))
            if d0 < 40.0 and d1 < 40.0:
                count += 1
    return count


class TestPublicExportsAndCallStyles:
    """Verify public facade exports and all 4 call styles plus xarray support."""

    def test_package_exports_streamline_surface(self):
        assert plot_module.streamline is streamline
        assert plot_module.StreamlinePlotSet is StreamlinePlotSet
        assert "streamline" in plot_module.__all__
        assert "StreamlinePlotSet" in plot_module.__all__

    def test_all_four_call_styles_and_xarray_coords(self):
        x = np.linspace(-10.0, 10.0, 19)
        y = np.linspace(-8.0, 8.0, 15)
        xx, yy = np.meshgrid(x, y, indexing="xy")
        u = -yy + 2.0
        v = xx * 0.5
        temp = 280.0 + 0.5 * xx - 0.8 * yy

        fig1, ax1 = plt.subplots(figsize=(5, 4))
        fig2, ax2 = plt.subplots(figsize=(5, 4))
        fig3, ax3 = plt.subplots(figsize=(5, 4))
        fig4, ax4 = plt.subplots(figsize=(5, 4))
        try:
            # 1. (ax, x, y, u, v)
            st1 = streamline(ax1, x, y, u, v, density=1.0)
            # 2. (x, y, u, v, ax=ax)
            st2 = streamline(x, y, u, v, ax=ax2, density=1.0)
            # 3. (x, y, u, v) using plt.gca()
            plt.sca(ax3)
            st3 = streamline(x, y, u, v, density=1.0)

            for st in (st1, st2, st3):
                assert isinstance(st, StreamlinePlotSet)
                assert isinstance(st.lines, LineCollection)
                assert len(st.lines.get_segments()) > 0

            np.testing.assert_allclose(
                st1.lines.get_segments()[0],
                st2.lines.get_segments()[0],
                rtol=1e-12,
                atol=1e-12,
            )
            np.testing.assert_allclose(
                st1.lines.get_segments()[0],
                st3.lines.get_segments()[0],
                rtol=1e-12,
                atol=1e-12,
            )

            # 4. (ds, x=..., y=..., u=..., v=..., isel=...) with descending coords
            #    and transposed (lon, lat) DataArray dim order + DataArray scalar c=
            ds = xr.Dataset(
                {
                    "u": (
                        ["time", "lon", "lat"],
                        np.stack([u.T[::-1, ::-1]] * 2, axis=0),
                    ),
                    "v": (
                        ["time", "lon", "lat"],
                        np.stack([v.T[::-1, ::-1]] * 2, axis=0),
                    ),
                    "temp": (
                        ["time", "lon", "lat"],
                        np.stack([temp.T[::-1, ::-1]] * 2, axis=0),
                    ),
                },
                coords={
                    "time": [0, 1],
                    "lon": x[::-1],
                    "lat": y[::-1],
                },
            )
            st_ds = streamline(
                ds,
                x="lon",
                y="lat",
                u="u",
                v="v",
                ax=ax4,
                isel={"time": 1},
                c=ds["temp"],
                cmap="viridis",
                density=1.0,
            )
            assert isinstance(st_ds, StreamlinePlotSet)
            assert len(st_ds.lines.get_segments()) > 0
            arr = np.asarray(st_ds.lines.get_array(), dtype=float)
            assert np.all(np.isfinite(arr))
            assert float(np.min(arr)) >= float(np.min(temp)) - 1.0
            assert float(np.max(arr)) <= float(np.max(temp)) + 1.0

            st1.remove()
            st_ref = streamline(ax1, x, y, u, v, c=temp, cmap="viridis", density=1.0)
            assert len(st_ds.lines.get_segments()) == len(st_ref.lines.get_segments())
        finally:
            plt.close(fig1)
            plt.close(fig2)
            plt.close(fig3)
            plt.close(fig4)


class TestIrregularLogPressureVerticalProfile:
    """Test native irregular 17-level pressure coordinates and log-p inversion."""

    @pytest.mark.parametrize("descending", [True, False])
    def test_irregular_17_level_log_pressure_no_resampling_and_uniform_spacing(self, descending):
        lat, p, v_merid, omega_disp = _hadley_profile_fields(descending_pressure=descending)

        fig, ax = plt.subplots(figsize=(6, 4.5), dpi=120)
        try:
            ax.set_yscale("log")
            ax.set_ylim(10.0, 1000.0)
            ax.invert_yaxis()
            st = streamline(
                ax,
                lat,
                p,
                v_merid,
                omega_disp,
                map_direction=False,
                density=1.2,
                color="magnitude",
                cmap="viridis",
            )
            fig.canvas.draw()

            segs = st.lines.get_segments()
            assert len(segs) > 0
            all_y = np.concatenate([np.asarray(s)[:, 1] for s in segs])
            # Streamlines must span from lower troposphere (<= 1000, >= 500 hPa)
            # all the way into the stratosphere (<= 60 hPa).
            assert float(np.max(all_y)) >= 500.0
            assert float(np.min(all_y)) <= 60.0

            # Viewport uniformity: upper half (stratosphere ~10..100 hPa) and
            # lower half (troposphere ~100..1000 hPa) should both be well-populated
            # in display pixel coordinates.
            shafts = _extract_shaft_polylines(st, ax)
            assert len(shafts) >= 6
            disp_pts = np.vstack(shafts)
            y_mid = 0.5 * (float(ax.bbox.y0) + float(ax.bbox.y1))
            n_lower = int(np.sum(disp_pts[:, 1] < y_mid))
            n_upper = int(np.sum(disp_pts[:, 1] >= y_mid))
            assert n_lower > 20
            assert n_upper > 20
            ratio = min(n_lower, n_upper) / max(n_lower, n_upper)
            assert ratio > 0.35
        finally:
            plt.close(fig)

    def test_descending_and_ascending_pressure_produce_identical_streamlines(self):
        lat_d, p_d, u_d, v_d = _hadley_profile_fields(descending_pressure=True)
        lat_a, p_a, u_a, v_a = _hadley_profile_fields(descending_pressure=False)

        fig1, ax1 = plt.subplots(figsize=(6, 4))
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        try:
            for ax in (ax1, ax2):
                ax.set_yscale("log")
                ax.set_ylim(1000.0, 10.0)

            st_d = streamline(ax1, lat_d, p_d, u_d, v_d, map_direction=False, density=1.0)
            st_a = streamline(ax2, lat_a, p_a, u_a, v_a, map_direction=False, density=1.0)

            segs_d = st_d.lines.get_segments()
            segs_a = st_a.lines.get_segments()
            assert len(segs_d) == len(segs_a) > 0
            for sd, sa in zip(segs_d, segs_a, strict=True):
                np.testing.assert_allclose(sd, sa, rtol=1e-12, atol=1e-12)
        finally:
            plt.close(fig1)
            plt.close(fig2)

    def test_map_direction_false_vs_true_and_ncl_preset_profile(self):
        lat = np.linspace(-40.0, 40.0, 21)
        p = PRESSURE_17.copy()
        # Constant positive (u=1, v=1) field in viewport vs data coords.
        u = np.ones((len(p), len(lat)), dtype=float)
        v = np.ones((len(p), len(lat)), dtype=float)
        seed = np.array([[0.0, 200.0]], dtype=float)

        fig1, ax1 = plt.subplots(figsize=(5, 5), dpi=100)
        fig2, ax2 = plt.subplots(figsize=(5, 5), dpi=100)
        fig3, ax3 = plt.subplots(figsize=(5, 5), dpi=100)
        try:
            for ax in (ax1, ax2, ax3):
                ax.set_yscale("log")
                ax.set_ylim(1000.0, 10.0)

            st_vp = streamline(
                ax1,
                lat,
                p,
                u,
                v,
                start_points=seed,
                integration_direction="forward",
                map_direction=False,
            )
            st_jac = streamline(
                ax2,
                lat,
                p,
                u,
                v,
                start_points=seed,
                integration_direction="forward",
                map_direction=True,
            )
            st_preset = streamline(
                ax3,
                lat,
                p,
                u,
                v,
                start_points=seed,
                integration_direction="forward",
                ncl_preset="profile",
            )
            fig1.canvas.draw()
            fig2.canvas.draw()
            fig3.canvas.draw()

            # map_direction=False moves upward (+dy_px) at atan2(1, 1) = +45 deg
            shaft_vp = _extract_shaft_polylines(st_vp, ax1)[0]
            delta_vp = shaft_vp[-1] - shaft_vp[0]
            assert delta_vp[0] > 10.0
            assert delta_vp[1] > 10.0
            angle_vp = float(np.arctan2(delta_vp[1], delta_vp[0]))
            assert angle_vp == pytest.approx(np.pi / 4.0, abs=0.08)

            # map_direction=True transforms dp/dt = +1 through inverted log-p Jacobian,
            # so increasing pressure points DOWNWARD in display space (-dy_px).
            shaft_jac = _extract_shaft_polylines(st_jac, ax2)[0]
            delta_jac = shaft_jac[-1] - shaft_jac[0]
            assert delta_jac[0] > 10.0
            assert delta_jac[1] < -1.0

            # ncl_preset="profile" defaults map_direction=False when omitted
            shaft_preset = _extract_shaft_polylines(st_preset, ax3)[0]
            np.testing.assert_allclose(shaft_preset, shaft_vp, rtol=1e-6, atol=1e-3)

            # Explicit map_direction=True overrides ncl_preset="profile" default
            st_override = streamline(
                ax3,
                lat,
                p,
                u,
                v,
                start_points=seed,
                integration_direction="forward",
                ncl_preset="profile",
                map_direction=True,
            )
            shaft_override = _extract_shaft_polylines(st_override, ax3)[0]
            delta_override = shaft_override[-1] - shaft_override[0]
            assert delta_override[1] < -1.0
        finally:
            plt.close(fig1)
            plt.close(fig2)
            plt.close(fig3)


class TestNCLAlgorithmicParity:
    """Verify Bessel vs linear interp, NaN fallback, spacing, stagnation, and arrows."""

    def test_bessel_vs_linear_interpolation_and_invalid_raises(self):
        x = np.linspace(-4.0, 4.0, 11)
        y = np.linspace(-4.0, 4.0, 11)
        xx, yy = np.meshgrid(x, y, indexing="xy")
        # Curved nonlinear field where 16-pt Bessel diverges from bilinear
        u = np.cos(0.65 * yy) + 0.15 * xx**2 + 1.5
        v = np.sin(0.65 * xx) - 0.15 * yy**2
        seeds = np.array([[-2.2, -1.7], [0.3, 1.4]], dtype=float)

        fig1, ax1 = plt.subplots(figsize=(5, 5))
        fig2, ax2 = plt.subplots(figsize=(5, 5))
        try:
            st_bessel = streamline(ax1, x, y, u, v, start_points=seeds, interpolation="bessel")
            st_linear = streamline(ax2, x, y, u, v, start_points=seeds, interpolation="linear")
            shaft_b = _extract_shaft_polylines(st_bessel, ax1)[0]
            shaft_l = _extract_shaft_polylines(st_linear, ax2)[0]
            assert len(shaft_b) > 5 and len(shaft_l) > 5
            # End points diverge noticeably between higher-order Bessel and bilinear
            end_diff = float(np.hypot(*(shaft_b[-1] - shaft_l[-1])))
            assert end_diff > 0.5

            with pytest.raises(ValueError, match="interpolation"):
                streamline(ax1, x, y, u, v, interpolation="cubic")
        finally:
            plt.close(fig1)
            plt.close(fig2)

    def test_nan_and_masked_cell_bilinear_fallback_and_stopping(self):
        x = np.linspace(0.0, 10.0, 11)
        y = np.linspace(0.0, 10.0, 11)
        u = np.full((11, 11), 2.0, dtype=float)
        v = np.full((11, 11), 0.2, dtype=float)
        # Mask out a central 3x3 block [4..6, 4..6]
        u_nan = u.copy()
        v_nan = v.copy()
        u_nan[4:7, 4:7] = np.nan
        v_nan[4:7, 4:7] = np.nan

        u_ma = np.ma.masked_invalid(u_nan)
        v_ma = np.ma.masked_invalid(v_nan)

        fig1, ax1 = plt.subplots(figsize=(5, 5))
        fig2, ax2 = plt.subplots(figsize=(5, 5))
        try:
            st_nan = streamline(ax1, x, y, u_nan, v_nan, density=1.2)
            st_ma = streamline(ax2, x, y, u_ma, v_ma, density=1.2)

            segs_nan = st_nan.lines.get_segments()
            segs_ma = st_ma.lines.get_segments()
            assert len(segs_nan) == len(segs_ma) > 0
            for sn, sm in zip(segs_nan, segs_ma, strict=True):
                assert np.all(np.isfinite(sn))
                np.testing.assert_allclose(sn, sm, rtol=1e-12, atol=1e-12)
                # No streamline vertex may enter the masked interior [4.1, 5.9]^2
                inside = (sn[:, 0] > 4.1) & (sn[:, 0] < 5.9) & (sn[:, 1] > 4.1) & (sn[:, 1] < 5.9)
                assert not np.any(inside)
        finally:
            plt.close(fig1)
            plt.close(fig2)

    def test_no_crossing_lines_and_min_line_spacing_respected(self):
        x = np.linspace(-10.0, 10.0, 31)
        y = np.linspace(-10.0, 10.0, 31)
        xx, yy = np.meshgrid(x, y, indexing="xy")
        # Confluent jet + twin vortex where naive streamlines tend to bunch/cross
        u = 5.0 * np.exp(-0.05 * yy**2) - 2.0 * (yy - 3.0) * np.exp(
            -0.1 * ((xx + 2.0) ** 2 + (yy - 3.0) ** 2)
        )
        v = -1.2 * yy * np.exp(-0.05 * xx**2) + 2.0 * (xx + 2.0) * np.exp(
            -0.1 * ((xx + 2.0) ** 2 + (yy - 3.0) ** 2)
        )

        fig, ax = plt.subplots(figsize=(6, 6), dpi=100)
        try:
            spacing_frac = 0.04
            st = streamline(
                ax,
                x,
                y,
                u,
                v,
                min_line_spacing=spacing_frac,
                arrowstyle="-|>",
            )
            fig.canvas.draw()
            shafts = _extract_shaft_polylines(st, ax)
            assert len(shafts) >= 8
            min_dist_px, crossings = _min_pairwise_polyline_distance(shafts)
            assert crossings == 0, f"Detected {crossings} crossing streamline pairs"
            expected_px = spacing_frac * float(ax.bbox.width)
            assert min_dist_px >= 0.45 * expected_px
        finally:
            plt.close(fig)

    def test_stagnation_and_vortex_termination_controls(self):
        x = np.linspace(-6.0, 6.0, 25)
        y = np.linspace(-6.0, 6.0, 25)
        xx, yy = np.meshgrid(x, y, indexing="xy")
        # Inward spiral into origin stagnation point
        u = -0.15 * xx - yy
        v = xx - 0.15 * yy
        seeds = np.array([[2.5, 0.0]], dtype=float)

        fig1, ax1 = plt.subplots(figsize=(5, 5))
        fig2, ax2 = plt.subplots(figsize=(5, 5))
        try:
            st_relaxed = streamline(
                ax1,
                x,
                y,
                u,
                v,
                start_points=seeds,
                min_step_factor=1.0,
                length_check_count=40,
            )
            st_strict = streamline(
                ax2,
                x,
                y,
                u,
                v,
                start_points=seeds,
                min_step_factor=8.0,
                length_check_count=8,
            )
            shaft_rel = _extract_shaft_polylines(st_relaxed, ax1)[0]
            shaft_str = _extract_shaft_polylines(st_strict, ax2)[0]
            len_rel = float(np.sum(np.hypot(*np.diff(shaft_rel, axis=0).T)))
            len_str = float(np.sum(np.hypot(*np.diff(shaft_str, axis=0).T)))
            assert len_rel > 0.0 and len_str > 0.0
            assert len_str <= len_rel
        finally:
            plt.close(fig1)
            plt.close(fig2)

    @pytest.mark.parametrize("arrowstyle", ["->", "-|>", "swept"])
    def test_arrowstyle_variants_and_zero_stray_heads(self, arrowstyle):
        x = np.linspace(0.0, 10.0, 15)
        y = np.linspace(0.0, 10.0, 15)
        u = np.full((15, 15), 4.0, dtype=float)
        v = np.sin(np.linspace(0.0, np.pi, 15))[:, None] * np.ones((1, 15))

        fig1, ax1 = plt.subplots(figsize=(5, 4))
        fig2, ax2 = plt.subplots(figsize=(5, 4))
        try:
            st = streamline(
                ax1,
                x,
                y,
                u,
                v,
                arrowstyle=arrowstyle,
                min_arrow_spacing=0.15,
                density=1.0,
            )
            fig1.canvas.draw()
            assert _count_arrow_heads(st) > 0
            if arrowstyle in ("-|>", "swept"):
                assert len(st.arrows) == 1
                assert isinstance(st.arrows[0], PolyCollection)
                paths = st.arrows[0].get_paths()
                assert len(paths) > 0
                expected_nverts = 4 if arrowstyle == "-|>" else 5
                # Matplotlib closed PolyCollection paths close back to vertex 0
                assert all(len(p.vertices) in (expected_nverts, expected_nverts - 1) for p in paths)
            elif arrowstyle == "->":
                assert st.arrows == ()

            # All-filtered / zero-field must emit ZERO stray arrowheads
            st_empty = streamline(
                ax2,
                x,
                y,
                u,
                v,
                arrowstyle=arrowstyle,
                min_magnitude=100.0,
            )
            assert len(st_empty.lines.get_segments()) == 0
            assert _count_arrow_heads(st_empty) == 0
        finally:
            plt.close(fig1)
            plt.close(fig2)

    def test_arrow_spacing_and_arrow_stride_control_density(self):
        x = np.linspace(0.0, 20.0, 25)
        y = np.linspace(0.0, 10.0, 13)
        u = np.full((13, 25), 5.0, dtype=float)
        v = np.zeros_like(u)
        seeds = np.array([[10.0, 5.0]], dtype=float)

        fig1, ax1 = plt.subplots(figsize=(6, 4))
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        fig3, ax3 = plt.subplots(figsize=(6, 4))
        try:
            st_dense = streamline(
                ax1,
                x,
                y,
                u,
                v,
                start_points=seeds,
                arrowstyle="-|>",
                min_arrow_spacing=0.08,
            )
            st_sparse = streamline(
                ax2,
                x,
                y,
                u,
                v,
                start_points=seeds,
                arrowstyle="-|>",
                min_arrow_spacing=0.35,
            )
            assert _count_arrow_heads(st_dense) > _count_arrow_heads(st_sparse) >= 1

            st_dense.remove()
            st_stride1 = streamline(ax1, x, y, u, v, start_points=seeds, arrowstyle="-|>", arrow_stride=1)
            st_stride4 = streamline(ax3, x, y, u, v, start_points=seeds, arrowstyle="-|>", arrow_stride=4)
            assert _count_arrow_heads(st_stride1) >= _count_arrow_heads(st_stride4) >= 1
        finally:
            plt.close(fig1)
            plt.close(fig2)
            plt.close(fig3)

    def test_start_points_and_integration_direction_modes(self):
        x = np.linspace(0.0, 10.0, 15)
        y = np.linspace(0.0, 10.0, 15)
        xx, _ = np.meshgrid(x, y, indexing="xy")
        u = np.ones((15, 15), dtype=float) * 3.0
        v = 0.5 * np.cos(0.4 * xx)
        seeds = np.array([[5.0, 5.0]], dtype=float)

        fig, (ax_b, ax_f, ax_bk) = plt.subplots(1, 3, figsize=(12, 4))
        try:
            st_both = streamline(
                ax_b,
                x,
                y,
                u,
                v,
                start_points=seeds,
                integration_direction="both",
                arrowstyle="-|>",
            )
            st_fwd = streamline(
                ax_f,
                x,
                y,
                u,
                v,
                start_points=seeds,
                integration_direction="forward",
                arrowstyle="-|>",
            )
            st_bwd = streamline(
                ax_bk,
                x,
                y,
                u,
                v,
                start_points=seeds,
                integration_direction="backward",
                arrowstyle="-|>",
            )

            # "both" splices upstream + downstream into ONE single shaft polyline
            segs_both = st_both.lines.get_segments()
            segs_fwd = st_fwd.lines.get_segments()
            segs_bwd = st_bwd.lines.get_segments()
            assert len(segs_both) == 1
            assert len(segs_fwd) == 1
            assert len(segs_bwd) == 1

            pts_both = np.asarray(segs_both[0])
            pts_fwd = np.asarray(segs_fwd[0])
            pts_bwd = np.asarray(segs_bwd[0])

            assert float(np.min(pts_both[:, 0])) < 3.0
            assert float(np.max(pts_both[:, 0])) > 7.0
            assert float(np.min(pts_fwd[:, 0])) >= 5.0 - 1e-6
            assert float(np.max(pts_fwd[:, 0])) > 7.0
            assert float(np.max(pts_bwd[:, 0])) <= 5.0 + 1e-6
            assert float(np.min(pts_bwd[:, 0])) < 3.0
        finally:
            plt.close(fig)


class TestColoringStyleAndBounds:
    """Verify coloring modes, colorbar compatibility, aliases, polar, and bounds."""

    def test_magnitude_scalar_and_color_along_curve_plus_colorbar(self):
        x = np.linspace(-4.0, 4.0, 21)
        y = np.linspace(-4.0, 4.0, 21)
        xx, yy = np.meshgrid(x, y, indexing="xy")
        u = -yy + 1.0
        v = xx + 0.5
        scalar = 2.0 * xx + yy

        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13, 4))
        try:
            # Per-segment coloring along curve with "magnitude" + immediate colorbar
            st_mag = streamline(
                ax1,
                x,
                y,
                u,
                v,
                color="magnitude",
                cmap="viridis",
                color_along_curve=True,
                arrowstyle="-|>",
            )
            cbar = fig.colorbar(st_mag.lines, ax=ax1)
            assert cbar is not None
            arr_mag = np.asarray(st_mag.lines.get_array(), dtype=float)
            assert len(arr_mag) == len(st_mag.lines.get_segments())
            assert np.ptp(arr_mag) > 1.0

            # 2D scalar array with explicit norm + color_along_curve=True vs False
            norm = mcolors.Normalize(vmin=-8.0, vmax=8.0)
            seeds = np.array([[0.0, 2.0]], dtype=float)
            st_seg = streamline(
                ax2,
                x,
                y,
                u,
                v,
                c=scalar,
                cmap="plasma",
                norm=norm,
                start_points=seeds,
                color_along_curve=True,
                arrowstyle="-|>",
            )
            st_uni = streamline(
                ax3,
                x,
                y,
                u,
                v,
                c=scalar,
                cmap="plasma",
                vmin=-8.0,
                vmax=8.0,
                start_points=seeds,
                color_along_curve=False,
                arrowstyle="-|>",
            )
            # Per-segment mode splits one curve into 2-point segments with scalars
            assert len(st_seg.lines.get_segments()) > 3
            assert np.ptp(st_seg.lines.get_array()) > 0.5
            # Uniform mode keeps 1 polyline per curve with 1 scalar entry
            assert len(st_uni.lines.get_segments()) == 1
            assert len(st_uni.lines.get_array()) == 1
        finally:
            plt.close(fig)

    @pytest.mark.parametrize("arrowstyle", ["->", "-|>"])
    def test_streamline_plot_set_direct_colorbar_and_scalarmappable_forwarding(self, arrowstyle):
        """fig.colorbar(st, ax=ax) and ScalarMappable methods work directly on StreamlinePlotSet."""
        from matplotlib.collections import PolyCollection

        from skybornplot._split_axes import _extract_mappable_target

        x = np.linspace(-4.0, 4.0, 21)
        y = np.linspace(-4.0, 4.0, 21)
        xx, yy = np.meshgrid(x, y, indexing="xy")
        u = -yy + 1.0
        v = xx + 0.5

        fig, ax = plt.subplots(figsize=(6, 4), dpi=100)
        try:
            st = streamline(
                ax,
                x,
                y,
                u,
                v,
                color="magnitude",
                cmap="plasma",
                vmin=0.0,
                vmax=6.0,
                color_along_curve=True,
                arrowstyle=arrowstyle,
            )

            assert _extract_mappable_target(st, require_array=True) == (st, st.lines)
            cb = fig.colorbar(st, ax=ax)
            assert st.colorbar is cb
            assert st.lines.colorbar is cb
            assert st.callbacks is st.lines.callbacks
            assert st.callbacksSM is st.lines.callbacks
            assert cb.cmap.name == "plasma"
            assert st.cmap.name == "plasma"
            assert st.get_cmap().name == "plasma"
            assert st.get_clim() == pytest.approx((0.0, 6.0))
            assert st.norm is st.lines.norm
            assert st.get_norm() is st.lines.norm
            arr = st.get_array()
            assert arr is not None
            np.testing.assert_array_equal(arr, st.lines.get_array())
            np.testing.assert_allclose(st.to_rgba(3.0), st.lines.to_rgba(3.0))

            filled_heads = next((a for a in st.arrows if isinstance(a, PolyCollection)), None)
            before_head_fc = (
                np.asarray(filled_heads.get_facecolor()).copy() if filled_heads is not None else None
            )

            st.set_clim(1.0, 5.0)
            assert st.get_clim() == pytest.approx((1.0, 5.0))
            assert st.lines.get_clim() == pytest.approx((1.0, 5.0))
            assert cb.mappable.get_clim() == pytest.approx((1.0, 5.0))
            if filled_heads is not None:
                after_clim_fc = np.asarray(filled_heads.get_facecolor()).copy()
                assert not np.allclose(before_head_fc, after_clim_fc)
                expected_clim_fc = st.to_rgba(
                    filled_heads._skyborn_head_scalars,
                    alpha=getattr(filled_heads, "_skyborn_head_alpha", None),
                )
                np.testing.assert_allclose(after_clim_fc, expected_clim_fc)

            st.set_cmap("viridis")
            assert st.cmap.name == "viridis"
            assert st.lines.get_cmap().name == "viridis"
            if filled_heads is not None:
                after_cmap_fc = np.asarray(filled_heads.get_facecolor()).copy()
                expected_cmap_fc = st.to_rgba(
                    filled_heads._skyborn_head_scalars,
                    alpha=getattr(filled_heads, "_skyborn_head_alpha", None),
                )
                np.testing.assert_allclose(after_cmap_fc, expected_cmap_fc)

            new_norm = mcolors.Normalize(vmin=0.5, vmax=4.5)
            st.set_norm(new_norm)
            assert st.norm is new_norm
            assert st.lines.norm is new_norm
            assert st.get_clim() == pytest.approx((0.5, 4.5))
            if filled_heads is not None:
                after_norm_fc = np.asarray(filled_heads.get_facecolor()).copy()
                expected_norm_fc = st.to_rgba(
                    filled_heads._skyborn_head_scalars,
                    alpha=getattr(filled_heads, "_skyborn_head_alpha", None),
                )
                np.testing.assert_allclose(after_norm_fc, expected_norm_fc)
        finally:
            plt.close(fig)

    def test_streamline_uniform_color_colorbar_and_none_lines_fallback(self):
        """Uniform-color StreamlinePlotSet has no array; lines=None falls back safely."""
        from skybornplot._core.result import StreamlinePlotSet
        from skybornplot._split_axes import _extract_mappable_target

        x = np.linspace(0.0, 6.0, 9)
        y = np.linspace(0.0, 6.0, 9)
        u = np.ones((9, 9), dtype=float) * 2.0
        v = np.ones((9, 9), dtype=float) * 0.5

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 4), dpi=100)
        try:
            st1 = streamline(ax1, x, y, u, v, color="steelblue", arrowstyle="-|>")
            st2 = streamline(ax2, x, y, u, v, color="steelblue", arrowstyle="-|>")
            assert st1.get_array() is None
            assert _extract_mappable_target(st1, require_array=True) is None
            try:
                cb_lines = fig.colorbar(st1.lines, ax=ax1)
            except TypeError as exc:
                with pytest.raises(TypeError, match="set_array"):
                    fig.colorbar(st2, ax=ax2)
                assert "set_array" in str(exc)
            else:
                cb_result = fig.colorbar(st2, ax=ax2)
                assert cb_result.cmap.name == cb_lines.cmap.name
                assert cb_result.mappable.get_clim() == cb_lines.mappable.get_clim()
        finally:
            plt.close(fig)

        fallback_norm = mcolors.Normalize(vmin=0.0, vmax=10.0)
        none_st = StreamlinePlotSet(
            lines=None,
            arrows=(),
            resolution=0.0,
            magnitude=np.ones((2, 2)),
            zorder=1,
            transform=None,
            axes=None,
            linewidth=1.0,
            color="steelblue",
            cmap="magma",
            norm=fallback_norm,
            arrowsize=1.0,
            arrowstyle="-|>",
            start_points=None,
            integration_direction="both",
        )
        assert none_st.cmap == "magma"
        assert none_st.get_cmap() == "magma"
        assert none_st.norm is fallback_norm
        assert none_st.get_norm() is fallback_norm
        assert none_st.colorbar is None

    def test_matplotlib_aliases_and_conflicting_kwargs_validation(self):
        x = np.linspace(0.0, 6.0, 9)
        y = np.linspace(0.0, 6.0, 9)
        u = np.ones((9, 9), dtype=float) * 2.0
        v = np.ones((9, 9), dtype=float) * 0.5
        scalar = np.outer(np.linspace(1.0, 5.0, 9), np.ones(9))

        fig, ax = plt.subplots(figsize=(5, 4))
        try:
            st = streamline(
                ax,
                x,
                y,
                u,
                v,
                c=scalar,
                linewidths=2.2,
                alpha=0.65,
                zorder=4,
                rasterized=True,
                facecolors="gold",
                edgecolors="navy",
                arrowstyle="-|>",
            )
            assert st.lines.get_alpha() == pytest.approx(0.65)
            assert st.lines.get_zorder() == 4
            assert st.lines.get_rasterized() is True
            assert np.allclose(st.lines.get_linewidth(), 2.2)

            with pytest.raises(ValueError, match=r"c.*color|color.*c"):
                streamline(ax, x, y, u, v, color="k", c=scalar)
            with pytest.raises(ValueError, match="linewidth"):
                streamline(ax, x, y, u, v, linewidth=1.0, linewidths=2.0)
            with pytest.raises(ValueError, match="norm"):
                streamline(ax, x, y, u, v, c=scalar, norm=mcolors.Normalize(), vmin=0.0)
        finally:
            plt.close(fig)

    def test_polar_mode_and_magnitude_bounds_and_zero_field_label(self):
        x = np.linspace(0.0, 6.0, 11)
        y = np.linspace(0.0, 6.0, 11)
        xx, yy = np.meshgrid(x, y, indexing="xy")
        speed = 2.0 + 0.4 * xx + 0.2 * yy
        angle_deg = 20.0 * xx - 10.0 * yy
        rad = np.deg2rad(angle_deg)
        u_cart = speed * np.cos(rad)
        v_cart = speed * np.sin(rad)

        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12, 4))
        try:
            st_polar = streamline(ax1, x, y, speed, angle_deg, polar=True, density=1.0)
            st_cart = streamline(ax2, x, y, u_cart, v_cart, polar=False, density=1.0)
            segs_p = st_polar.lines.get_segments()
            segs_c = st_cart.lines.get_segments()
            assert len(segs_p) == len(segs_c) > 0
            for sp, sc in zip(segs_p, segs_c, strict=True):
                np.testing.assert_allclose(sp, sc, rtol=1e-11, atol=1e-11)

            # Negative polar speed must be masked
            spd_neg = speed.copy()
            spd_neg[0, 0] = -1.0
            st_neg = streamline(ax3, x, y, spd_neg, angle_deg, polar=True)
            assert np.isnan(st_neg.magnitude[0, 0])

            # min_magnitude / max_magnitude + zero_field_label
            st_zero = streamline(
                ax3,
                x,
                y,
                np.full_like(u_cart, 2.0),
                np.zeros_like(v_cart),
                min_magnitude=5.0,
                zero_field_label="CALM",
            )
            assert len(st_zero.lines.get_segments()) == 0
            assert st_zero.zero_field_text is not None
            assert st_zero.zero_field_text.get_text() == "CALM"
            st_zero.remove()

            # max_magnitude filters strong region cleanly
            st_capped = streamline(
                ax3,
                x,
                y,
                np.full_like(u_cart, 20.0),
                np.zeros_like(v_cart),
                max_magnitude=5.0,
                zero_field_label=True,
            )
            assert len(st_capped.lines.get_segments()) == 0
            assert st_capped.zero_field_text is not None
            assert st_capped.zero_field_text.get_text() == "ZERO FIELD"

            with pytest.raises(ValueError, match="min_magnitude"):
                streamline(ax3, x, y, u_cart, v_cart, min_magnitude=-0.5)
            with pytest.raises(ValueError, match=r"min_magnitude.*max_magnitude"):
                streamline(ax3, x, y, u_cart, v_cart, min_magnitude=5.0, max_magnitude=2.0)
        finally:
            plt.close(fig)

    def test_zero_field_label_dynamic_pan_lifecycle(self):
        x = np.linspace(0.0, 6.0, 9)
        y = np.linspace(0.0, 6.0, 9)
        u = np.zeros((9, 9), dtype=float)
        u[:, :4] = 3.5
        v = np.zeros((9, 9), dtype=float)

        fig, ax = plt.subplots(figsize=(5, 4))
        try:
            st = streamline(ax, x, y, u, v, min_magnitude=1.0, zero_field_label=True)
            fig.canvas.draw()
            assert len(st.lines.get_segments()) > 0
            assert st.zero_field_text is None

            # Pan into zero-only region [3.5, 6.0]
            ax.set_xlim(3.5, 6.0)
            fig.canvas.draw()
            assert len(st.lines.get_segments()) == 0
            assert st.zero_field_text is not None
            assert st.zero_field_text.get_text() == "ZERO FIELD"

            # Pan back to full domain [0.0, 6.0]
            ax.set_xlim(0.0, 6.0)
            fig.canvas.draw()
            assert len(st.lines.get_segments()) > 0
            assert st.zero_field_text is None
        finally:
            plt.close(fig)


class TestCartopyGeoAxesParity:
    """Test Cartopy projections, cyclic wrapping, seam splitting, and curvilinear."""

    @pytest.mark.parametrize("closed", [False, True])
    def test_plate_carree_cyclic_and_split_seam_no_streaks(self, closed):
        ccrs = pytest.importorskip("cartopy.crs")

        lon = np.linspace(0.0, 360.0, 73) if closed else np.arange(0.0, 360.0, 2.5)
        lat = np.linspace(-70.0, 70.0, 29)
        lon2d, lat2d = np.meshgrid(lon, lat, indexing="xy")
        u = 10.0 * np.cos(np.deg2rad(lat2d))
        v = 2.5 * np.sin(np.deg2rad(2.0 * lon2d))

        fig = plt.figure(figsize=(8, 4))
        ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree(central_longitude=180.0))
        ax.set_global()
        try:
            st = streamline(
                ax,
                lon,
                lat,
                u,
                v,
                transform=ccrs.PlateCarree(),
                cyclic=True,
                density=1.1,
            )
            fig.canvas.draw()
            segs = st.lines.get_segments()
            assert len(segs) > 0
            for seg in segs:
                arr = np.asarray(seg, dtype=float)
                jumps = np.hypot(np.diff(arr[:, 0]), np.diff(arr[:, 1]))
                assert np.all(jumps < 50.0), f"PlateCarree seam streak: {jumps.max()}"
        finally:
            plt.close(fig)

    def test_robinson_direct_transform_seam_split_and_cos_lat_polar_guard(self):
        ccrs = pytest.importorskip("cartopy.crs")

        lon = np.arange(0.0, 360.0, 5.0)
        lat = np.linspace(-90.0, 90.0, 37)
        lon2d, lat2d = np.meshgrid(lon, lat, indexing="xy")
        u = 12.0 * np.cos(np.deg2rad(lat2d)) + 2.0
        v = 4.0 * np.sin(np.deg2rad(2.0 * lon2d))

        fig = plt.figure(figsize=(8, 4.5), dpi=120)
        ax = fig.add_subplot(1, 1, 1, projection=ccrs.Robinson())
        ax.set_global()
        try:
            st = streamline(
                ax,
                lon,
                lat,
                u,
                v,
                transform=ccrs.PlateCarree(),
                cyclic=True,
                color="magnitude",
                cmap="viridis",
                density=1.0,
            )
            fig.canvas.draw()
            segs = st.lines.get_segments()
            assert len(segs) > 0
            arr = np.asarray(st.lines.get_array(), dtype=float)
            assert np.all(np.isfinite(arr))

            # Verify no horizontal cross-map streaks across the antimeridian seam
            map_width = float(ax.projection.x_limits[1] - ax.projection.x_limits[0])
            for seg in segs:
                pts = np.asarray(seg, dtype=float)
                assert np.all(np.isfinite(pts))
                jumps = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
                assert np.all(jumps < 0.15 * map_width), f"Robinson seam streak detected: {jumps.max()}"
        finally:
            plt.close(fig)

        # Verify geographic cos(lat) direction scaling at high latitude (65N) vs
        # map_direction=False (pure viewport slope) with explicit polar guard near 90N.
        lat_hi = np.linspace(55.0, 90.0, 15)
        lon_hi = np.linspace(-60.0, 60.0, 25)
        u_hi = np.full((len(lat_hi), len(lon_hi)), 10.0, dtype=float)
        v_hi = np.full((len(lat_hi), len(lon_hi)), 5.0, dtype=float)
        seed_hi = np.array([[0.0, 65.0]], dtype=float)

        fig_cos, (ax_geo, ax_vp) = plt.subplots(
            1, 2, figsize=(10, 4.5), subplot_kw={"projection": ccrs.PlateCarree()}
        )
        ax_geo.set_extent([-60.0, 60.0, 55.0, 90.0], crs=ccrs.PlateCarree())
        ax_vp.set_extent([-60.0, 60.0, 55.0, 90.0], crs=ccrs.PlateCarree())
        try:
            st_geo = streamline(
                ax_geo,
                lon_hi,
                lat_hi,
                u_hi,
                v_hi,
                transform=ccrs.PlateCarree(),
                start_points=seed_hi,
                integration_direction="forward",
                map_direction=True,
                arrowstyle="-|>",
            )
            st_vp = streamline(
                ax_vp,
                lon_hi,
                lat_hi,
                u_hi,
                v_hi,
                transform=ccrs.PlateCarree(),
                start_points=seed_hi,
                integration_direction="forward",
                map_direction=False,
                arrowstyle="-|>",
            )
            fig_cos.canvas.draw()
            pts_geo = np.asarray(st_geo.lines.get_segments()[0], dtype=float)
            pts_vp = np.asarray(st_vp.lines.get_segments()[0], dtype=float)
            assert np.all(np.isfinite(pts_geo))
            assert float(np.max(pts_geo[:, 1])) <= 90.0
            # With u/cos(lat) scaling at ~65N (cos ~ 0.42), eastward step is larger
            # relative to meridional step -> flatter slope (smaller dlat/dlon) than
            # unscaled map_direction=False.
            slope_geo = (pts_geo[-1, 1] - pts_geo[0, 1]) / max(pts_geo[-1, 0] - pts_geo[0, 0], 1e-6)
            slope_vp = (pts_vp[-1, 1] - pts_vp[0, 1]) / max(pts_vp[-1, 0] - pts_vp[0, 0], 1e-6)
            assert slope_geo < slope_vp
        finally:
            plt.close(fig_cos)

    def test_north_polar_stereo_regrid_shape_and_target_extent(self):
        ccrs = pytest.importorskip("cartopy.crs")

        lon = np.arange(0.0, 360.0, 5.0)
        lat = np.linspace(30.0, 88.0, 20)
        lon2d, lat2d = np.meshgrid(lon, lat, indexing="xy")
        u = 10.0 * np.sin(np.deg2rad(lat2d)) + 2.0 * np.cos(np.deg2rad(3.0 * lon2d))
        v = 3.0 * np.sin(np.deg2rad(3.0 * lon2d))

        fig = plt.figure(figsize=(5, 5), dpi=100)
        proj = ccrs.NorthPolarStereo()
        ax = fig.add_subplot(1, 1, 1, projection=proj)
        ax.set_extent([-180.0, 180.0, 45.0, 90.0], crs=ccrs.PlateCarree())
        try:
            extent = (-4.0e6, 4.0e6, -4.0e6, 4.0e6)
            st = streamline(
                ax,
                lon,
                lat,
                u,
                v,
                transform=ccrs.PlateCarree(),
                regrid_shape=(30, 30),
                target_extent=extent,
                arrowstyle="-|>",
                color="magnitude",
                density=1.1,
            )
            fig.canvas.draw()
            segs = st.lines.get_segments()
            assert len(segs) > 0
            all_pts = np.vstack([np.asarray(s) for s in segs])
            assert np.all(np.isfinite(all_pts))
            assert float(np.min(all_pts[:, 0])) >= extent[0] - 1e3
            assert float(np.max(all_pts[:, 0])) <= extent[1] + 1e3
            assert float(np.min(all_pts[:, 1])) >= extent[2] - 1e3
            assert float(np.max(all_pts[:, 1])) <= extent[3] + 1e3
            assert len(st.arrows) == 1
            assert len(st.arrows[0].get_paths()) > 0
        finally:
            plt.close(fig)

    def test_curvilinear_2d_grid_regrid_shape(self, monkeypatch):
        ccrs = pytest.importorskip("cartopy.crs")
        from skybornplot._adapters import grid_prepare as _gp

        def _fake_rcm2rgrid(lat2d, lon2d, fields, lat1d, lon1d):
            return tuple(np.full((len(lat1d), len(lon1d)), float(np.nanmean(f)), dtype=float) for f in fields)

        monkeypatch.setattr(_gp, "_rcm2rgrid_fields", _fake_rcm2rgrid)

        xi = np.linspace(-30.0, 30.0, 20)
        eta = np.linspace(15.0, 65.0, 18)
        xi2d, eta2d = np.meshgrid(xi, eta, indexing="xy")
        lon2d = xi2d + 2.5 * np.sin(np.deg2rad(3.0 * eta2d))
        lat2d = eta2d + 1.5 * np.cos(np.deg2rad(4.0 * xi2d))
        u = 8.0 * np.cos(np.deg2rad(lat2d))
        v = 3.0 * np.sin(np.deg2rad(3.0 * lon2d))

        fig = plt.figure(figsize=(6, 4.5), dpi=100)
        ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
        ax.set_extent([-35.0, 35.0, 12.0, 68.0], crs=ccrs.PlateCarree())
        try:
            st = streamline(
                ax,
                lon2d,
                lat2d,
                u,
                v,
                transform=ccrs.PlateCarree(),
                curvilinear_regrid_shape=(24, 20),
                density=1.0,
            )
            fig.canvas.draw()
            assert len(st.lines.get_segments()) > 0
        finally:
            plt.close(fig)


class TestDynamicRedrawAndLifecycle:
    """Verify remove() cleanup and dynamic geometry refresh across axes mutations."""

    def test_remove_cleans_lines_arrows_and_zero_field_text(self):
        x = np.linspace(0.0, 8.0, 11)
        y = np.linspace(0.0, 8.0, 11)
        u = np.full((11, 11), 3.0, dtype=float)
        v = np.ones((11, 11), dtype=float)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 4))
        try:
            st = streamline(ax1, x, y, u, v, arrowstyle="-|>")
            assert st.lines in ax1.collections
            assert len(st.arrows) == 1
            assert st.arrows[0] in ax1.collections
            st.remove()
            assert st.lines not in ax1.collections
            assert st.arrows[0] not in ax1.collections

            st_zero = streamline(
                ax2,
                x,
                y,
                np.zeros_like(u),
                np.zeros_like(v),
                zero_field_label=True,
            )
            assert st_zero.zero_field_text is not None
            assert st_zero.zero_field_text in ax2.texts
            st_zero.remove()
            assert st_zero.zero_field_text not in ax2.texts
        finally:
            plt.close(fig)

    def test_dynamic_refresh_on_scale_invert_and_resize(self):
        lat, p, u, v = _hadley_profile_fields(descending_pressure=True)

        fig, ax = plt.subplots(figsize=(5, 4), dpi=100)
        try:
            st = streamline(ax, lat, p, u, v, map_direction=False, density=1.0)
            fig.canvas.draw()
            segs_linear = [np.asarray(s).copy() for s in st.lines.get_segments()]
            assert len(segs_linear) > 0

            # Switch to log pressure and invert y-axis -> must refresh cleanly
            ax.set_yscale("log")
            ax.invert_yaxis()
            fig.canvas.draw()
            segs_log_inv = [np.asarray(s).copy() for s in st.lines.get_segments()]
            assert len(segs_log_inv) > 0
            # Geometry must have changed to adapt to the log-inverted viewport
            assert len(segs_log_inv) != len(segs_linear) or not np.allclose(segs_log_inv[0], segs_linear[0])

            # Resize figure -> refresh must succeed with finite segments
            fig.set_size_inches(7.5, 5.5, forward=True)
            fig.canvas.draw()
            segs_resized = st.lines.get_segments()
            assert len(segs_resized) > 0
            for seg in segs_resized:
                assert np.all(np.isfinite(seg))
        finally:
            plt.close(fig)


class TestSizingSelfExclusionAndPyO3Parity:
    """Verify sizing, self-exclusion, cyclic stencils, and PyO3 parity."""

    def test_anisotropic_log_p_arrowhead_spacing_and_fine_grid_sizing(self):
        lat, p, v_merid, omega_disp = _hadley_profile_fields(descending_pressure=True)

        fig, ax = plt.subplots(figsize=(6, 4.5), dpi=120)
        try:
            ax.set_yscale("log")
            ax.set_ylim(10.0, 1000.0)
            ax.invert_yaxis()
            st = streamline(
                ax,
                lat,
                p,
                v_merid,
                omega_disp,
                map_direction=False,
                arrowstyle="-|>",
                density=1.2,
            )
            fig.canvas.draw()
            assert len(st.arrows) == 1
            paths = st.arrows[0].get_paths()
            assert len(paths) >= 12
            tips_data = np.asarray([path.vertices[0] for path in paths], dtype=float)
            tips_disp = ax.transData.transform(tips_data)

            # Enforce pairwise arrowhead display separation (prevents boundary clumping)
            diffs = tips_disp[:, None, :] - tips_disp[None, :, :]
            dists = np.hypot(diffs[..., 0], diffs[..., 1])
            np.fill_diagonal(dists, np.inf)
            min_arrow_sep_px = float(np.min(dists))
            assert min_arrow_sep_px >= 14.0, (
                f"Boundary arrowheads clumped too tightly: {min_arrow_sep_px:.2f} px"
            )
        finally:
            plt.close(fig)

        # Fine (180 x 90) grid: straight flow with min_line_spacing=0.04 must span
        # domain (no 6-cell self-collision abort) and maintain crisp visible arrowheads.
        x_fine = np.linspace(0.0, 360.0, 180)
        y_fine = np.linspace(-80.0, 80.0, 90)
        xx, yy = np.meshgrid(x_fine, y_fine, indexing="xy")
        u_fine = np.full_like(xx, 12.0)
        v_fine = 0.8 * np.sin(np.deg2rad(2.0 * xx)) * np.cos(np.deg2rad(yy))

        fig_f, ax_f = plt.subplots(figsize=(7, 4), dpi=100)
        try:
            st_fine = streamline(
                ax_f,
                x_fine,
                y_fine,
                u_fine,
                v_fine,
                min_line_spacing=0.04,
                arrowstyle="-|>",
            )
            fig_f.canvas.draw()
            segs = st_fine.lines.get_segments()
            assert len(segs) >= 5
            max_x_span = max(float(np.ptp(np.asarray(s)[:, 0])) for s in segs)
            assert max_x_span > 250.0, f"Fine-grid streamline aborted prematurely: span={max_x_span:.1f}"

            # Resolution-independent arrowhead length (must not collapse to 4px dot)
            assert len(st_fine.arrows) == 1
            head_paths = st_fine.arrows[0].get_paths()
            assert len(head_paths) > 0
            vp_w = float(ax_f.bbox.width)
            edge_px = []
            for pth in head_paths:
                verts_disp = ax_f.transData.transform(pth.vertices[:3])
                base_mid = 0.5 * (verts_disp[1] + verts_disp[2])
                edge_px.append(float(np.hypot(*(verts_disp[0] - base_mid))))
            assert float(np.median(edge_px)) >= 0.0045 * vp_w
        finally:
            plt.close(fig_f)

    def test_crossover_check_count_and_broken_streamlines_modes(self):
        x = np.linspace(0.0, 12.0, 25)
        y = np.linspace(-6.0, 6.0, 25)
        xx, yy = np.meshgrid(x, y, indexing="xy")
        # Confluent converging channel flow
        u = np.full_like(xx, 5.0)
        v = -0.8 * yy

        fig, (ax_box, ax_off, ax_int, ax_unbroken) = plt.subplots(1, 4, figsize=(16, 4), dpi=100)
        try:
            st_box = streamline(
                ax_box,
                x,
                y,
                u,
                v,
                min_line_spacing=0.06,
                crossover_check_count=-99,
                arrowstyle="-|>",
            )
            st_off = streamline(
                ax_off,
                x,
                y,
                u,
                v,
                min_line_spacing=0.06,
                crossover_check_count=0,
                arrowstyle="-|>",
            )
            st_int = streamline(
                ax_int,
                x,
                y,
                u,
                v,
                min_line_spacing=0.06,
                crossover_check_count=3,
                arrowstyle="-|>",
            )
            st_unbroken = streamline(
                ax_unbroken,
                x,
                y,
                u,
                v,
                min_line_spacing=0.06,
                broken_streamlines=False,
                arrowstyle="-|>",
            )
            for fig_ax in (ax_box, ax_off, ax_int, ax_unbroken):
                fig_ax.figure.canvas.draw()

            shafts_box = _extract_shaft_polylines(st_box, ax_box)
            shafts_off = _extract_shaft_polylines(st_off, ax_off)
            shafts_int = _extract_shaft_polylines(st_int, ax_int)
            shafts_unb = _extract_shaft_polylines(st_unbroken, ax_unbroken)

            assert len(shafts_box) >= 4
            assert len(shafts_int) >= 4
            _, cross_box = _min_pairwise_polyline_distance(shafts_box)
            _, cross_int = _min_pairwise_polyline_distance(shafts_int)
            assert cross_box == 0
            assert cross_int == 0

            # Disabling crossover checks (0 or broken_streamlines=False) permits
            # streamlines to converge much closer without early termination.
            min_box, _ = _min_pairwise_polyline_distance(shafts_box)
            min_off, _ = _min_pairwise_polyline_distance(shafts_off)
            min_unb, _ = _min_pairwise_polyline_distance(shafts_unb)
            assert min_off < min_box
            assert min_unb < min_box
        finally:
            plt.close(fig)

    def test_closed_cyclic_360_with_seam_mismatch_over_1e4(self):
        from skybornplot._plot_rs import nclstream as rs_nclstream
        from skybornplot.nclcurly_core import compute_display_cell_valid

        lon = np.linspace(0.0, 360.0, 73)
        lat = np.linspace(-50.0, 50.0, 21)
        lon2d, lat2d = np.meshgrid(lon, lat, indexing="xy")
        u = 8.0 * np.cos(np.deg2rad(lat2d)) + 1.5 * np.sin(np.deg2rad(lon2d))
        v = 2.0 * np.cos(np.deg2rad(2.0 * lon2d))
        # Deliberately introduce >1e-4 difference on closed 360 seam column
        # so _strip_closed_cyclic_column retains all 73 columns.
        u[:, -1] = u[:, 0] + 0.05

        fig, ax = plt.subplots(figsize=(8, 4), dpi=100)
        try:
            st = streamline(
                ax,
                lon,
                lat,
                u,
                v,
                cyclic=True,
                interpolation="bessel",
                density=1.0,
            )
            fig.canvas.draw()
            segs = st.lines.get_segments()
            assert len(segs) > 0
            for seg in segs:
                arr = np.asarray(seg, dtype=float)
                assert np.all(np.isfinite(arr))
                jumps = np.hypot(np.diff(arr[:, 0]), np.diff(arr[:, 1]))
                assert np.all(jumps < 60.0)

            # Direct PyO3 closed-cyclic sampling & tracing near lon=357.5
            lon_grid, lat_grid = np.meshgrid(lon, lat, indexing="xy")
            disp = ax.transData.transform(np.column_stack([lon_grid.ravel(), lat_grid.ravel()])).reshape(
                lon_grid.shape[0], lon_grid.shape[1], 2
            )
            cell_valid = compute_display_cell_valid(disp, cyclic_x=False)
            pts_q = np.array([[357.5, 10.0], [2.5, -10.0]], dtype=np.float64)
            sampled = rs_nclstream.sample_rectilinear_field_array(
                u, lon, lat, pts_q, cyclic_x=True, period_x=360.0
            )
            assert np.all(np.isfinite(sampled))

            b = ax.bbox
            res = rs_nclstream.trace_ncl_streamlines(
                u,
                v,
                lon,
                lat,
                disp,
                cell_valid,
                float(b.x0),
                float(b.y0),
                float(b.x1),
                float(b.y1),
                4.0,
                16.0,
                cyclic_x=True,
                period_x=360.0,
                start_points=np.array([[357.5, 0.0]], dtype=np.float64),
            )
            assert len(res[0]) > 2
            assert np.all(np.isfinite(res[0]))
        finally:
            plt.close(fig)

    def test_2d_linewidth_field_arrowhead_scaling_and_zero_min_step_factor(self):
        x = np.linspace(0.0, 20.0, 25)
        y = np.linspace(0.0, 10.0, 13)
        xx, _ = np.meshgrid(x, y, indexing="xy")
        u = np.full_like(xx, 6.0)
        v = np.zeros_like(xx)
        lw_field = 0.6 + 0.25 * xx  # increases linearly from 0.6 to 5.6
        seeds = np.array([[10.0, 5.0]], dtype=float)

        fig, (ax_lw, ax_ms) = plt.subplots(1, 2, figsize=(10, 4), dpi=100)
        try:
            st_lw = streamline(
                ax_lw,
                x,
                y,
                u,
                v,
                linewidth=lw_field,
                start_points=seeds,
                arrowstyle="-|>",
                min_arrow_spacing=0.12,
            )
            fig.canvas.draw()
            assert len(st_lw.arrows) == 1
            heads = st_lw.arrows[0]
            paths = heads.get_paths()
            assert len(paths) >= 3

            records = []
            head_lws = np.asarray(heads.get_linewidths(), dtype=float)
            for idx, pth in enumerate(paths):
                verts_data = pth.vertices[:3]
                verts_disp = ax_lw.transData.transform(verts_data)
                base_mid = 0.5 * (verts_disp[1] + verts_disp[2])
                hlen = float(np.hypot(*(verts_disp[0] - base_mid)))
                lw_val = float(head_lws[idx] if idx < len(head_lws) else head_lws[0])
                records.append((float(verts_data[0, 0]), hlen, lw_val))

            records.sort(key=lambda item: item[0])
            # Leftmost arrowhead sits in thinner region than rightmost arrowhead
            assert records[-1][1] > records[0][1] * 1.15
            assert records[-1][2] > records[0][2]

            # min_step_factor=0.0 must be accepted (matches Rust StreamlineConfig)
            st_zero_ms = streamline(ax_ms, x, y, u, v, start_points=seeds, min_step_factor=0.0)
            assert len(st_zero_ms.lines.get_segments()) >= 1
        finally:
            plt.close(fig)

    def test_direct_pyo3_nclstream_6tuple_and_bessel_accuracy_and_edges(self):
        from skybornplot._plot_rs import nclstream as rs_nclstream
        from skybornplot.nclcurly_core import compute_display_cell_valid

        # 1. Analytical accuracy: smooth unit-speed sinusoidal streamline
        #    y_true(x) = 1.4 * sin(0.8 * x) - 1.4 * sin(0.8 * 0.5) on coarse 9x9 grid.
        x = np.linspace(0.0, 8.0, 9)
        y = np.linspace(-4.0, 4.0, 9)
        xx, yy = np.meshgrid(x, y, indexing="xy")
        slope = 1.4 * 0.8 * np.cos(0.8 * xx)
        norm_uv = np.hypot(1.0, slope)
        u = 1.0 / norm_uv
        v = slope / norm_uv
        x0, y0 = 0.5, 0.0
        seed = np.array([[x0, y0]], dtype=float)

        fig, (ax_b, ax_l) = plt.subplots(1, 2, figsize=(8, 4), dpi=100)
        try:
            st_b = streamline(
                ax_b,
                x,
                y,
                u,
                v,
                start_points=seed,
                integration_direction="forward",
                interpolation="bessel",
                step_size=0.002,
                arrowstyle="-|>",
            )
            st_l = streamline(
                ax_l,
                x,
                y,
                u,
                v,
                start_points=seed,
                integration_direction="forward",
                interpolation="linear",
                step_size=0.002,
                arrowstyle="-|>",
            )
            pts_b = np.asarray(st_b.lines.get_segments()[0], dtype=float)
            pts_l = np.asarray(st_l.lines.get_segments()[0], dtype=float)
            y_ref_b = y0 + 1.4 * np.sin(0.8 * pts_b[:, 0]) - 1.4 * np.sin(0.8 * x0)
            y_ref_l = y0 + 1.4 * np.sin(0.8 * pts_l[:, 0]) - 1.4 * np.sin(0.8 * x0)
            err_b = float(np.max(np.abs(pts_b[:, 1] - y_ref_b)))
            err_l = float(np.max(np.abs(pts_l[:, 1] - y_ref_l)))
            assert err_b < err_l, f"Expected Bessel error ({err_b:.4f}) < linear error ({err_l:.4f})"

            # 2. Direct PyO3 6-tuple verification
            disp = ax_b.transData.transform(np.column_stack([xx.ravel(), yy.ravel()])).reshape(
                xx.shape[0], xx.shape[1], 2
            )
            cell_valid = compute_display_cell_valid(disp, cyclic_x=False)
            b = ax_b.bbox
            (
                data_points,
                display_points,
                curve_offsets,
                arrow_disp,
                arrow_data,
                arrow_curve_idx,
            ) = rs_nclstream.trace_ncl_streamlines(
                u,
                v,
                x,
                y,
                disp,
                cell_valid,
                float(b.x0),
                float(b.y0),
                float(b.x1),
                float(b.y1),
                3.0,
                16.0,
                min_arrow_spacing_px=24.0,
                arrow_length_px=9.0,
            )
            assert data_points.ndim == 2 and data_points.shape[1] == 2
            assert display_points.shape == data_points.shape
            assert data_points.dtype == np.float64
            assert curve_offsets.ndim == 1 and len(curve_offsets) >= 2
            assert int(curve_offsets[-1]) == len(data_points)
            assert np.all(np.diff(curve_offsets) >= 0)
            assert arrow_disp.ndim == 2 and arrow_disp.shape[1] == 4
            assert arrow_data.shape == (len(arrow_disp), 2)
            assert arrow_curve_idx.shape == (len(arrow_disp),)
            assert len(arrow_disp) > 0
            assert np.all(np.isfinite(data_points))
            assert np.all(np.isfinite(display_points))
            assert np.all(np.isfinite(arrow_disp))
            assert np.all(np.isfinite(arrow_data))
            # Unit tangent vectors in arrow_disp[:, 2:4]
            tang_norm = np.hypot(arrow_disp[:, 2], arrow_disp[:, 3])
            np.testing.assert_allclose(tang_norm, 1.0, atol=1e-12)
            assert np.all((arrow_curve_idx >= 0) & (arrow_curve_idx < len(curve_offsets) - 1))
            # arrow_data matches inverse transform of arrow_disp[:, :2]
            np.testing.assert_allclose(
                ax_b.transData.transform(arrow_data),
                arrow_disp[:, :2],
                atol=1e-6,
            )

            # build_streamline_arrow_geometry shapes across all 3 styles
            head_lens = np.full(len(arrow_disp), 9.0, dtype=np.float64)
            g_open = rs_nclstream.build_streamline_arrow_geometry(arrow_disp, head_lens, "->", 0.5)
            g_fill = rs_nclstream.build_streamline_arrow_geometry(arrow_disp, head_lens, "-|>", 0.5)
            g_swept = rs_nclstream.build_streamline_arrow_geometry(arrow_disp, head_lens, "swept", 0.5)
            assert g_open.shape == (len(arrow_disp), 3, 2)
            assert g_fill.shape == (len(arrow_disp), 3, 2)
            assert g_swept.shape == (len(arrow_disp), 4, 2)
        finally:
            plt.close(fig)

    def test_tuning_params_and_numeric_edge_inputs(self):
        x = np.linspace(0.0, 10.0, 15)
        y = np.linspace(0.0, 10.0, 15)
        u = np.full((15, 15), 4.0, dtype=float)
        v = np.sin(np.linspace(0.0, np.pi, 15))[:, None] * np.ones((1, 15))

        fig, axes = plt.subplots(2, 4, figsize=(14, 7), dpi=100)
        try:
            # min_distance > 0 thins seeds
            st_md0 = streamline(
                axes[0, 0],
                x,
                y,
                u,
                v,
                min_distance=0.0,
                line_start_stride=1,
                arrowstyle="-|>",
            )
            st_md = streamline(axes[0, 1], x, y, u, v, min_distance=0.25, arrowstyle="-|>")
            assert len(st_md0.lines.get_segments()) > len(st_md.lines.get_segments()) > 0

            # line_start_stride=1 vs 4 when min_distance=0.0
            st_s4 = streamline(
                axes[0, 2],
                x,
                y,
                u,
                v,
                min_distance=0.0,
                line_start_stride=4,
                arrowstyle="-|>",
            )
            assert len(st_md0.lines.get_segments()) >= len(st_s4.lines.get_segments()) > 0

            # arrow_length, arrowsize, arrow_half_angle_rad
            st_small = streamline(
                axes[0, 3],
                x,
                y,
                u,
                v,
                start_points=np.array([[5.0, 5.0]]),
                arrowstyle="-|>",
                arrow_length=0.015,
                arrowsize=0.8,
                arrow_half_angle_rad=0.35,
            )
            st_big = streamline(
                axes[1, 0],
                x,
                y,
                u,
                v,
                start_points=np.array([[5.0, 5.0]]),
                arrowstyle="-|>",
                arrow_length=0.04,
                arrowsize=1.8,
                arrow_half_angle_rad=0.75,
            )
            axes[0, 3].figure.canvas.draw()
            v_sm = axes[0, 3].transData.transform(st_small.arrows[0].get_paths()[0].vertices[:3])
            v_bg = axes[1, 0].transData.transform(st_big.arrows[0].get_paths()[0].vertices[:3])
            len_sm = float(np.hypot(*(v_sm[0] - 0.5 * (v_sm[1] + v_sm[2]))))
            len_bg = float(np.hypot(*(v_bg[0] - 0.5 * (v_bg[1] + v_bg[2]))))
            wid_sm = float(np.hypot(*(v_sm[1] - v_sm[2])))
            wid_bg = float(np.hypot(*(v_bg[1] - v_bg[2])))
            assert len_bg > len_sm * 2.0
            assert wid_bg > wid_sm * 3.0

            # float32 & Fortran-contiguous inputs
            st_f32 = streamline(
                axes[1, 1],
                np.asfortranarray(x.astype(np.float32)),
                np.asfortranarray(y.astype(np.float32)),
                np.asfortranarray(u.astype(np.float32)),
                np.asfortranarray(v.astype(np.float32)),
            )
            assert len(st_f32.lines.get_segments()) > 0

            # Minimal 2x2 grid
            st_2x2 = streamline(
                axes[1, 2],
                np.array([0.0, 5.0]),
                np.array([0.0, 5.0]),
                np.array([[2.0, 2.0], [2.0, 2.0]]),
                np.array([[1.0, 1.0], [1.0, 1.0]]),
            )
            assert len(st_2x2.lines.get_segments()) > 0

            # Inf / -Inf values masked/terminated cleanly
            u_inf = u.copy()
            v_inf = v.copy()
            u_inf[7, 7] = np.inf
            v_inf[7, 8] = -np.inf
            st_inf = streamline(axes[1, 3], x, y, u_inf, v_inf)
            segs_inf = st_inf.lines.get_segments()
            assert len(segs_inf) > 0
            for seg in segs_inf:
                assert np.all(np.isfinite(seg))
        finally:
            plt.close(fig)

    def test_start_points_with_cartopy_regrid_shape(self):
        ccrs = pytest.importorskip("cartopy.crs")

        lon = np.arange(0.0, 360.0, 5.0)
        lat = np.linspace(35.0, 88.0, 18)
        lon2d, lat2d = np.meshgrid(lon, lat, indexing="xy")
        u = 10.0 * np.cos(np.deg2rad(lat2d))
        v = 2.0 * np.sin(np.deg2rad(2.0 * lon2d))
        seeds = np.array([[0.0, 65.0], [120.0, 70.0]], dtype=float)

        fig = plt.figure(figsize=(5, 5), dpi=100)
        ax = fig.add_subplot(1, 1, 1, projection=ccrs.NorthPolarStereo())
        ax.set_extent([-180.0, 180.0, 45.0, 90.0], crs=ccrs.PlateCarree())
        try:
            st = streamline(
                ax,
                lon,
                lat,
                u,
                v,
                transform=ccrs.PlateCarree(),
                regrid_shape=(30, 30),
                start_points=seeds,
                arrowstyle="-|>",
            )
            fig.canvas.draw()
            segs = st.lines.get_segments()
            assert len(segs) == 2
            for seg in segs:
                assert np.all(np.isfinite(seg))
        finally:
            plt.close(fig)

    def test_log_pressure_arrowheads_stay_attached_to_shafts(self):
        """Every arrowhead tip on inverted log-p axes must sit on a shaft (<1e-6 px)."""
        lat = np.linspace(-60.0, 60.0, 49)
        lat2d, pres2d = np.meshgrid(lat, PRESSURE_17, indexing="xy")
        ln_p = np.log(pres2d / 100.0) / np.log(10.0)
        v_lat = 6.0 * np.sin(np.deg2rad(3.0 * lat2d)) * np.sin(0.5 * np.pi * np.clip(ln_p, -1.0, 1.0))
        omega = np.cos(np.deg2rad(3.0 * lat2d)) * np.cos(0.5 * np.pi * np.clip(ln_p, -1.0, 1.0))

        def _max_tip_to_shaft_distance_px(ax, st, arrowstyle):
            segs_data = st.lines.get_segments()
            if arrowstyle == "->":
                # Open-V heads are appended as 3-vertex polylines; shafts have 2 or != 3 pts
                # when unsegmented, or check against all non-head segments using full line paths
                shaft_segs = [
                    ax.transData.transform(np.asarray(s, dtype=float)) for s in segs_data if len(s) != 3
                ]
                tip_pts = np.asarray(
                    [ax.transData.transform(np.asarray(s, dtype=float))[1] for s in segs_data if len(s) == 3],
                    dtype=float,
                )
            else:
                shaft_segs = [ax.transData.transform(np.asarray(s, dtype=float)) for s in segs_data]
                tip_pts = np.asarray(
                    [
                        ax.transData.transform(np.asarray(p.vertices[:1], dtype=float))[0]
                        for p in st.arrows[0].get_paths()
                    ],
                    dtype=float,
                )
            assert len(shaft_segs) > 0
            assert len(tip_pts) > 5

            max_dist = 0.0
            for tip in tip_pts:
                best = float("inf")
                for seg in shaft_segs:
                    a = seg[:-1]
                    b = seg[1:]
                    ab = b - a
                    denom = np.einsum("ij,ij->i", ab, ab)
                    t = np.where(
                        denom > 1e-24,
                        np.einsum("ij,ij->i", tip - a, ab) / np.maximum(denom, 1e-24),
                        0.0,
                    )
                    t = np.clip(t, 0.0, 1.0)
                    proj = a + t[:, None] * ab
                    best = min(
                        best,
                        float(np.min(np.hypot(tip[0] - proj[:, 0], tip[1] - proj[:, 1]))),
                    )
                max_dist = max(max_dist, best)
            return max_dist

        for set_before in (True, False):
            for style in ("->", "-|>"):
                fig, ax = plt.subplots(figsize=(6, 4.5), dpi=100)
                try:
                    if set_before:
                        ax.set_yscale("log")
                        ax.invert_yaxis()
                    st = streamline(
                        ax,
                        lat,
                        PRESSURE_17,
                        v_lat,
                        omega,
                        map_direction=False,
                        arrowstyle=style,
                        color="magnitude",
                    )
                    if not set_before:
                        ax.set_yscale("log")
                        ax.invert_yaxis()
                    fig.canvas.draw()
                    max_gap = _max_tip_to_shaft_distance_px(ax, st, style)
                    assert max_gap < 1e-6, (
                        f"Detached arrowhead on log-p axis (set_before={set_before}, "
                        f"style={style}): max_gap={max_gap:.6g} px"
                    )
                finally:
                    plt.close(fig)

    def test_ncl_default_aesthetics_dense_platecarree_and_seamless_robinson(self):
        """Verify NCL default foreground color, 0.85 pt linewidth, dense vortices, and stub-free Robinson."""
        import matplotlib.colors as mcolors

        ccrs = pytest.importorskip("cartopy.crs")

        # 1. Default NCL foreground color (text.color) and 0.65 pt linewidth
        x = np.linspace(0.0, 20.0, 33)
        y = np.linspace(0.0, 10.0, 21)
        u = np.full((21, 33), 4.0)
        v = np.full((21, 33), 1.5)
        fig0, ax0 = plt.subplots(figsize=(6, 4), dpi=100)
        try:
            with plt.rc_context({"text.color": "#112233"}):
                st0 = streamline(ax0, x, y, u, v)
                fig0.canvas.draw()
                assert np.allclose(st0.lines.get_linewidth(), 0.65)
                edge_rgba = st0.lines.get_edgecolor()
                assert np.allclose(edge_rgba[0], mcolors.to_rgba("#112233"))
        finally:
            plt.close(fig0)

        # 2. Global 64x128 multi-vortex PlateCarree with pure defaults -> NCL density & zero stubs
        lon = np.linspace(0.0, 357.5, 128)
        lat = np.linspace(-88.0, 88.0, 64)
        lon2d, lat2d = np.meshgrid(np.deg2rad(lon), np.deg2rad(lat), indexing="xy")
        psi = np.sin(3.0 * lon2d) * np.cos(2.0 * lat2d) + 0.5 * np.cos(lon2d - 0.7) * np.sin(4.0 * lat2d)
        u_vortex = 10.0 * np.cos(lat2d) - 12.0 * np.gradient(psi, axis=0) * 15.0
        v_vortex = 12.0 * np.gradient(psi, axis=1) * 15.0

        fig1 = plt.figure(figsize=(10, 5), dpi=120)
        ax1 = fig1.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
        ax1.set_global()
        try:
            st1 = streamline(
                ax1,
                lon,
                lat,
                u_vortex,
                v_vortex,
                transform=ccrs.PlateCarree(),
                cyclic=True,
            )
            fig1.canvas.draw()
            segs1 = st1.lines.get_segments()
            shafts1 = [ax1.transData.transform(np.asarray(s, dtype=float)) for s in segs1 if len(s) != 3]
            heads1 = [s for s in segs1 if len(s) == 3]
            assert len(shafts1) >= 30, f"Expected >= 30 streamlines, got {len(shafts1)}"
            assert len(heads1) >= 60, f"Expected >= 60 arrowheads, got {len(heads1)}"

            min_spacing_px = 0.0045 * float(ax1.bbox.width)
            for s in shafts1:
                arc = float(np.sum(np.hypot(np.diff(s[:, 0]), np.diff(s[:, 1]))))
                assert arc > min_spacing_px, (
                    f"Short stub slipped through filter: {arc:.2f} <= {min_spacing_px:.2f}"
                )
        finally:
            plt.close(fig1)

        # 3. Robinson cyclic=True produces smooth cross-globe curves without tiny bend stubs
        lon_r = np.arange(0.0, 360.0, 5.0)
        lat_r = np.linspace(-90.0, 90.0, 37)
        lon2r, lat2r = np.meshgrid(lon_r, lat_r, indexing="xy")
        u_r = 12.0 * np.cos(np.deg2rad(lat2r)) + 2.0
        v_r = 4.0 * np.sin(np.deg2rad(2.0 * lon2r))

        fig2 = plt.figure(figsize=(8, 4.5), dpi=120)
        ax2 = fig2.add_subplot(1, 1, 1, projection=ccrs.Robinson())
        ax2.set_global()
        try:
            st2 = streamline(
                ax2,
                lon_r,
                lat_r,
                u_r,
                v_r,
                transform=ccrs.PlateCarree(),
                cyclic=True,
                color="k",
            )
            fig2.canvas.draw()
            shafts2 = [
                ax2.transData.transform(np.asarray(s, dtype=float))
                for s in st2.lines.get_segments()
                if len(s) != 3
            ]
            assert len(shafts2) >= 12
            min_spacing_r = float(ax2.bbox.width) * 0.0045
            for s in shafts2:
                arc = float(np.sum(np.hypot(np.diff(s[:, 0]), np.diff(s[:, 1]))))
                assert arc > min_spacing_r, f"Robinson short stub: arc={arc:.2f} px"
        finally:
            plt.close(fig2)

        # 4. Adaptive line_start_stride=None vs explicit stride=4 across figure resize
        fig3, (ax_auto, ax_exp) = plt.subplots(1, 2, figsize=(10, 4), dpi=100)
        try:
            st_auto = streamline(ax_auto, x, y, u, v, line_start_stride=None)
            st_exp = streamline(ax_exp, x, y, u, v, line_start_stride=4)
            fig3.canvas.draw()
            auto_count = len([s for s in st_auto.lines.get_segments() if len(s) != 3])
            exp_count = len([s for s in st_exp.lines.get_segments() if len(s) != 3])
            assert auto_count >= exp_count > 0
            fig3.set_size_inches(12, 5)
            fig3.canvas.draw()
            assert len(st_auto.lines.get_segments()) > 0
        finally:
            plt.close(fig3)


class TestIssue46To55Regressions:
    """Focused regression tests for Issues #46, #49, #50, #51, #52, #53, #54, #55."""

    def test_cartopy_cos_lat_mercator_and_plate_carree_regrid_parity(self):
        ccrs = pytest.importorskip("cartopy.crs")

        lon = np.linspace(-30.0, 30.0, 25)
        lat = np.linspace(45.0, 75.0, 19)
        u = np.full((len(lat), len(lon)), 10.0, dtype=float)
        v = np.full((len(lat), len(lon)), 10.0, dtype=float)
        seed = np.array([[0.0, 60.0]], dtype=float)

        # 1. Mercator with regrid_shape=20 must stay conformal (~45 deg NE) and
        #    preserve physical speed magnitude (~10 * sqrt(2)).
        fig_m = plt.figure(figsize=(5, 5), dpi=100)
        ax_m = fig_m.add_subplot(1, 1, 1, projection=ccrs.Mercator())
        ax_m.set_extent([-25.0, 25.0, 50.0, 70.0], crs=ccrs.PlateCarree())
        try:
            st_m = streamline(
                ax_m,
                lon,
                lat,
                u,
                v,
                transform=ccrs.PlateCarree(),
                regrid_shape=20,
                start_points=seed,
                integration_direction="forward",
                arrowstyle="-|>",
            )
            fig_m.canvas.draw()
            shaft_m = _extract_shaft_polylines(st_m, ax_m)[0]
            delta_m = shaft_m[-1] - shaft_m[0]
            angle_deg = float(np.degrees(np.arctan2(delta_m[1], delta_m[0])))
            assert angle_deg == pytest.approx(45.0, abs=3.0)
            finite_mags = st_m.magnitude[np.isfinite(st_m.magnitude)]
            assert finite_mags.size > 0
            np.testing.assert_allclose(finite_mags, np.hypot(10.0, 10.0), rtol=1e-2, atol=1e-2)
        finally:
            plt.close(fig_m)

        # 2. PlateCarree direct vs regrid_shape=20 must both enable 1/cos(lat)
        fig_p, (ax_direct, ax_regrid) = plt.subplots(
            1, 2, figsize=(10, 5), subplot_kw={"projection": ccrs.PlateCarree()}
        )
        for ax in (ax_direct, ax_regrid):
            ax.set_extent([-25.0, 25.0, 50.0, 70.0], crs=ccrs.PlateCarree())
        try:
            st_d = streamline(
                ax_direct,
                lon,
                lat,
                u,
                v,
                transform=ccrs.PlateCarree(),
                start_points=seed,
                integration_direction="forward",
                arrowstyle="-|>",
            )
            st_r = streamline(
                ax_regrid,
                lon,
                lat,
                u,
                v,
                transform=ccrs.PlateCarree(),
                regrid_shape=20,
                start_points=seed,
                integration_direction="forward",
                arrowstyle="-|>",
            )
            fig_p.canvas.draw()
            seg_d = np.asarray(st_d.lines.get_segments()[0], dtype=float)
            seg_r = np.asarray(st_r.lines.get_segments()[0], dtype=float)
            ang_d = float(np.degrees(np.arctan2(seg_d[-1, 1] - seg_d[0, 1], seg_d[-1, 0] - seg_d[0, 0])))
            ang_r = float(np.degrees(np.arctan2(seg_r[-1, 1] - seg_r[0, 1], seg_r[-1, 0] - seg_r[0, 0])))
            assert abs(ang_d - ang_r) < 1.5
            # At 60N, dlat/dlon = cos(60) = 0.5 -> ~26.6 deg, not 45 deg
            assert ang_r < 32.0
        finally:
            plt.close(fig_p)

    def test_regional_0_360_regrid_shape_populates_western_hemisphere(self):
        ccrs = pytest.importorskip("cartopy.crs")

        lon = np.linspace(230.0, 320.0, 19)
        lat = np.linspace(15.0, 55.0, 17)
        u = np.full((len(lat), len(lon)), 8.0, dtype=float)
        v = np.full((len(lat), len(lon)), 2.0, dtype=float)

        fig = plt.figure(figsize=(6, 4.5), dpi=100)
        ax = fig.add_subplot(1, 1, 1, projection=ccrs.Mercator())
        ax.set_extent([-130.0, -40.0, 15.0, 55.0], crs=ccrs.PlateCarree())
        try:
            st = streamline(
                ax,
                lon,
                lat,
                u,
                v,
                transform=ccrs.PlateCarree(),
                regrid_shape=20,
                density=1.0,
            )
            fig.canvas.draw()
            assert len(st.lines.get_segments()) > 0
            assert np.any(np.isfinite(st.magnitude))
        finally:
            plt.close(fig)

    def test_closed_cyclic_cartesian_and_plate_carree_zero_cover_right_edge(self):
        lon = np.linspace(0.0, 360.0, 37)
        lat = np.linspace(-60.0, 60.0, 13)
        u = np.full((len(lat), len(lon)), 6.0, dtype=float)
        v = np.zeros_like(u)

        fig, ax = plt.subplots(figsize=(8, 4), dpi=100)
        try:
            st = streamline(ax, lon, lat, u, v, cyclic=True, density=1.2)
            fig.canvas.draw()
            segs = st.lines.get_segments()
            assert len(segs) > 0
            max_x = max(float(np.max(np.asarray(s)[:, 0])) for s in segs)
            assert max_x > 355.0
            for seg in segs:
                arr = np.asarray(seg, dtype=float)
                assert np.all(np.hypot(np.diff(arr[:, 0]), np.diff(arr[:, 1])) < 60.0)
        finally:
            plt.close(fig)

    def test_masked_array_color_and_linewidth_do_not_leak_fill_value(self):
        x = np.linspace(0.0, 10.0, 11)
        y = np.linspace(0.0, 10.0, 11)
        u = np.ma.masked_array(np.full((11, 11), 4.0), mask=False, fill_value=1e20)
        v = np.ma.masked_array(np.full((11, 11), 1.0), mask=False, fill_value=1e20)
        mask = np.zeros((11, 11), dtype=bool)
        mask[5, 5] = True

        c_raw = np.full((11, 11), 5.0, dtype=np.float64)
        c_raw[5, 5] = 1e20
        color_ma = np.ma.masked_array(c_raw, mask=mask, fill_value=1e20)

        lw_raw = np.full((11, 11), 2, dtype=np.int64)
        lw_raw[5, 5] = 999999
        lw_ma = np.ma.masked_array(lw_raw, mask=mask, fill_value=999999)

        fig, ax = plt.subplots(figsize=(5, 4), dpi=100)
        try:
            st = streamline(
                ax,
                x,
                y,
                u,
                v,
                color=color_ma,
                linewidth=lw_ma,
                arrowstyle="-|>",
            )
            fig.canvas.draw()
            arr = np.asarray(st.lines.get_array(), dtype=float)
            assert arr.size > 0
            assert float(np.max(np.abs(arr))) < 100.0
            lws = np.asarray(st.lines.get_linewidth(), dtype=float)
            assert float(np.max(lws)) < 100.0
        finally:
            plt.close(fig)

    @pytest.mark.parametrize("arrowstyle", ["->", "-|>"])
    def test_polar_axes_branch_cut_unwraps_shafts_and_arrowheads(self, arrowstyle):
        theta = np.linspace(0.0, 2.0 * np.pi, 37)
        r = np.linspace(0.5, 4.0, 11)
        # Pure azimuthal counter-clockwise flow crossing theta=0 and theta=pi
        u = np.full((len(r), len(theta)), 1.0, dtype=float)
        v = np.zeros_like(u)

        fig, ax = plt.subplots(figsize=(5, 5), dpi=100, subplot_kw={"projection": "polar"})
        try:
            st = streamline(
                ax,
                theta,
                r,
                u,
                v,
                cyclic=True,
                arrowstyle=arrowstyle,
                density=1.0,
            )
            fig.canvas.draw()
            segs = st.lines.get_segments()
            assert len(segs) > 0
            for seg in segs:
                arr = np.asarray(seg, dtype=float)
                if len(arr) >= 2:
                    assert np.all(np.abs(np.diff(arr[:, 0])) < np.pi)
            if arrowstyle == "-|>":
                assert len(st.arrows) == 1
                for path in st.arrows[0].get_paths():
                    verts = np.asarray(path.vertices, dtype=float)
                    assert float(np.ptp(verts[:, 0])) < np.pi
        finally:
            plt.close(fig)

    def test_filled_heads_2d_lw_empty_arrows_and_live_cmap_sync_and_partial_inv(self):
        from skybornplot._core.geometry import _display_points_to_data

        x = np.linspace(0.0, 10.0, 11)
        y = np.linspace(0.0, 10.0, 11)
        xx, _ = np.meshgrid(x, y, indexing="xy")
        u = np.full((11, 11), 4.0, dtype=float)
        v = np.full((11, 11), 0.5, dtype=float)
        lw_field = 1.0 + 0.1 * xx

        # 1. 2D linewidth field with zero emitted arrowheads must not raise TypeError
        fig1, ax1 = plt.subplots(figsize=(5, 4), dpi=100)
        try:
            st_no_arrows = streamline(
                ax1,
                x,
                y,
                u,
                v,
                linewidth=lw_field,
                arrowstyle="-|>",
                min_arrow_spacing=5.0,
            )
            fig1.canvas.draw()
            assert len(st_no_arrows.lines.get_segments()) > 0
        finally:
            plt.close(fig1)

        # 2. Unscaled norm + live set_cmap / set_clim / set_norm sync on arrows[0]
        fig2, ax2 = plt.subplots(figsize=(5, 4), dpi=100)
        try:
            scalar = 1.0 + 0.8 * xx
            st = streamline(
                ax2,
                x,
                y,
                u,
                v,
                color=scalar,
                cmap="viridis",
                norm=mcolors.Normalize(),
                arrowstyle="-|>",
            )
            fig2.canvas.draw()
            assert st.lines.norm.scaled()
            assert len(st.arrows) == 1
            fc_before = np.asarray(st.arrows[0].get_facecolor(), dtype=float).copy()
            assert len(fc_before) > 0

            st.lines.set_cmap("plasma")
            fc_plasma = np.asarray(st.arrows[0].get_facecolor(), dtype=float).copy()
            assert not np.allclose(fc_before, fc_plasma)

            st.lines.set_clim(2.0, 4.0)
            fc_clim = np.asarray(st.arrows[0].get_facecolor(), dtype=float).copy()
            assert not np.allclose(fc_plasma, fc_clim)
        finally:
            plt.close(fig2)

        # 3. _display_points_to_data(..., allow_partial=True) preserves finite rows
        class _PartialInvTransform:
            def inverted(self):
                return self

            def transform(self, pts):
                out = np.asarray(pts, dtype=float).copy()
                out[1] = np.nan
                return out

        pts = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=float)
        assert _display_points_to_data(_PartialInvTransform(), pts) is None
        partial_out = _display_points_to_data(_PartialInvTransform(), pts, allow_partial=True)
        assert partial_out is not None
        assert np.all(np.isfinite(partial_out[0]))
        assert np.all(np.isnan(partial_out[1]))
        assert np.all(np.isfinite(partial_out[2]))

    def test_dataarray_transposed_dims_and_keyword_only_dispatch(self):
        lon = xr.DataArray(np.linspace(0.0, 10.0, 11), dims=("lon",))
        lat = xr.DataArray(np.linspace(-5.0, 5.0, 9), dims=("lat",))
        u_lon_lat = xr.DataArray(np.full((11, 9), 3.0), dims=("lon", "lat"))
        v_lon_lat = xr.DataArray(np.full((11, 9), 1.0), dims=("lon", "lat"))
        c_lon_lat = xr.DataArray(np.arange(99, dtype=float).reshape(11, 9), dims=("lon", "lat"))
        ds = xr.Dataset({"u": u_lon_lat, "v": v_lon_lat}, coords={"lon": lon, "lat": lat})

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 4), dpi=100)
        try:
            st_arr = streamline(
                ax=ax1,
                x=lon,
                y=lat,
                u=u_lon_lat,
                v=v_lon_lat,
                color=c_lon_lat,
            )
            st_ds = streamline(ds=ds, x="lon", y="lat", u="u", v="v", ax=ax2)
            assert len(st_arr.lines.get_segments()) > 0
            assert len(st_ds.lines.get_segments()) > 0
        finally:
            plt.close(fig)

    def test_validation_log_minpos_and_all_nan_colormapping(self):
        x = np.linspace(0.0, 10.0, 11)
        y = np.array([0.0, 50.0, 200.0, 500.0, 1000.0], dtype=float)
        u = np.full((len(y), len(x)), 3.0, dtype=float)
        v = np.zeros_like(u)

        fig, (ax_val, ax_log, ax_nan) = plt.subplots(1, 3, figsize=(12, 4), dpi=100)
        try:
            for bad_kwargs in (
                {"arrowsize": None},
                {"arrow_half_angle_rad": None},
                {"min_step_factor": None},
                {"crossover_check_count": None},
                {"crossover_check_count": True},
                {"density": np.inf},
                {"density": np.nan},
            ):
                with pytest.raises(ValueError):
                    streamline(ax_val, x, y, u, v, **bad_kwargs)

            # Log-scale minpos when y[0] == 0.0
            streamline(ax_log, x, y, u, v, map_direction=False)
            assert ax_log.dataLim.minposy == pytest.approx(50.0)
            ax_log.set_yscale("log")
            fig.canvas.draw()
            ymin, ymax = ax_log.get_ylim()
            assert ymin <= 50.0
            assert ymax >= 1000.0

            # All-NaN field preserves cmap, clim, and works with fig.colorbar
            u_nan = np.full_like(u, np.nan)
            v_nan = np.full_like(v, np.nan)
            st_nan = streamline(
                ax_nan,
                x,
                y,
                u_nan,
                v_nan,
                color="magnitude",
                cmap="plasma",
                vmin=1.0,
                vmax=9.0,
            )
            assert st_nan.lines.get_cmap().name == "plasma"
            assert st_nan.lines.get_clim() == pytest.approx((1.0, 9.0))
            cbar = fig.colorbar(st_nan.lines, ax=ax_nan)
            assert cbar is not None
        finally:
            plt.close(fig)

    def test_closed_2pi_polar_cyclic_period_and_cell_valid_shape(self):
        from skybornplot._core.streamline_engine import (
            _compute_display_grid_and_validity,
            _resolve_period_x,
        )

        theta_closed = np.linspace(0.0, 2.0 * np.pi, 37)
        r = np.linspace(0.5, 4.0, 11)
        assert _resolve_period_x(theta_closed, True) == pytest.approx(2.0 * np.pi)
        assert _resolve_period_x(np.linspace(0.0, 2.0 * np.pi, 36, endpoint=False), True) == pytest.approx(
            2.0 * np.pi
        )
        # Non-polar 6-unit periodic axis must NOT be snapped to 2*pi
        assert _resolve_period_x(np.arange(0.0, 6.0, 1.0), True) == pytest.approx(6.0)

        fig, ax = plt.subplots(figsize=(5, 5), dpi=100, subplot_kw={"projection": "polar"})
        try:
            u = np.full((len(r), len(theta_closed)), 1.0, dtype=float)
            v = np.zeros_like(u)
            st = streamline(
                ax,
                theta_closed,
                r,
                u,
                v,
                cyclic=True,
                arrowstyle="-|>",
                density=1.0,
            )
            fig.canvas.draw()
            disp_result = _compute_display_grid_and_validity(
                theta_closed,
                r,
                ax.transData,
                cyclic_x=True,
                period_x=2.0 * np.pi,
            )
            assert disp_result is not None
            _, cell_valid = disp_result
            # Closed 0..2*pi grid (nx=37) must have (ny - 1, nx - 1) = (10, 36) cells
            assert cell_valid.shape == (len(r) - 1, len(theta_closed) - 1)
            assert np.all(cell_valid)
            segs = st.lines.get_segments()
            assert len(segs) > 0
            for seg in segs:
                arr = np.asarray(seg, dtype=float)
                assert np.all(np.abs(np.diff(arr[:, 0])) < np.pi)
        finally:
            plt.close(fig)

    def test_streamline_geoaxes_missing_transform_warning_guardrail(self):
        import warnings

        ccrs = pytest.importorskip("cartopy.crs")
        xr = pytest.importorskip("xarray")

        lon = np.linspace(-25.0, 25.0, 8)
        lat = np.linspace(15.0, 55.0, 6)
        u = np.full((lat.size, lon.size), 5.0, dtype=float)
        v = np.full((lat.size, lon.size), 1.0, dtype=float)

        u_da = xr.DataArray(
            u,
            dims=("lat", "lon"),
            coords={
                "lon": ("lon", lon, {"units": "degrees_east"}),
                "lat": ("lat", lat, {"units": "degrees_north"}),
            },
        )
        v_da = xr.DataArray(v, dims=("lat", "lon"), coords=u_da.coords)

        xm = np.linspace(-1.5e6, 1.5e6, 8)
        ym = np.linspace(-1.0e6, 1.0e6, 6)

        fig = plt.figure(figsize=(8, 4))
        ax_proj = fig.add_subplot(1, 2, 1, projection=ccrs.Mercator())
        ax_geo = fig.add_subplot(1, 2, 2, projection=ccrs.PlateCarree())
        try:
            with pytest.warns(UserWarning) as rec:
                streamline(ax_proj, lon, lat, u, v, density=0.6)
            msg = str(rec[0].message)
            assert "streamline()" in msg
            assert "Mercator" in msg
            assert "transform=ccrs.PlateCarree()" in msg
            assert "transform=ax.projection" in msg

            with pytest.warns(UserWarning, match=r"streamline\(\).*Mercator"):
                streamline(ax_proj, u_da, v_da, density=0.6)

            with warnings.catch_warnings(record=True) as silent_rec:
                warnings.simplefilter("always", UserWarning)
                streamline(ax_geo, lon, lat, u, v, density=0.6)
                streamline(ax_proj, lon, lat, u, v, transform=ccrs.PlateCarree(), density=0.6)
                streamline(ax_proj, lon, lat, u, v, transform=ax_proj.projection, density=0.6)
                streamline(ax_proj, xm, ym, u, v, density=0.6)
                streamline(
                    ax_proj,
                    lon,
                    lat,
                    u,
                    v,
                    transform=ccrs.PlateCarree(),
                    regrid_shape=(6, 5),
                    density=0.6,
                )
            user_warns = [w for w in silent_rec if issubclass(w.category, UserWarning)]
            assert not user_warns, [str(w.message) for w in user_warns]
        finally:
            plt.close(fig)

    def test_trace_ncl_streamlines_rejects_bool_and_preserves_int_bounds(self):
        from skybornplot._plot_rs import nclstream as rs_nclstream

        x = np.linspace(0.0, 10.0, 6, dtype=np.float64)
        y = np.linspace(0.0, 10.0, 5, dtype=np.float64)
        xx, yy = np.meshgrid(x, y, indexing="xy")
        u = np.ones_like(xx, dtype=np.float64)
        v = np.zeros_like(yy, dtype=np.float64)
        disp = np.stack([xx * 10.0, yy * 10.0], axis=-1)
        cell_valid = np.ones((len(y) - 1, len(x) - 1), dtype=bool)

        base_args = (u, v, x, y, disp, cell_valid, 0.0, 0.0, 100.0, 100.0, 2.0, 12.0)

        positive_int_params = (
            "line_start_stride",
            "arrow_stride",
            "length_check_count",
            "max_steps_per_direction",
            "inverse_max_iters",
            "boundary_bisect_iters",
        )
        nonneg_int_params = ("self_exclusion_boxes",)

        for param in positive_int_params + nonneg_int_params:
            for bad_bool in (True, False, np.bool_(True), np.bool_(False)):
                with pytest.raises(ValueError, match=rf"{param} must be numeric, not bool"):
                    rs_nclstream.trace_ncl_streamlines(*base_args, **{param: bad_bool})

        for param in positive_int_params:
            for bad_val in (0, -1):
                with pytest.raises(ValueError, match=rf"{param} must be >= 1"):
                    rs_nclstream.trace_ncl_streamlines(*base_args, **{param: bad_val})

        with pytest.raises(ValueError, match=r"self_exclusion_boxes must be >= 0"):
            rs_nclstream.trace_ncl_streamlines(*base_args, self_exclusion_boxes=-1)

        # Boundary value 0 for self_exclusion_boxes and explicit None defaults must succeed.
        res_default = rs_nclstream.trace_ncl_streamlines(
            *base_args,
            line_start_stride=None,
            arrow_stride=None,
            length_check_count=None,
            self_exclusion_boxes=0,
        )
        assert res_default[0].ndim == 2 and res_default[0].shape[1] == 2
