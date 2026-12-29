"""Regression tests for Issue #28: divergent stagnation cutoffs and S-curve guards."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.transforms import IdentityTransform

from skybornplot import curly_vector
from skybornplot._core.geometry import _evaluate_ncl_display_curve
from skybornplot.nclcurly_core import _ncl_curly_core as rs_nclcurly


def _curve_from_headings(headings_deg: list[float], step_len: float = 10.0) -> np.ndarray:
    pts = [np.array([0.0, 0.0], dtype=float)]
    for deg in headings_deg:
        rad = np.deg2rad(deg)
        pts.append(pts[-1] + step_len * np.array([np.cos(rad), np.sin(rad)]))
    return np.asarray(pts, dtype=float)


def _measure_curve_metrics(disp_pts: np.ndarray) -> dict[str, float]:
    segs = np.diff(disp_pts, axis=0)
    lens = np.hypot(segs[:, 0], segs[:, 1])
    valid = lens > 1e-6
    segs = segs[valid]
    lens = lens[valid]
    arc = float(lens.sum())
    chord = float(np.hypot(*(disp_pts[-1] - disp_pts[0])))
    tortuosity = arc / max(chord, 1e-12)
    if len(segs) < 2:
        return {
            "max_step_turn": 0.0,
            "total_turn": 0.0,
            "minor_turn": 0.0,
            "tortuosity": tortuosity,
        }
    dirs = segs / lens[:, None]
    dots = np.clip(np.sum(dirs[:-1] * dirs[1:], axis=1), -1.0, 1.0)
    angs = np.degrees(np.arccos(dots))
    cross = dirs[:-1, 0] * dirs[1:, 1] - dirs[:-1, 1] * dirs[1:, 0]
    pos_turn = float(np.sum(angs[cross > 1e-6]))
    neg_turn = float(np.sum(angs[cross < -1e-6]))
    return {
        "max_step_turn": float(angs.max()),
        "total_turn": float(angs.sum()),
        "minor_turn": min(pos_turn, neg_turn),
        "tortuosity": tortuosity,
    }


def _multipole_divergent_field():
    lon = np.linspace(0.0, 360.0, 145)
    lat = np.linspace(-60.0, 60.0, 49)
    lon2d, lat2d = np.meshgrid(lon, lat, indexing="xy")
    poles = [
        (115.0, 10.0, -1.0, 16.0, 12.0),
        (155.0, -8.0, 0.9, 14.0, 11.0),
        (210.0, 6.0, -0.85, 18.0, 12.0),
        (265.0, -12.0, 0.95, 16.0, 12.0),
        (55.0, 18.0, 0.8, 15.0, 11.0),
        (80.0, -18.0, -0.75, 15.0, 11.0),
        (315.0, 12.0, -0.8, 16.0, 12.0),
    ]
    u = np.zeros_like(lon2d)
    v = np.zeros_like(lon2d)
    for x0, y0, amp, sx, sy in poles:
        g = amp * np.exp(-0.5 * (((lon2d - x0) / sx) ** 2 + ((lat2d - y0) / sy) ** 2))
        u += -g * (lon2d - x0) / (sx**2)
        v += -g * (lat2d - y0) / (sy**2)
    scale = 4.0 / float(np.max(np.hypot(u, v)))
    return lon, lat, u * scale, v * scale, poles


def test_python_and_rust_curve_validation_parity():
    cases = [
        ("straight", _curve_from_headings([0.0, 0.0, 0.0]), True, {}),
        ("smooth_c_wobble", _curve_from_headings([0.0, 18.0, 36.0, 54.0, 53.5]), True, {}),
        ("step_kink_42", _curve_from_headings([0.0, 42.0]), False, {}),
        (
            "step_kink_42_relaxed",
            _curve_from_headings([0.0, 42.0]),
            True,
            {"max_step_turn": 45.0},
        ),
        ("monotonic_hook_105", _curve_from_headings([0.0, 35.0, 70.0, 105.0]), False, {}),
        (
            "monotonic_hook_105_relaxed",
            _curve_from_headings([0.0, 35.0, 70.0, 105.0]),
            True,
            {"max_total_turn": 110.0, "max_tortuosity": 1.30},
        ),
        ("tortuous_arc_1p195", _curve_from_headings([0.0, 30.0, 60.0, 90.0]), False, {}),
        ("mild_s_curve", _curve_from_headings([0.0, 8.0, 0.0]), True, {}),
        ("wormy_s_curve", _curve_from_headings([0.0, 12.0, 0.0, -12.0]), False, {}),
        (
            "s_total_over_48",
            _curve_from_headings([0.0, 21.0, 42.0, 36.0]),
            False,
            {},
        ),
    ]
    for label, curve, expected, kwargs in cases:
        py_disp, py_failed = _evaluate_ncl_display_curve(curve, IdentityTransform(), **kwargs)
        assert not py_failed, label
        py_ok = py_disp is not None
        rs_ok = rs_nclcurly.validate_display_curve(curve, 500.0, 500.0, **kwargs)
        assert py_ok is expected, f"{label}: python returned {py_ok}, expected {expected}"
        assert rs_ok is expected, f"{label}: rust returned {rs_ok}, expected {expected}"


def test_multipole_divergent_field_eliminates_wormy_glyphs_and_overshoot():
    lon, lat, u, v, poles = _multipole_divergent_field()
    fig, ax = plt.subplots(figsize=(9, 4), dpi=150)
    try:
        ax.set_xlim(0.0, 360.0)
        ax.set_ylim(-60.0, 60.0)
        cv = curly_vector(
            ax,
            lon,
            lat,
            u,
            v,
            density=1.2,
            ref_magnitude=2.0,
            ref_length=0.055,
            min_frac_length=0.3,
            arrowstyle="-|>",
        )
        fig.canvas.draw()
        shafts = cv.lines.get_segments()
        assert len(shafts) >= 1290
        for seg in shafts:
            disp = ax.transData.transform(seg)
            metrics = _measure_curve_metrics(disp)
            assert metrics["max_step_turn"] <= 36.0 + 1e-6
            assert metrics["total_turn"] <= 95.0 + 1e-6
            assert metrics["minor_turn"] <= 10.0 + 1e-6
            assert metrics["tortuosity"] <= 1.18 + 1e-6
            assert rs_nclcurly.validate_display_curve(disp, float(ax.bbox.width), float(ax.bbox.height))

        # No glyph around the interior poles should trace straight across a pole center
        for px, py, *_ in poles:
            for seg in shafts:
                dists = np.hypot(seg[:, 0] - px, seg[:, 1] - py)
                if np.min(dists) < 0.8 and len(seg) >= 4:
                    dirs = np.diff(seg, axis=0)
                    se_dot = float(np.dot(dirs[0], dirs[-1]))
                    assert se_dot > 0.0, f"glyph crossed pole ({px}, {py})"
    finally:
        plt.close(fig)


def test_near_sink_explicit_seeds_render_without_dropping_or_overshooting():
    xs = np.linspace(-10.0, 10.0, 81)
    ys = np.linspace(-10.0, 10.0, 81)
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    r2 = xx**2 + yy**2
    u = -xx * np.exp(-r2 / 18.0)
    v = -yy * np.exp(-r2 / 18.0)

    seeds = np.array(
        [
            [-1.5, 0.2],
            [-0.6, 0.1],
            [-0.4, 0.2],
            [0.15, 0.05],
            [-0.08, 0.06],
            [0.0, 0.7],
        ],
        dtype=float,
    )

    fig, ax = plt.subplots(figsize=(6, 6), dpi=150)
    try:
        ax.set_xlim(-10.0, 10.0)
        ax.set_ylim(-10.0, 10.0)
        cv = curly_vector(
            ax,
            xs,
            ys,
            u,
            v,
            start_points=seeds,
            min_distance=1e-4,
            ref_magnitude=0.8,
            ref_length=0.10,
            min_frac_length=0.35,
            arrowstyle="-|>",
        )
        shafts = cv.lines.get_segments()
        assert len(shafts) == len(seeds)
        for seg in shafts:
            disp = ax.transData.transform(seg)
            metrics = _measure_curve_metrics(disp)
            assert metrics["max_step_turn"] <= 36.0 + 1e-6
            assert metrics["minor_turn"] <= 10.0 + 1e-6
            # Every vector starts and ends on the same side of the origin
            assert float(np.dot(seg[0], seg[-1])) > 0.0
    finally:
        plt.close(fig)


def test_rotational_cyclone_and_rossby_jet_preserve_smooth_glyphs():
    xs = np.linspace(-10.0, 10.0, 81)
    ys = np.linspace(-10.0, 10.0, 81)
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    r2 = xx**2 + yy**2
    u_cyc = -yy * np.exp(-r2 / 18.0)
    v_cyc = xx * np.exp(-r2 / 18.0)

    fig, ax = plt.subplots(figsize=(6, 6), dpi=150)
    try:
        ax.set_xlim(-10.0, 10.0)
        ax.set_ylim(-10.0, 10.0)
        cv = curly_vector(
            ax,
            xs,
            ys,
            u_cyc,
            v_cyc,
            density=1.0,
            ref_length=0.08,
            min_frac_length=0.2,
            arrowstyle="-|>",
        )
        shafts = cv.lines.get_segments()
        assert len(shafts) >= 850
        max_tot_turn = max(
            _measure_curve_metrics(ax.transData.transform(seg))["total_turn"] for seg in shafts
        )
        assert max_tot_turn > 25.0
    finally:
        plt.close(fig)

    lon = np.linspace(0.0, 360.0, 145)
    lat = np.linspace(-60.0, 60.0, 49)
    lon2d, lat2d = np.meshgrid(lon, lat, indexing="xy")
    u_jet = 20.0 * np.exp(-(((lat2d - 35.0) / 18.0) ** 2)) + 4.0 * np.cos(np.deg2rad(3.0 * lon2d)) * np.cos(
        np.deg2rad(2.0 * lat2d)
    )
    v_jet = 10.0 * np.sin(np.deg2rad(3.0 * lon2d)) * np.exp(-(((lat2d - 35.0) / 22.0) ** 2))

    fig2, ax2 = plt.subplots(figsize=(9, 4), dpi=150)
    try:
        ax2.set_xlim(0.0, 360.0)
        ax2.set_ylim(-60.0, 60.0)
        cv2 = curly_vector(
            ax2,
            lon,
            lat,
            u_jet,
            v_jet,
            density=1.2,
            ref_magnitude=15.0,
            ref_length=0.055,
            min_frac_length=0.2,
            arrowstyle="-|>",
        )
        assert len(cv2.lines.get_segments()) >= 1200
    finally:
        plt.close(fig2)


def test_trace_and_validation_reject_invalid_configs():
    straight = np.array([[0.0, 0.0], [10.0, 0.0]], dtype=float)
    with pytest.raises(ValueError, match="max_step_turn"):
        _evaluate_ncl_display_curve(straight, IdentityTransform(), max_step_turn=0.0)
    with pytest.raises(ValueError, match="max_tortuosity"):
        _evaluate_ncl_display_curve(straight, IdentityTransform(), max_tortuosity=0.9)
    with pytest.raises(ValueError, match="max_tortuosity"):
        rs_nclcurly.validate_display_curve(straight, 100.0, 100.0, max_tortuosity=0.9)
    with pytest.raises(ValueError, match="max_step_turn"):
        rs_nclcurly.validate_display_curve(straight, 100.0, 100.0, max_step_turn=float("nan"))

    u = np.ones((3, 3), dtype=float)
    v = np.zeros((3, 3), dtype=float)
    gx, gy = np.meshgrid(np.arange(3, dtype=float), np.arange(3, dtype=float))
    disp = np.stack([gx * 10.0, gy * 10.0], axis=-1)
    cv = np.ones((2, 2), dtype=bool)
    with pytest.raises(ValueError, match="min_speed_ratio"):
        rs_nclcurly.trace_ncl_direction(
            u,
            v,
            disp,
            cv,
            0.0,
            0.0,
            1.0,
            1.0,
            1.0,
            1.0,
            10.0,
            1.0,
            2.0,
            1.0,
            0.0,
            0.0,
            20.0,
            20.0,
            32,
            False,
            min_speed_ratio=1.0,
        )
    with pytest.raises(ValueError, match="min_speed_ratio"):
        rs_nclcurly.trace_ncl_glyphs_batch(
            u,
            v,
            disp,
            cv,
            0.0,
            0.0,
            1.0,
            1.0,
            np.array([[1.0, 1.0]]),
            np.array([10.0]),
            "center",
            2.0,
            1.0,
            0.0,
            0.0,
            20.0,
            20.0,
            min_speed_ratio=-0.1,
        )
