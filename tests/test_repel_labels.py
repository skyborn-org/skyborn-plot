"""Tests for Pure-Rust force-directed label repulsion (skybornplot.repel_labels)."""

from __future__ import annotations

import os
import subprocess
import sys

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.patches import Circle

import skybornplot as splt
from skybornplot._plot_rs import repel as _rs_repel

matplotlib.use("Agg")


def _cluster_dataset(n: int = 34, seed: int = 7) -> tuple[np.ndarray, np.ndarray, list[str]]:
    rng = np.random.default_rng(seed)
    x = np.concatenate(
        [
            rng.normal(2.8, 0.35, n // 2),
            rng.normal(3.9, 0.45, n - n // 2),
        ]
    )
    y = 0.52 * x + rng.normal(0.0, 0.14, n)
    labels = [f"CMIP6-{i:02d}" for i in range(n)]
    return x, y, labels


def _measure_rendered_bboxes_px(fig, texts: list) -> list:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    return [t.get_window_extent(renderer=renderer) for t in texts]


def test_repel_dense_cmip6_cluster_zero_overlaps_and_in_bounds() -> None:
    x, y, labels = _cluster_dataset(n=34)
    fig, ax = plt.subplots(figsize=(6.0, 4.5), dpi=100)
    ax.scatter(x, y, s=18)
    ax.set_xlim(1.5, 5.5)
    ax.set_ylim(0.5, 2.8)

    res = splt.repel_labels(
        ax,
        x,
        y,
        labels,
        padding_pt=2.0,
        point_padding_pt=4.0,
        leader_min_dist_pt=6.0,
        text_kwargs={"fontsize": 6.5},
    )

    assert res.overlaps == 0
    assert res.point_overlaps == 0
    assert len(res.texts) == len(labels)
    assert res.leaders is not None

    bboxes = _measure_rendered_bboxes_px(fig, res.texts)
    ax_box = ax.get_window_extent(renderer=fig.canvas.get_renderer())
    for i, bb in enumerate(bboxes):
        assert bb.x0 >= ax_box.x0 - 1.5
        assert bb.x1 <= ax_box.x1 + 1.5
        assert bb.y0 >= ax_box.y0 - 1.5
        assert bb.y1 <= ax_box.y1 + 1.5
        for j in range(i + 1, len(bboxes)):
            assert not bboxes[i].overlaps(bboxes[j])

    # Every rendered text box must also stay clear of all anchor points.
    pts_px = ax.transData.transform(np.column_stack([x, y]))
    for bb in bboxes:
        for px, py in pts_px:
            inside = (bb.x0 <= px <= bb.x1) and (bb.y0 <= py <= bb.y1)
            assert not inside


def test_repel_inplace_texts_and_custom_alignment() -> None:
    rng = np.random.default_rng(11)
    x = rng.normal(0.0, 0.25, 16)
    y = rng.normal(0.0, 0.25, 16)
    fig, ax = plt.subplots(figsize=(5.5, 4.0), dpi=100)
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.5, 1.5)
    ax.scatter(x, y, s=16)

    texts = [
        ax.text(xi, yi, f"M{i}", ha="left", va="bottom", fontsize=7.5) for i, (xi, yi) in enumerate(zip(x, y))
    ]
    res = splt.repel_labels(ax, texts, padding_pt=2.0, point_padding_pt=4.0)

    assert res.texts == texts
    assert res.overlaps == 0
    assert res.point_overlaps == 0

    bboxes = _measure_rendered_bboxes_px(fig, res.texts)
    ax_box = ax.get_window_extent(renderer=fig.canvas.get_renderer())
    for i, bb in enumerate(bboxes):
        assert bb.x0 >= ax_box.x0 - 1.5
        assert bb.x1 <= ax_box.x1 + 1.5
        assert bb.y0 >= ax_box.y0 - 1.5
        assert bb.y1 <= ax_box.y1 + 1.5
        for j in range(i + 1, len(bboxes)):
            assert not bboxes[i].overlaps(bboxes[j])


def test_repel_log_and_polar_axes() -> None:
    # Log-scale axes
    fig_log, ax_log = plt.subplots(figsize=(5.0, 4.0), dpi=100)
    ax_log.set_xscale("log")
    ax_log.set_yscale("log")
    x_log = np.array([1.2, 1.25, 1.3, 1.35, 10.0, 10.5, 11.0, 12.0])
    y_log = np.array([20.0, 21.0, 22.0, 23.0, 500.0, 510.0, 520.0, 530.0])
    ax_log.scatter(x_log, y_log)
    ax_log.set_xlim(0.8, 50.0)
    ax_log.set_ylim(10.0, 1000.0)

    res_log = splt.repel_labels(
        x_log, y_log, [f"L{i}" for i in range(len(x_log))], ax=ax_log, text_kwargs={"fontsize": 7}
    )
    assert res_log.overlaps == 0
    assert res_log.point_overlaps == 0
    assert res_log.leaders is not None
    assert res_log.leaders.get_transform() is ax_log.transAxes
    bboxes_log = _measure_rendered_bboxes_px(fig_log, res_log.texts)
    for i in range(len(bboxes_log)):
        for j in range(i + 1, len(bboxes_log)):
            assert not bboxes_log[i].overlaps(bboxes_log[j])

    # Polar axes
    fig_pol, ax_pol = plt.subplots(figsize=(4.8, 4.8), dpi=100, subplot_kw={"projection": "polar"})
    theta = np.linspace(0.2, 1.1, 10)
    radii = np.linspace(0.45, 0.55, 10)
    ax_pol.scatter(theta, radii)
    ax_pol.set_ylim(0.0, 1.0)
    res_pol = splt.repel_labels(
        ax_pol, theta, radii, [f"P{i}" for i in range(len(theta))], text_kwargs={"fontsize": 7}
    )
    assert res_pol.overlaps == 0
    assert res_pol.point_overlaps == 0
    assert res_pol.leaders is not None
    assert res_pol.leaders.get_transform() is ax_pol.transAxes
    bboxes_pol = _measure_rendered_bboxes_px(fig_pol, res_pol.texts)
    for i in range(len(bboxes_pol)):
        for j in range(i + 1, len(bboxes_pol)):
            assert not bboxes_pol[i].overlaps(bboxes_pol[j])


@pytest.mark.parametrize("proj_name", ["PlateCarree", "Robinson", "Orthographic", "LambertConformal"])
def test_repel_cartopy_geoaxes(proj_name: str) -> None:
    ccrs = pytest.importorskip("cartopy.crs")
    if proj_name == "PlateCarree":
        proj = ccrs.PlateCarree()
    elif proj_name == "Robinson":
        proj = ccrs.Robinson()
    elif proj_name == "Orthographic":
        proj = ccrs.Orthographic(central_longitude=110.0, central_latitude=30.0)
    else:
        proj = ccrs.LambertConformal(central_longitude=110.0, central_latitude=35.0)

    fig = plt.figure(figsize=(6.0, 4.5), dpi=100)
    ax = fig.add_subplot(1, 1, 1, projection=proj)
    if proj_name in {"PlateCarree", "LambertConformal"}:
        ax.set_extent([95.0, 130.0, 18.0, 45.0], crs=ccrs.PlateCarree())
    else:
        ax.set_global()

    lons = np.array([114.0, 115.0, 116.4, 117.2, 121.5, 113.3, 104.1, 108.9, 118.8, -60.0])
    lats = np.array([30.5, 31.2, 39.9, 39.1, 31.2, 23.1, 30.6, 34.3, 32.1, -15.0])
    labels = ["WH", "HB", "BJ", "TJ", "SH", "GZ", "CD", "XA", "NJ", "SA"]
    # For non-global projections, include a far-side/non-visible station on Orthographic
    # to confirm clean omission without crashing.
    ax.scatter(lons, lats, s=16, transform=ccrs.PlateCarree())

    res = splt.repel_labels(
        ax,
        lons,
        lats,
        labels,
        transform=ccrs.PlateCarree(),
        padding_pt=1.5,
        point_padding_pt=3.0,
        text_kwargs={"fontsize": 6.5},
    )
    assert res.overlaps == 0
    assert res.point_overlaps == 0
    if proj_name == "Orthographic":
        # South America (-60, -15) is on the far side of (110E, 30N) Orthographic globe.
        assert not res.texts[-1].get_visible()
        assert np.isnan(res.positions[-1, 0])
        res.set_visible(False)
        assert not any(t.get_visible() for t in res.texts)
        res.set_visible(True)
        assert res.texts[0].get_visible()
        assert not res.texts[-1].get_visible()


def test_repel_edge_cases_nan_empty_single_max_iter_avoid_xy_and_validation() -> None:
    fig, ax = plt.subplots(figsize=(5.0, 4.0), dpi=100)
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 10.0)

    # Empty input
    empty = splt.repel_labels(ax, [], [], [])
    assert empty.texts == []
    assert empty.overlaps == 0
    assert empty.positions.shape == (0, 2)

    # Single label without obstacles stays cleanly at its anchor
    single = splt.repel_labels(ax, [5.0], [5.0], ["Solo"], avoid_points=False)
    assert single.overlaps == 0
    assert len(single.texts) == 1
    assert np.allclose(single.texts[0].get_position(), [5.0, 5.0], atol=1e-2)
    single.remove()

    # NaN coordinates are hidden cleanly while valid ones are solved
    mixed = splt.repel_labels(
        ax,
        [3.0, np.nan, 3.05, np.inf],
        [4.0, 5.0, 4.02, 5.0],
        ["A", "NaN_X", "B", "Inf_X"],
        avoid_xy=(np.array([3.02, np.nan]), np.array([4.01, 2.0])),
    )
    assert mixed.texts[0].get_visible()
    assert not mixed.texts[1].get_visible()
    assert mixed.texts[2].get_visible()
    assert not mixed.texts[3].get_visible()
    assert mixed.overlaps == 0
    mixed.remove()

    # max_iter=0 keeps overlapping boxes at anchor
    no_iter = splt.repel_labels(
        ax,
        [5.0, 5.01],
        [5.0, 5.0],
        ["LongLabelA", "LongLabelB"],
        max_iter=0,
    )
    assert no_iter.iterations == 0
    assert no_iter.overlaps >= 1
    no_iter.remove()

    # Validation checks
    with pytest.raises(ValueError, match="matching 1D lengths"):
        splt.repel_labels(ax, [1.0, 2.0], [1.0], ["a", "b"])
    with pytest.raises(ValueError, match="matching 1D lengths"):
        splt.repel_labels(ax, [[1.0, 2.0], [3.0, 4.0]], [1.0, 2.0, 3.0, 4.0], ["a", "b", "c", "d"])
    with pytest.raises(ValueError, match="finite and non-negative"):
        splt.repel_labels(ax, [1.0], [1.0], ["a"], padding_pt=-1.0)
    with pytest.raises(ValueError, match="finite and non-negative"):
        splt.repel_labels(ax, [1.0], [1.0], ["a"], padding_pt=True)
    with pytest.raises(ValueError, match="numeric, not bool"):
        _rs_repel.solve_repel_labels(
            np.array([[100.0, 100.0]]),
            np.array([[20.0, 10.0]]),
            0.0,
            0.0,
            400.0,
            400.0,
            max_iter=True,
        )
    with pytest.raises(TypeError, match="Unsupported solver keyword argument"):
        splt.repel_labels(ax, [1.0], [1.0], ["a"], unknown_solver_opt=123)

    # Zero force_repel, zero force_pull, fallback_rings=0, and avoid_xy 2-tuple of pairs
    edge_cfg = splt.repel_labels(
        ax,
        [2.0, 2.01],
        [2.0, 2.0],
        ["E0", "E1"],
        avoid_xy=((2.05, 2.05), (8.0, 8.0)),
        force_repel=0.0,
        force_pull=0.0,
        fallback_rings=0,
        leader_lines=False,
    )
    assert edge_cfg.leaders is None
    patch = Circle((2.0, 2.0), radius=1.0, transform=ax.transData)
    edge_cfg.set_clip_path(patch)
    edge_cfg.set_zorder(7.0)
    edge_cfg.set_visible(False)
    edge_cfg.set_visible(True)
    edge_cfg.remove()


def test_repel_bbox_patch_multiline_rotation_and_leader_zorder() -> None:
    x = np.array([2.5, 2.55, 2.6, 2.52, 2.58, 2.63])
    y = np.array([2.5, 2.52, 2.48, 2.56, 2.54, 2.51])
    labels = ["Line1\nLine2", "B-box", "Rot", "D", "E", "F"]
    fig, ax = plt.subplots(figsize=(5.5, 4.5), dpi=100)
    ax.set_xlim(1.0, 4.0)
    ax.set_ylim(1.0, 4.0)
    ax.scatter(x, y, s=18)

    res = splt.repel_labels(
        ax,
        x,
        y,
        labels,
        padding_pt=3.0,
        point_padding_pt=5.0,
        leader_kwargs={"zorder": 1.0},
        text_kwargs={
            "fontsize": 7.0,
            "rotation": 12.0,
            "bbox": {"boxstyle": "round,pad=0.4", "fc": "white", "ec": "0.3"},
        },
    )
    assert res.overlaps == 0
    assert res.point_overlaps == 0
    assert res.leaders is not None and res._refresh_hook is not None
    assert res._refresh_hook.get_zorder() < res.leaders.get_zorder()

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    patch_boxes = []
    for t in res.texts:
        bp = t.get_bbox_patch()
        assert bp is not None
        patch_boxes.append(bp.get_window_extent(renderer=renderer))
    for i in range(len(patch_boxes)):
        for j in range(i + 1, len(patch_boxes)):
            assert not patch_boxes[i].overlaps(patch_boxes[j])

    # Zoom update keeps refresh hook strictly ordered before custom low-zorder leaders.
    ax.set_xlim(1.8, 3.2)
    fig.canvas.draw()
    assert res.overlaps == 0


def test_repel_determinism_seeds_and_leader_lines() -> None:
    x = np.full(8, 5.0)
    y = np.full(8, 5.0)
    labels = [f"S{i}" for i in range(8)]

    fig1, ax1 = plt.subplots(figsize=(5.0, 4.0), dpi=100)
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 10)
    r0_a = splt.repel_labels(ax1, x, y, labels, seed=0, leader_lines=False)
    assert r0_a.leaders is None

    fig2, ax2 = plt.subplots(figsize=(5.0, 4.0), dpi=100)
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 10)
    r0_b = splt.repel_labels(
        ax2,
        x,
        y,
        labels,
        seed=0,
        leader_lines=True,
        leader_min_dist_pt=4.0,
        leader_kwargs={"color": "crimson", "linewidth": 1.25},
    )
    assert np.array_equal(r0_a.positions, r0_b.positions)
    assert r0_b.leaders is not None
    assert len(r0_b.leaders.get_segments()) > 0
    assert np.allclose(r0_b.leaders.get_linewidth(), 1.25)

    fig3, ax3 = plt.subplots(figsize=(5.0, 4.0), dpi=100)
    ax3.set_xlim(0, 10)
    ax3.set_ylim(0, 10)
    r42 = splt.repel_labels(ax3, x, y, labels, seed=42)
    assert not np.allclose(r0_a.positions, r42.positions)

    # seed=None produces valid non-overlapping output too
    fig4, ax4 = plt.subplots(figsize=(5.0, 4.0), dpi=100)
    ax4.set_xlim(0, 10)
    ax4.set_ylim(0, 10)
    r_none = splt.repel_labels(ax4, x, y, labels, seed=None)
    assert r_none.overlaps == 0


def test_repel_leader_endpoints_clip_to_box_border() -> None:
    anchors = np.array([[100.0, 100.0], [200.0, 200.0]], dtype=np.float64)
    sizes = np.array([[40.0, 20.0], [40.0, 20.0]], dtype=np.float64)
    # Place boxes cleanly separated via max_iter=0 check on direct kernel with well-spaced anchors:
    pos, segs, indices, overlaps, _, _ = _rs_repel.solve_repel_labels(
        anchors,
        sizes,
        0.0,
        0.0,
        400.0,
        400.0,
        obstacles=anchors,
        padding_px=2.0,
        point_padding_px=6.0,
        leader_min_dist_px=4.0,
        leader_inset_px=1.0,
    )
    assert overlaps == 0
    assert len(segs) == len(indices)
    for k, seg in enumerate(segs):
        idx = int(indices[k])
        ax_pt, ay_pt = anchors[idx]
        ex_pt, ey_pt = seg[1]
        cx, cy = pos[idx]
        hw = 0.5 * sizes[idx, 0] - 1.0
        hh = 0.5 * sizes[idx, 1] - 1.0
        # Segment start matches anchor and segment end lies on/inside the inset box rectangle.
        assert np.allclose(seg[0], [ax_pt, ay_pt], atol=1e-9)
        assert (cx - hw - 1e-6) <= ex_pt <= (cx + hw + 1e-6)
        assert (cy - hh - 1e-6) <= ey_pt <= (cy + hh + 1e-6)
        assert np.hypot(ex_pt - ax_pt, ey_pt - ay_pt) >= 4.0 - 1e-6


def test_repel_broadphase_vs_pairwise_parity() -> None:
    rng = np.random.default_rng(123)
    n = 60
    anchors = np.column_stack(
        [
            rng.uniform(80.0, 520.0, n),
            rng.uniform(60.0, 380.0, n),
        ]
    )
    sizes = np.column_stack(
        [
            rng.uniform(28.0, 52.0, n),
            np.full(n, 13.0),
        ]
    )
    _, _, _, ov_bp, pov_bp, _ = _rs_repel.solve_repel_labels(
        anchors,
        sizes,
        20.0,
        20.0,
        580.0,
        420.0,
        obstacles=anchors,
        padding_px=2.0,
        point_padding_px=3.0,
        broadphase_threshold=4,
    )
    _, _, _, ov_pw, pov_pw, _ = _rs_repel.solve_repel_labels(
        anchors,
        sizes,
        20.0,
        20.0,
        580.0,
        420.0,
        obstacles=anchors,
        padding_px=2.0,
        point_padding_px=3.0,
        broadphase_threshold=1000,
    )
    assert ov_bp == 0 and ov_pw == 0
    assert pov_bp == 0 and pov_pw == 0


def test_repel_dynamic_refresh_spy_and_lifecycle_clip_path() -> None:
    x, y, labels = _cluster_dataset(n=20)
    fig, ax = plt.subplots(figsize=(5.5, 4.0), dpi=100)
    ax.set_xlim(1.5, 5.5)
    ax.set_ylim(0.5, 2.8)
    ax.scatter(x, y, s=14)

    res = splt.repel_labels(ax, x, y, labels, text_kwargs={"fontsize": 6.5})
    assert res._geometry is not None

    call_count = 0
    orig_rebuild = res._geometry.rebuild

    def spy_rebuild(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        return orig_rebuild(*args, **kwargs)

    res._geometry.rebuild = spy_rebuild

    # Initial draw with unchanged view must trigger zero rebuilds.
    fig.canvas.draw()
    assert call_count == 0

    # Zooming axes must trigger exactly one rebuild on draw (no recursion).
    pos_before = res.positions.copy()
    ax.set_xlim(2.2, 4.2)
    fig.canvas.draw()
    assert call_count == 1
    assert not np.allclose(res.positions, pos_before)

    # Another draw with unchanged zoomed view must stay at count == 1.
    fig.canvas.draw()
    assert call_count == 1

    # Figure resize must trigger exactly one additional rebuild.
    fig.set_size_inches(7.0, 5.0)
    fig.canvas.draw()
    assert call_count == 2
    assert res.overlaps == 0

    # Clip path and visibility/zorder propagation
    patch = Circle((3.2, 1.7), radius=0.8, transform=ax.transData)
    res.set_clip_path(patch)
    for t in res.texts:
        assert t.get_clip_on()
        assert t.get_clip_path() is not None
    assert res.leaders is not None
    assert res.leaders.get_clip_path() is not None

    res.set_zorder(12.0)
    assert res.texts[0].get_zorder() == 12.0
    assert res.leaders.get_zorder() == 11.5

    res.set_visible(False)
    assert not res.texts[0].get_visible()
    assert not res.leaders.get_visible()

    # Removal cleans all texts, leaders, and refresh hook
    hook = res._refresh_hook
    res.remove()
    assert hook not in ax.artists
    assert res.leaders not in ax.collections
    for t in res.texts:
        assert t not in ax.texts

    # Verify _PlotSetBase.set_clip_path works uniformly on StreamlinePlotSet as well.
    gx = np.linspace(0.0, 4.0, 12)
    gy = np.linspace(0.0, 4.0, 12)
    uu = np.ones((12, 12))
    vv = np.zeros((12, 12))
    s_res = splt.streamline(ax, gx, gy, uu, vv, arrowstyle="-|>")
    s_res.set_clip_path(patch)
    assert s_res.lines.get_clip_path() is not None
    assert s_res.arrows[0].get_clip_path() is not None
    s_res.remove()


def test_top_level_import_stays_lazy_for_repel_labels() -> None:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            (
                "import sys, skybornplot; "
                "assert 'repel_labels' in skybornplot.__all__; "
                "loaded = [m for m in ('numpy', 'matplotlib', 'cartopy', 'xarray', 'scipy') if m in sys.modules]; "
                "assert not loaded, f'eagerly imported: {loaded}'"
            ),
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_repel_labels_geoaxes_missing_transform_warning_guardrail() -> None:
    import warnings

    ccrs = pytest.importorskip("cartopy.crs")
    xr = pytest.importorskip("xarray")

    lons = np.array([-10.0, 0.0, 10.0])
    lats = np.array([25.0, 35.0, 45.0])
    labels = ["A", "B", "C"]
    lon_da = xr.DataArray(lons, dims=("pt",), attrs={"standard_name": "longitude", "units": "degrees_east"})
    lat_da = xr.DataArray(lats, dims=("pt",), attrs={"standard_name": "latitude", "units": "degrees_north"})

    fig = plt.figure(figsize=(8, 4), dpi=100)
    ax_proj = fig.add_subplot(1, 2, 1, projection=ccrs.Robinson())
    ax_geo = fig.add_subplot(1, 2, 2, projection=ccrs.PlateCarree())
    try:
        # 1. Degree-range coordinates on projected GeoAxes without transform -> warns
        with pytest.warns(UserWarning) as rec:
            splt.repel_labels(ax_proj, lons, lats, labels, max_iter=50)
        msg = str(rec[0].message)
        assert "repel_labels()" in msg
        assert "Robinson" in msg
        assert "transform=ccrs.PlateCarree()" in msg
        assert "transform=ax.projection" in msg

        # 2. CF geographic metadata coordinates without transform -> warns
        with pytest.warns(UserWarning, match=r"repel_labels\(\).*Robinson"):
            splt.repel_labels(ax_proj, lon_da, lat_da, labels, max_iter=50)

        # 2b. Existing Text artists using axes.transData with degree-like coords -> warns
        transdata_texts = [ax_proj.text(lo, la, lbl) for lo, la, lbl in zip(lons, lats, labels)]
        with pytest.warns(UserWarning, match=r"repel_labels\(\).*Robinson"):
            splt.repel_labels(ax_proj, transdata_texts, max_iter=50)

        # 2c. Degree-like avoid_xy obstacles without transform -> warns even when texts carry PlateCarree
        geo_texts = [
            ax_proj.text(lo, la, lbl, transform=ccrs.PlateCarree()) for lo, la, lbl in zip(lons, lats, labels)
        ]
        obs_deg = np.column_stack([lons, lats])
        with pytest.warns(UserWarning, match=r"repel_labels\(\).*Robinson"):
            splt.repel_labels(ax_proj, geo_texts, avoid_xy=obs_deg, max_iter=50)

        # 3. Silent cases: PlateCarree, explicit transform, projected meters, artist mode with CRS
        with warnings.catch_warnings(record=True) as silent_rec:
            warnings.simplefilter("always", UserWarning)
            splt.repel_labels(ax_geo, lons, lats, labels, max_iter=50)
            splt.repel_labels(
                ax_proj, lons, lats, labels, avoid_xy=obs_deg, transform=ccrs.PlateCarree(), max_iter=50
            )
            splt.repel_labels(
                ax_proj, lons, lats, labels, avoid_xy=obs_deg, transform=ax_proj.projection, max_iter=50
            )
            splt.repel_labels(
                ax_proj,
                np.array([-2.0e6, 0.0, 2.0e6]),
                np.array([-1.0e6, 0.0, 1.0e6]),
                labels,
                avoid_xy=np.array([[-1.5e6, 0.5e6], [1.5e6, -0.5e6]]),
                max_iter=50,
            )
            texts = [
                ax_proj.text(lo, la, lbl, transform=ccrs.PlateCarree())
                for lo, la, lbl in zip(lons, lats, labels)
            ]
            splt.repel_labels(ax_proj, texts, max_iter=50)
            splt.repel_labels(ax_proj, transdata_texts, transform=ax_proj.projection, max_iter=50)
        user_warns = [w for w in silent_rec if issubclass(w.category, UserWarning)]
        assert not user_warns, [str(w.message) for w in user_warns]
    finally:
        plt.close(fig)


class _CountingTransform:
    """Thin proxy around a Matplotlib transform that records batched call shapes."""

    def __init__(self, base_transform, *, fail_if=None) -> None:
        self._base = base_transform
        self._fail_if = fail_if
        self.call_shapes: list[tuple[int, ...]] = []

    def transform(self, values):
        arr = np.asarray(values, dtype=np.float64)
        self.call_shapes.append(tuple(arr.shape))
        if self._fail_if is not None and self._fail_if(arr):
            raise ValueError("simulated out-of-domain coordinate")
        return self._base.transform(values)

    def __getattr__(self, name: str):
        return getattr(self._base, name)


def test_repel_batches_anchor_and_measurement_transforms_across_redraws(monkeypatch) -> None:
    from skybornplot._core import repel_engine

    x, y, labels = _cluster_dataset(n=24, seed=19)
    fig, ax = plt.subplots(figsize=(6.0, 4.5), dpi=100)
    ax.set_xlim(1.5, 5.5)
    ax.set_ylim(0.5, 2.8)
    fig.canvas.draw()

    try:
        counting_anchor = _CountingTransform(ax.transData)
        safe_calls: list[tuple[int, tuple[int, ...]]] = []
        orig_safe = repel_engine._safe_transform_points

        def spy_safe(transform, points):
            pts = np.asarray(points, dtype=np.float64)
            safe_calls.append((id(transform), tuple(pts.shape)))
            return orig_safe(transform, points)

        monkeypatch.setattr(repel_engine, "_safe_transform_points", spy_safe)

        res = splt.repel_labels(
            ax,
            x,
            y,
            labels,
            transform=counting_anchor,
            seed=0,
            text_kwargs={"fontsize": 6.5},
        )
        assert res.overlaps == 0
        # Initial layout: 1 batched anchor transform (24, 2) and 1 batched active-text transform (24, 2).
        assert counting_anchor.call_shapes == [(24, 2)]
        assert safe_calls == [
            (id(counting_anchor), (24, 2)),
            (id(ax.transAxes), (24, 2)),
        ]

        # Interactive zoom redraw must also batch both anchor and measurement transforms once each.
        counting_anchor.call_shapes.clear()
        safe_calls.clear()
        ax.set_xlim(2.0, 4.8)
        fig.canvas.draw()
        assert res.overlaps == 0
        assert counting_anchor.call_shapes == [(24, 2)]
        assert len(safe_calls) == 2
        assert safe_calls[0] == (id(counting_anchor), (24, 2))
        assert safe_calls[1][1] == (24, 2)

        # Verify solved positions match an unwrapped reference run identically.
        fig_ref, ax_ref = plt.subplots(figsize=(6.0, 4.5), dpi=100)
        try:
            ax_ref.set_xlim(1.5, 5.5)
            ax_ref.set_ylim(0.5, 2.8)
            fig_ref.canvas.draw()
            res_ref = splt.repel_labels(
                ax_ref,
                x,
                y,
                labels,
                transform=ax_ref.transData,
                seed=0,
                text_kwargs={"fontsize": 6.5},
            )
            ax_ref.set_xlim(2.0, 4.8)
            fig_ref.canvas.draw()
            assert np.array_equal(res.positions, res_ref.positions)
        finally:
            plt.close(fig_ref)
    finally:
        plt.close(fig)


def test_repel_mixed_transforms_out_of_domain_and_hidden_artists(monkeypatch) -> None:
    from skybornplot._core import repel_engine

    fig, ax = plt.subplots(figsize=(5.5, 4.0), dpi=100)
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 10.0)
    fig.canvas.draw()

    try:
        # Interleave transData and transAxes artists, plus one out-of-domain raising point,
        # one NaN coordinate, and one initially hidden artist.
        counting_data = _CountingTransform(
            ax.transData,
            fail_if=lambda arr: bool(np.any(np.atleast_2d(arr)[:, 0] > 50.0)),
        )
        counting_axes = _CountingTransform(ax.transAxes)

        texts = [
            ax.text(2.0, 3.0, "D0", transform=counting_data, fontsize=7.0),
            ax.text(0.25, 0.35, "A0", transform=counting_axes, fontsize=7.0),
            ax.text(99.0, 3.0, "OOD", transform=counting_data, fontsize=7.0),
            ax.text(0.28, 0.36, "A1", transform=counting_axes, fontsize=7.0),
            ax.text(np.nan, 3.0, "NAN", transform=counting_data, fontsize=7.0),
            ax.text(2.1, 3.05, "HIDDEN", transform=counting_data, visible=False, fontsize=7.0),
            ax.text(2.05, 3.02, "D1", transform=counting_data, fontsize=7.0),
        ]

        safe_calls: list[tuple[int, tuple[int, ...]]] = []
        orig_safe = repel_engine._safe_transform_points

        def spy_safe(transform, points):
            pts = np.asarray(points, dtype=np.float64)
            safe_calls.append((id(transform), tuple(pts.shape)))
            return orig_safe(transform, points)

        monkeypatch.setattr(repel_engine, "_safe_transform_points", spy_safe)

        res = splt.repel_labels(ax, texts, seed=0)
        assert res.overlaps == 0
        # Valid visible labels (D0, A0, A1, D1) stay visible with finite solved positions.
        for idx in (0, 1, 3, 6):
            assert res.texts[idx].get_visible()
            assert np.all(np.isfinite(res.positions[idx]))
        # Out-of-domain, NaN, and orig_visible=False artists are hidden with NaN positions.
        for idx in (2, 4, 5):
            assert not res.texts[idx].get_visible()
            assert np.all(np.isnan(res.positions[idx]))

        # Anchor pass grouped into 2 batches: 5 transData specs + 2 transAxes specs.
        # Measurement pass grouped into 2 batches: 2 active transData + 2 active transAxes.
        assert safe_calls == [
            (id(counting_data), (5, 2)),
            (id(counting_axes), (2, 2)),
            (id(counting_data), (2, 2)),
            (id(counting_axes), (2, 2)),
        ]
    finally:
        plt.close(fig)


def test_measure_text_box_and_offset_direct_caller_and_fallback() -> None:
    from skybornplot._core.repel_engine import _measure_text_box_and_offset

    fig, ax = plt.subplots(figsize=(5.0, 4.0), dpi=100)
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 10.0)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    try:
        t_ok = ax.text(4.0, 6.0, "Sample", ha="left", va="bottom", fontsize=8.0)
        direct_ok = _measure_text_box_and_offset(ax, t_ok, renderer)
        pos_disp = np.asarray(t_ok.get_transform().transform([[4.0, 6.0]]), dtype=np.float64)[0]
        batched_ok = _measure_text_box_and_offset(ax, t_ok, renderer, pos_disp=pos_disp)
        assert direct_ok[0] > 0.0 and direct_ok[1] > 0.0
        assert np.allclose(direct_ok, batched_ok)

        # Non-finite position uses fallback center and restores original transform & position.
        t_nan = ax.text(np.nan, np.nan, "Fallback", ha="right", va="top", fontsize=8.0)
        orig_transform = t_nan.get_transform()
        direct_nan = _measure_text_box_and_offset(ax, t_nan, renderer)
        assert t_nan.get_transform() is orig_transform
        assert np.all(np.isnan(t_nan.get_position()))

        fallback_disp = np.asarray(ax.transAxes.transform([[0.5, 0.5]]), dtype=np.float64)[0]
        batched_nan = _measure_text_box_and_offset(
            ax,
            t_nan,
            renderer,
            pos_disp=np.array([np.nan, np.nan], dtype=np.float64),
            fallback_center_disp=fallback_disp,
        )
        assert t_nan.get_transform() is orig_transform
        assert np.all(np.isnan(t_nan.get_position()))
        assert np.allclose(direct_nan, batched_nan)
    finally:
        plt.close(fig)


def test_repel_objects_avoidance_and_removed_artist_refresh() -> None:
    from matplotlib.patches import FancyArrowPatch, Rectangle
    from matplotlib.transforms import Bbox

    fig, ax = plt.subplots(figsize=(6.5, 4.8), dpi=100)
    try:
        ax.set_xlim(0.0, 10.0)
        ax.set_ylim(-2.5, 2.5)

        xs = np.linspace(0.5, 9.5, 120)
        ys = 1.1 * np.sin(0.7 * xs)
        (curve,) = ax.plot(xs, ys, lw=2.0, label="Signal")
        scatter = ax.scatter([2.0, 5.0, 8.0], [0.0, 0.2, -0.2], s=40, label="Obs")
        rect = Rectangle((4.2, -1.2), 1.6, 0.9, fc="lightblue", ec="navy")
        ax.add_patch(rect)
        title_text = ax.text(1.0, 1.9, "PinnedNote", fontsize=9.0, fontweight="bold")
        legend = ax.legend(loc="upper right")

        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        ax_box = ax.get_window_extent(renderer=renderer)
        manual_bbox = Bbox.from_extents(
            ax_box.x0 + 30.0,
            ax_box.y0 + 20.0,
            ax_box.x0 + 110.0,
            ax_box.y0 + 60.0,
        )

        # Place label anchors right on/near the obstacles to force repulsion away from them.
        lx = np.array([1.2, 2.0, 4.8, 5.0, 8.0, 8.4])
        ly = np.array([1.85, 0.0, -0.8, 0.2, -0.2, 1.8])
        labels = ["N0", "S1", "P2", "S3", "S4", "L5"]

        res = splt.repel_labels(
            ax,
            lx,
            ly,
            labels,
            objects=[curve, scatter, rect, title_text, legend, manual_bbox],
            padding_pt=2.0,
            point_padding_pt=3.0,
            text_kwargs={"fontsize": 7.0},
        )
        assert res.overlaps == 0
        assert res.point_overlaps == 0
        assert not any(isinstance(a, FancyArrowPatch) for a in res.arrows)

        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        label_boxes = [t.get_window_extent(renderer=renderer) for t in res.texts]
        solid_boxes = [
            rect.get_window_extent(renderer=renderer),
            title_text.get_window_extent(renderer=renderer),
            legend.get_window_extent(renderer=renderer),
            manual_bbox,
        ]
        for bb in label_boxes:
            for obs_bb in solid_boxes:
                assert not bb.overlaps(obs_bb)

        # Removing artists from axes must not crash refresh() on subsequent zoom/draw.
        curve.remove()
        rect.remove()
        ax.set_xlim(0.2, 9.8)
        fig.canvas.draw()
        res.refresh()
        assert res.overlaps == 0

        with pytest.raises(TypeError, match="Unsupported obstacle object"):
            splt.repel_labels(ax, [1.0], [1.0], ["bad"], objects=["not-an-artist"])
    finally:
        plt.close(fig)


def test_repel_only_move_constraints_and_validation() -> None:
    fig, ax = plt.subplots(figsize=(6.0, 4.5), dpi=100)
    try:
        ax.set_xlim(0.0, 10.0)
        ax.set_ylim(0.0, 10.0)
        x = np.array([3.0, 3.05, 3.1, 6.0, 6.05, 6.1])
        y = np.array([5.0, 5.0, 5.0, 5.0, 5.0, 5.0])
        labels = [f"Y{i}" for i in range(len(x))]

        fig.canvas.draw()
        anchors_px = ax.transData.transform(np.column_stack([x, y]))

        res_y = splt.repel_labels(
            ax,
            x,
            y,
            labels,
            only_move={"text": "y", "static": "y", "pull": "y", "explode": "y"},
            padding_pt=2.0,
            point_padding_pt=3.0,
            text_kwargs={"fontsize": 7.5},
        )
        assert res_y.overlaps == 0
        assert res_y.point_overlaps == 0
        # Anchor x-coordinates must be preserved within display rounding tolerance.
        assert np.allclose(res_y.positions[:, 0], anchors_px[:, 0], atol=0.5)
        res_y.remove()

        # Upward-only constraint (+y) keeps labels above anchors with x preserved.
        res_pos_y = splt.repel_labels(
            ax,
            x[:3],
            y[:3],
            labels[:3],
            only_move={"text": "+y", "static": "+y", "pull": "+y", "explode": "+y"},
            padding_pt=2.0,
            point_padding_pt=3.0,
            text_kwargs={"fontsize": 7.5},
        )
        assert res_pos_y.overlaps == 0
        assert np.allclose(res_pos_y.positions[:, 0], anchors_px[:3, 0], atol=0.5)
        assert np.all(res_pos_y.positions[:, 1] >= anchors_px[:3, 1] - 0.5)
        res_pos_y.remove()

        # Horizontal-only constraint preserves y-coordinates.
        res_x = splt.repel_labels(
            ax,
            x[:3],
            y[:3],
            labels[:3],
            only_move={"text": "x", "static": "x", "pull": "x", "explode": "x"},
            padding_pt=2.0,
            point_padding_pt=3.0,
            text_kwargs={"fontsize": 7.5},
        )
        assert res_x.overlaps == 0
        assert np.allclose(res_x.positions[:, 1], anchors_px[:3, 1], atol=0.5)
        res_x.remove()

        # Empty mask locks labels at their anchors.
        res_none = splt.repel_labels(
            ax,
            x[:2],
            y[:2],
            labels[:2],
            only_move={"text": "", "static": "", "pull": "", "explode": ""},
        )
        assert np.allclose(res_none.positions, anchors_px[:2], atol=0.5)
        res_none.remove()

        # Validation errors on invalid keys / direction strings.
        with pytest.raises(ValueError, match="Invalid only_move key"):
            splt.repel_labels(ax, [5.0], [5.0], ["A"], only_move={"bogus": "y"})
        with pytest.raises(ValueError, match="Invalid only_move direction"):
            splt.repel_labels(ax, [5.0], [5.0], ["A"], only_move={"text": "diagonal"})
        with pytest.raises(ValueError, match="only_move must be a mapping"):
            splt.repel_labels(ax, [5.0], [5.0], ["A"], only_move="y")  # type: ignore[arg-type]
    finally:
        plt.close(fig)


def test_repel_ensure_inside_axes_and_expand_axes() -> None:
    # 1. ensure_inside_axes=False lets crowded corner labels settle outside axes bounds.
    fig1, ax1 = plt.subplots(figsize=(3.2, 2.4), dpi=100)
    try:
        ax1.set_xlim(0.0, 1.0)
        ax1.set_ylim(0.0, 1.0)
        x = np.array([0.04, 0.05, 0.06, 0.05, 0.04, 0.06])
        y = np.array([0.04, 0.05, 0.04, 0.06, 0.06, 0.05])
        labels = [f"Corner-{i}" for i in range(len(x))]

        res_out = splt.repel_labels(
            ax1,
            x,
            y,
            labels,
            ensure_inside_axes=False,
            padding_pt=2.0,
            point_padding_pt=4.0,
            text_kwargs={"fontsize": 8.0},
        )
        assert res_out.overlaps == 0
        assert res_out.point_overlaps == 0
        assert res_out.leaders is not None
        assert not res_out.leaders.get_clip_on()

        fig1.canvas.draw()
        renderer1 = fig1.canvas.get_renderer()
        ax1_box = ax1.get_window_extent(renderer=renderer1)
        bboxes1 = [t.get_window_extent(renderer=renderer1) for t in res_out.texts]
        any_outside = any(
            bb.x0 < ax1_box.x0 - 0.5
            or bb.x1 > ax1_box.x1 + 0.5
            or bb.y0 < ax1_box.y0 - 0.5
            or bb.y1 > ax1_box.y1 + 0.5
            for bb in bboxes1
        )
        assert any_outside
    finally:
        plt.close(fig1)

    # 2. expand_axes scales limits once and never grows further on repeated draws.
    fig2, ax2 = plt.subplots(figsize=(5.0, 4.0), dpi=100)
    try:
        ax2.set_xlim(0.0, 10.0)
        ax2.set_ylim(0.0, 10.0)
        res_exp = splt.repel_labels(
            ax2,
            [0.2, 9.8, 0.3, 9.7],
            [0.2, 9.8, 9.7, 0.3],
            ["BL", "TR", "TL", "BR"],
            expand_axes=(1.2, 1.2),
        )
        assert np.allclose(ax2.get_xlim(), (-1.0, 11.0), atol=1e-9)
        assert np.allclose(ax2.get_ylim(), (-1.0, 11.0), atol=1e-9)

        call_count = 0
        assert res_exp._geometry is not None
        orig_rebuild = res_exp._geometry.rebuild

        def spy_rebuild(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            return orig_rebuild(*args, **kwargs)

        res_exp._geometry.rebuild = spy_rebuild
        fig2.canvas.draw()
        fig2.canvas.draw()
        assert call_count == 0
        assert np.allclose(ax2.get_xlim(), (-1.0, 11.0), atol=1e-9)
        assert np.allclose(ax2.get_ylim(), (-1.0, 11.0), atol=1e-9)

        with pytest.raises(ValueError, match="expand_axes"):
            splt.repel_labels(ax2, [5.0], [5.0], ["X"], expand_axes=0.0)
        with pytest.raises(ValueError, match="expand_axes"):
            splt.repel_labels(ax2, [5.0], [5.0], ["X"], expand_axes=(1.2,))  # type: ignore[arg-type]
    finally:
        plt.close(fig2)


def test_repel_arrowprops_fancy_arrow_patch_lifecycle_and_dynamic_refresh() -> None:
    from matplotlib.patches import FancyArrowPatch

    x, y, labels = _cluster_dataset(n=14, seed=19)
    fig, ax = plt.subplots(figsize=(6.0, 4.5), dpi=100)
    try:
        ax.set_xlim(1.5, 5.5)
        ax.set_ylim(0.5, 2.8)
        ax.scatter(x, y, s=16)

        res = splt.repel_labels(
            ax,
            x,
            y,
            labels,
            arrowprops={
                "arrowstyle": "->",
                "connectionstyle": "arc3,rad=0.15",
                "color": "crimson",
                "lw": 1.1,
            },
            leader_min_dist_pt=2.0,
            text_kwargs={"fontsize": 6.5},
        )
        assert res.overlaps == 0
        assert res.point_overlaps == 0
        assert res.leaders is None
        assert len(res.arrows) > 0
        assert all(isinstance(p, FancyArrowPatch) for p in res.arrows)
        assert all(p in ax.patches for p in res.arrows)
        assert "arc3" in repr(res.arrows[0].get_connectionstyle()).lower()

        assert res._geometry is not None
        call_count = 0
        orig_rebuild = res._geometry.rebuild

        def spy_rebuild(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            return orig_rebuild(*args, **kwargs)

        res._geometry.rebuild = spy_rebuild

        # Initial draw triggers zero rebuilds.
        fig.canvas.draw()
        assert call_count == 0

        # Zoom triggers exactly one rebuild and updates arrow positions cleanly.
        pos_before = res.positions.copy()
        ax.set_xlim(2.2, 4.4)
        fig.canvas.draw()
        assert call_count == 1
        assert not np.allclose(res.positions, pos_before)
        fig.canvas.draw()
        assert call_count == 1

        # Resize triggers exactly one additional rebuild.
        fig.set_size_inches(7.0, 5.0)
        fig.canvas.draw()
        assert call_count == 2
        assert res.overlaps == 0

        # Visibility, zorder, and clip_path propagate to arrow patches.
        clip_circle = Circle((3.3, 1.7), radius=0.8, transform=ax.transData)
        res.set_clip_path(clip_circle)
        for p in res.arrows:
            assert p.get_clip_path() is not None

        res.set_zorder(11.0)
        for p in res.arrows:
            assert p.get_zorder() == 10.5

        res.set_visible(False)
        assert not any(p.get_visible() for p in res.arrows)
        res.set_visible(True)
        assert all(p.get_visible() for p in res.arrows)

        # Removal cleans all FancyArrowPatch instances, texts, and refresh hook.
        arrows_ref = list(res.arrows)
        hook = res._refresh_hook
        res.remove()
        assert hook not in ax.artists
        for p in arrows_ref:
            assert p not in ax.patches
        for t in res.texts:
            assert t not in ax.texts

        with pytest.raises(ValueError, match="arrowprops must be a dict"):
            splt.repel_labels(ax, [3.0], [1.5], ["A"], arrowprops="->")  # type: ignore[arg-type]
    finally:
        plt.close(fig)


def test_dense_line2d_obstacle_extraction_capped_and_preserves_nan_gaps() -> None:
    from skybornplot._core.repel_engine import _LINE_MAX_BOXES, _extract_object_obstacle_boxes

    fig, ax = plt.subplots(figsize=(7.0, 4.5), dpi=100)
    try:
        ax.set_xlim(0.0, 10.0)
        ax.set_ylim(-2.5, 2.5)

        n_pts = 12_000
        xs = np.linspace(0.2, 9.8, n_pts)
        ys = 1.1 * np.sin(2.0 * xs)
        # Insert a wide NaN gap in the middle of the polyline.
        xs[5_500:6_500] = np.nan
        ys[5_500:6_500] = np.nan

        (line,) = ax.plot(xs, ys, lw=1.6)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        px_per_pt = float(fig.dpi) / 72.0

        boxes = _extract_object_obstacle_boxes((line,), renderer, px_per_pt)
        assert boxes.ndim == 2 and boxes.shape[1] == 4
        assert boxes.dtype == np.float64 and boxes.flags["C_CONTIGUOUS"]
        assert np.all(np.isfinite(boxes))
        assert np.all(boxes[:, 0] <= boxes[:, 2])
        assert np.all(boxes[:, 1] <= boxes[:, 3])
        # Bounded near _LINE_MAX_BOXES (12,000 segments must not emit ~12,000 boxes).
        assert 0 < boxes.shape[0] <= _LINE_MAX_BOXES + 10

        # Non-finite gap break must not be bridged by any obstacle box.
        gap_mid_disp = ax.transData.transform([[5.0, 0.0]])[0]
        gap_x = float(gap_mid_disp[0])
        bridging = (boxes[:, 0] < gap_x) & (boxes[:, 2] > gap_x)
        assert not np.any(bridging)

        # Conservative enclosure: sampled finite vertices must be enclosed by emitted boxes.
        disp = ax.transData.transform(np.column_stack([xs, ys]))
        finite_pts = disp[np.isfinite(disp[:, 0]) & np.isfinite(disp[:, 1])]
        sampled = finite_pts[::100]
        enclosed = np.any(
            (sampled[:, 0:1] >= boxes[None, :, 0] - 1e-9)
            & (sampled[:, 0:1] <= boxes[None, :, 2] + 1e-9)
            & (sampled[:, 1:2] >= boxes[None, :, 1] - 1e-9)
            & (sampled[:, 1:2] <= boxes[None, :, 3] + 1e-9),
            axis=1,
        )
        assert np.all(enclosed)

        # Dense line with markers stays bounded (segments + strided markers).
        (marked_line,) = ax.plot(xs, ys - 0.5, lw=1.2, marker="o", markersize=3.0)
        marked_boxes = _extract_object_obstacle_boxes((marked_line,), renderer, px_per_pt)
        assert 0 < marked_boxes.shape[0] <= 2 * _LINE_MAX_BOXES + 10
        assert np.all(np.isfinite(marked_boxes))
        assert np.all(marked_boxes[:, 0] <= marked_boxes[:, 2])
        assert np.all(marked_boxes[:, 1] <= marked_boxes[:, 3])
        marked_line.remove()

        # End-to-end repel_labels places labels with zero overlaps against dense line obstacles.
        lx = np.array([1.0, 2.2, 3.4, 6.6, 7.8, 9.0])
        ly = 1.1 * np.sin(2.0 * lx)
        labels = [f"L{i}" for i in range(len(lx))]
        res = splt.repel_labels(
            ax,
            lx,
            ly,
            labels,
            objects=[line],
            padding_pt=2.0,
            point_padding_pt=3.0,
            text_kwargs={"fontsize": 7.5},
            seed=42,
        )
        assert res.overlaps == 0
        assert res.point_overlaps == 0
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for t in res.texts:
            bb = t.get_window_extent(renderer=renderer)
            overlaps_obs = (
                (boxes[:, 0] < float(bb.x1))
                & (boxes[:, 2] > float(bb.x0))
                & (boxes[:, 1] < float(bb.y1))
                & (boxes[:, 3] > float(bb.y0))
            )
            assert not np.any(overlaps_obs)
    finally:
        plt.close(fig)


def test_dense_path_collection_obstacle_extraction_capped_culled_and_zero_overlaps() -> None:
    from skybornplot._core.repel_engine import _SCATTER_MAX_BOXES, _extract_object_obstacle_boxes

    rng = np.random.default_rng(7)
    fig, ax = plt.subplots(figsize=(7.0, 4.5), dpi=100)
    try:
        ax.set_xlim(0.0, 10.0)
        ax.set_ylim(0.0, 10.0)

        n_pts = 12_000
        xs = rng.uniform(0.5, 9.5, n_pts)
        ys = 5.0 + 1.8 * np.sin(0.7 * xs) + rng.normal(0.0, 0.35, n_pts)
        xs[:10] = np.nan
        sizes = np.array([12.0, 24.0, 36.0], dtype=np.float64)
        sc = ax.scatter(xs, ys, s=20.0)
        sc.set_sizes(sizes)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        px_per_pt = float(fig.dpi) / 72.0

        boxes = _extract_object_obstacle_boxes((sc,), renderer, px_per_pt)
        assert boxes.ndim == 2 and boxes.shape[1] == 4
        assert boxes.dtype == np.float64 and boxes.flags["C_CONTIGUOUS"]
        assert np.all(np.isfinite(boxes))
        assert np.all(boxes[:, 0] <= boxes[:, 2])
        assert np.all(boxes[:, 1] <= boxes[:, 3])
        assert 0 < boxes.shape[0] <= _SCATTER_MAX_BOXES

        # Conservative enclosure: sampled finite scatter markers must be enclosed by merged boxes.
        disp = ax.transData.transform(np.column_stack([xs, ys]))
        valid_idx = np.flatnonzero(np.isfinite(disp[:, 0]) & np.isfinite(disp[:, 1]))
        sample_idx = valid_idx[::100]
        sample_pts = disp[sample_idx]
        sample_r = np.maximum(0.5 * np.sqrt(sizes[sample_idx % sizes.size]) * px_per_pt, 1.0)
        enclosed = np.any(
            (sample_pts[:, 0:1] - sample_r[:, None] >= boxes[None, :, 0] - 1e-9)
            & (sample_pts[:, 0:1] + sample_r[:, None] <= boxes[None, :, 2] + 1e-9)
            & (sample_pts[:, 1:2] - sample_r[:, None] >= boxes[None, :, 1] - 1e-9)
            & (sample_pts[:, 1:2] + sample_r[:, None] <= boxes[None, :, 3] + 1e-9),
            axis=1,
        )
        assert np.all(enclosed)

        # Viewport culling drops out-of-view points when ensure_inside_axes is enabled.
        ax_bbox = ax.get_window_extent(renderer=renderer)
        vp = (float(ax_bbox.x0), float(ax_bbox.y0), float(ax_bbox.x1), float(ax_bbox.y1))
        out_xs = np.concatenate([rng.uniform(20.0, 30.0, 10_000), np.linspace(2.0, 8.0, 40)])
        out_ys = np.concatenate([rng.uniform(20.0, 30.0, 10_000), np.full(40, 5.0)])
        sc_culled = ax.scatter(out_xs, out_ys, s=20.0)
        culled_boxes = _extract_object_obstacle_boxes((sc_culled,), renderer, px_per_pt, viewport_bbox=vp)
        assert culled_boxes.shape == (40, 4)
        sc_culled.remove()

        # End-to-end repel_labels and dynamic zoom redraw achieve zero overlaps.
        lx = np.linspace(1.2, 8.8, 8)
        ly = 5.0 + 1.8 * np.sin(0.7 * lx)
        labels = [f"S{i}" for i in range(len(lx))]
        res = splt.repel_labels(
            ax,
            lx,
            ly,
            labels,
            objects=[sc],
            padding_pt=2.0,
            point_padding_pt=3.0,
            text_kwargs={"fontsize": 7.5},
            seed=42,
        )
        assert res.overlaps == 0
        assert res.point_overlaps == 0

        ax.set_xlim(1.5, 8.5)
        ax.set_ylim(1.5, 8.5)
        fig.canvas.draw()
        assert res.overlaps == 0
        assert res.point_overlaps == 0
    finally:
        plt.close(fig)


def test_sparse_artists_preserve_exact_obstacle_box_extraction() -> None:
    from skybornplot._core.repel_engine import _extract_object_obstacle_boxes

    fig, ax = plt.subplots(figsize=(5.0, 4.0), dpi=100)
    try:
        ax.set_xlim(0.0, 10.0)
        ax.set_ylim(0.0, 10.0)

        (sparse_line,) = ax.plot([1.0, 1.05, 1.1, 1.15], [5.0, 5.0, 5.0, 5.0], lw=2.0)
        sparse_scatter = ax.scatter([2.0, 5.0, 8.0], [2.0, 5.0, 8.0], s=[16.0, 36.0, 64.0])
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        px_per_pt = float(fig.dpi) / 72.0

        line_boxes = _extract_object_obstacle_boxes((sparse_line,), renderer, px_per_pt)
        # 4 vertices -> 3 short segments, emitted without merging below _LINE_MAX_BOXES.
        assert line_boxes.shape == (3, 4)

        sc_boxes = _extract_object_obstacle_boxes((sparse_scatter,), renderer, px_per_pt)
        assert sc_boxes.shape == (3, 4)
        disp = ax.transData.transform([[2.0, 2.0], [5.0, 5.0], [8.0, 8.0]])
        expected_r = np.maximum(0.5 * np.sqrt(np.array([16.0, 36.0, 64.0])) * px_per_pt, 1.0)
        expected = np.column_stack(
            [
                disp[:, 0] - expected_r,
                disp[:, 1] - expected_r,
                disp[:, 0] + expected_r,
                disp[:, 1] + expected_r,
            ]
        )
        assert np.allclose(sc_boxes, expected)
    finally:
        plt.close(fig)


def test_repel_objects_accepts_all_plot_set_subclasses() -> None:
    from skybornplot._core import repel_engine as _re
    from skybornplot._core.result import (
        CurlyVectorPlotSet,
        LicPlotSet,
        ProjectedRasterPlotSet,
        RepelLabelSet,
        StreamlinePlotSet,
    )
    from skybornplot.plotting import GradientFillBetween

    fig, ax = plt.subplots(figsize=(6.0, 4.5), dpi=100)
    try:
        x = np.linspace(0.0, 10.0, 12)
        y = np.linspace(0.0, 8.0, 10)
        X, Y = np.meshgrid(x, y)
        u = np.ones_like(X) * 2.0
        v = np.sin(X * 0.5)
        field = np.sin(X * 0.4) * np.cos(Y * 0.4)

        vectors = splt.curly_vector(ax, x, y, u, v, density=0.6)
        streams = splt.streamline(ax, x, y, u, v, density=0.6)
        existing_labels = splt.repel_labels(ax, [2.0, 2.2], [2.0, 2.1], ["E0", "E1"])
        raster = splt.raster_pcolormesh(ax, x, y, field, resolution=(32, 24), dynamic=False)
        lic = splt.lic_plot(ax, x, y, u, v, scalar=field, resolution=(32, 24), dynamic=False)
        grad = splt.gradient_fill_between(ax, x, 1.0 + 0.3 * np.sin(x), 2.5 + 0.3 * np.cos(x))

        assert isinstance(vectors, CurlyVectorPlotSet)
        assert isinstance(streams, StreamlinePlotSet)
        assert isinstance(existing_labels, RepelLabelSet)
        assert isinstance(raster, ProjectedRasterPlotSet)
        assert isinstance(lic, LicPlotSet)
        assert isinstance(grad, GradientFillBetween)

        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        px_per_pt = fig.dpi / 72.0

        for plot_set in (vectors, streams, existing_labels, raster, lic, grad):
            coerced = _re._coerce_objects(plot_set)
            assert coerced == (plot_set,)
            boxes = _re._extract_object_obstacle_boxes(coerced, renderer, px_per_pt)
            assert boxes.ndim == 2 and boxes.shape[1] == 4
            assert boxes.shape[0] > 0

            res = splt.repel_labels(
                ax,
                [5.0, 6.0],
                [4.0, 4.5],
                ["L0", "L1"],
                objects=plot_set,
                text_kwargs={"fontsize": 7.0},
            )
            assert isinstance(res, RepelLabelSet)
            res.remove()

        # Backward-compatible rejection of str and bytes inputs.
        with pytest.raises(TypeError, match="Unsupported obstacle object"):
            splt.repel_labels(ax, [1.0], [1.0], ["bad"], objects="not-an-artist")
        with pytest.raises(TypeError, match="Unsupported obstacle object"):
            splt.repel_labels(ax, [1.0], [1.0], ["bad"], objects=b"not-an-artist")
    finally:
        plt.close(fig)


def test_repel_objects_line_collection_and_curly_vector_per_segment_gaps() -> None:
    from matplotlib.collections import LineCollection

    from skybornplot._core import repel_engine as _re

    fig, ax = plt.subplots(figsize=(6.0, 4.5), dpi=100)
    try:
        ax.set_xlim(0.0, 10.0)
        ax.set_ylim(0.0, 10.0)
        lc = LineCollection(
            [[(0.5, 1.0), (9.5, 1.0)], [(0.5, 9.0), (9.5, 9.0)]],
            linewidths=2.0,
            color="navy",
        )
        ax.add_collection(lc)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        px_per_pt = fig.dpi / 72.0

        boxes = _re._extract_object_obstacle_boxes((lc,), renderer, px_per_pt)
        assert boxes.shape[0] > 2
        assert boxes.shape[0] <= _re._LINE_MAX_BOXES

        # Center gap (5.0, 5.0) must not be covered by any extracted segment box.
        center_px = ax.transData.transform(np.array([[5.0, 5.0]]))[0]
        covers_center = (
            (boxes[:, 0] <= center_px[0])
            & (boxes[:, 2] >= center_px[0])
            & (boxes[:, 1] <= center_px[1])
            & (boxes[:, 3] >= center_px[1])
        )
        assert not np.any(covers_center)

        res = splt.repel_labels(
            ax,
            [5.0],
            [5.0],
            ["GAP"],
            objects=lc,
            avoid_points=False,
            text_kwargs={"fontsize": 8.0},
        )
        assert res.overlaps == 0
        # Label stays inside the open vertical gap near its anchor.
        assert abs(float(res.positions[0, 1]) - float(center_px[1])) < 40.0
        res.remove()

        # Dense LineCollection must stay capped at _LINE_MAX_BOXES.
        dense_segs = [[(0.0, y_val), (10.0, y_val)] for y_val in np.linspace(0.1, 9.9, 600)]
        dense_lc = LineCollection(dense_segs, linewidths=1.0)
        ax.add_collection(dense_lc)
        dense_boxes = _re._extract_object_obstacle_boxes((dense_lc,), renderer, px_per_pt)
        assert 0 < dense_boxes.shape[0] <= _re._LINE_MAX_BOXES
        dense_lc.remove()
    finally:
        plt.close(fig)

    # CurlyVectorPlotSet refreshes dynamic geometry without recursive figure draws and leaves gaps open.
    fig2, ax2 = plt.subplots(figsize=(6.0, 4.5), dpi=100)
    try:
        x = np.linspace(0.0, 10.0, 12)
        y = np.linspace(0.0, 10.0, 12)
        X, Y = np.meshgrid(x, y)
        u = np.ones_like(X) * 3.0
        v = np.zeros_like(Y)
        # Leave a clear horizontal corridor in the middle where magnitude is zero.
        mask = (Y > 3.5) & (Y < 6.5)
        u = np.where(mask, np.nan, u)
        v = np.where(mask, np.nan, v)
        vectors = splt.curly_vector(ax2, x, y, u, v, density=0.8)
        fig2.canvas.draw()

        # Change limits so dynamic geometry needs refresh, and spy on canvas.draw to forbid recursion.
        ax2.set_xlim(0.5, 9.5)
        draw_calls = 0
        orig_draw = fig2.canvas.draw

        def _spy_draw(*args, **kwargs):
            nonlocal draw_calls
            draw_calls += 1
            return orig_draw(*args, **kwargs)

        fig2.canvas.draw = _spy_draw  # type: ignore[method-assign]
        renderer2 = fig2.canvas.get_renderer()
        vec_boxes = _re._extract_object_obstacle_boxes((vectors,), renderer2, fig2.dpi / 72.0)
        assert draw_calls == 0
        assert vec_boxes.shape[0] > 4

        center2_px = ax2.transData.transform(np.array([[5.0, 5.0]]))[0]
        covers_corridor = (
            (vec_boxes[:, 0] <= center2_px[0])
            & (vec_boxes[:, 2] >= center2_px[0])
            & (vec_boxes[:, 1] <= center2_px[1])
            & (vec_boxes[:, 3] >= center2_px[1])
        )
        assert not np.any(covers_corridor)

        res2 = splt.repel_labels(
            ax2,
            [5.0],
            [5.0],
            ["OPEN"],
            objects=vectors,
            avoid_points=False,
            text_kwargs={"fontsize": 8.0},
        )
        assert res2.overlaps == 0
        assert abs(float(res2.positions[0, 1]) - float(center2_px[1])) < 40.0
    finally:
        plt.close(fig2)


def test_repel_objects_poly_collection_and_offset_free_path_collection() -> None:
    from matplotlib.collections import PathCollection, PolyCollection
    from matplotlib.path import Path

    from skybornplot._core import repel_engine as _re

    fig, ax = plt.subplots(figsize=(6.0, 4.5), dpi=100)
    try:
        ax.set_xlim(0.0, 10.0)
        ax.set_ylim(0.0, 10.0)

        poly = PolyCollection(
            [
                [(0.5, 0.5), (2.0, 0.5), (2.0, 2.0), (0.5, 2.0)],
                [(8.0, 8.0), (9.5, 8.0), (9.5, 9.5), (8.0, 9.5)],
            ]
        )
        ax.add_collection(poly)

        verts = np.array(
            [
                [0.5, 8.0],
                [2.0, 8.0],
                [2.0, 9.5],
                [0.5, 9.5],
                [0.5, 8.0],
                [8.0, 0.5],
                [9.5, 0.5],
                [9.5, 2.0],
                [8.0, 2.0],
                [8.0, 0.5],
            ],
            dtype=float,
        )
        codes = [
            Path.MOVETO,
            Path.LINETO,
            Path.LINETO,
            Path.LINETO,
            Path.CLOSEPOLY,
            Path.MOVETO,
            Path.LINETO,
            Path.LINETO,
            Path.LINETO,
            Path.CLOSEPOLY,
        ]
        pc = PathCollection([Path(verts, codes)], transform=ax.transData)
        ax.add_collection(pc)

        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        px_per_pt = fig.dpi / 72.0

        poly_boxes = _re._extract_object_obstacle_boxes((poly,), renderer, px_per_pt)
        assert poly_boxes.shape == (2, 4)

        pc_boxes = _re._extract_object_obstacle_boxes((pc,), renderer, px_per_pt)
        assert pc_boxes.shape == (2, 4)

        # Center (5.0, 5.0) is uncovered by both PolyCollection and offset-free PathCollection.
        center_px = ax.transData.transform(np.array([[5.0, 5.0]]))[0]
        for arr in (poly_boxes, pc_boxes):
            covers_center = (
                (arr[:, 0] <= center_px[0])
                & (arr[:, 2] >= center_px[0])
                & (arr[:, 1] <= center_px[1])
                & (arr[:, 3] >= center_px[1])
            )
            assert not np.any(covers_center)

        res = splt.repel_labels(
            ax,
            [5.0],
            [5.0],
            ["MID"],
            objects=[poly, pc],
            avoid_points=False,
            text_kwargs={"fontsize": 8.0},
        )
        assert res.overlaps == 0
        assert abs(float(res.positions[0, 0]) - float(center_px[0])) < 40.0
        assert abs(float(res.positions[0, 1]) - float(center_px[1])) < 40.0
    finally:
        plt.close(fig)


def test_repel_objects_contour_set_arrow_contour_and_shadow_contourf() -> None:
    from skybornplot._core import repel_engine as _re

    fig, ax = plt.subplots(figsize=(6.0, 4.5), dpi=100)
    try:
        x = np.linspace(0.0, 10.0, 24)
        y = np.linspace(0.0, 8.0, 20)
        X, Y = np.meshgrid(x, y)
        Z = np.sin(X * 0.6) * np.cos(Y * 0.6)

        cs = ax.contour(X, Y, Z, levels=5)
        csf = ax.contourf(X, Y, Z, levels=5)
        ac = splt.arrow_contour(ax, X, Y, Z, levels=5)
        scf = splt.shadow_contourf(ax, X, Y, Z, levels=5)

        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        px_per_pt = fig.dpi / 72.0

        # Standard line ContourSet extracts per-segment boxes (more than 1 and capped).
        cs_boxes = _re._extract_object_obstacle_boxes((cs,), renderer, px_per_pt)
        assert 1 < cs_boxes.shape[0] <= _re._LINE_MAX_BOXES

        # Standard filled ContourSet extracts per-polygon boxes.
        csf_boxes = _re._extract_object_obstacle_boxes((csf,), renderer, px_per_pt)
        assert 1 < csf_boxes.shape[0] <= _re._LINE_MAX_BOXES

        # Proxy-backed arrow_contour hides its backing ContourSet yet yields active proxy boxes.
        assert not ac.get_visible()
        assert callable(getattr(ac, "_iter_obstacle_artists", None))
        ac_boxes = _re._extract_object_obstacle_boxes((ac,), renderer, px_per_pt)
        assert ac_boxes.shape[0] > 1

        # Proxy-backed shadow_contourf hides its backing ContourSet yet yields active proxy boxes.
        assert not scf.get_visible()
        assert callable(getattr(scf, "_iter_obstacle_artists", None))
        scf_boxes = _re._extract_object_obstacle_boxes((scf,), renderer, px_per_pt)
        assert scf_boxes.shape[0] > 1

        for obstacle in (cs, csf, ac, scf):
            res = splt.repel_labels(
                ax,
                [2.5, 7.5],
                [2.0, 6.0],
                ["C0", "C1"],
                objects=obstacle,
                text_kwargs={"fontsize": 7.0},
            )
            assert res.overlaps == 0
            res.remove()
    finally:
        plt.close(fig)


def test_repel_objects_visibility_toggling_and_refresh() -> None:
    from skybornplot._core import repel_engine as _re

    fig, ax = plt.subplots(figsize=(6.0, 4.5), dpi=100)
    try:
        x = np.linspace(0.0, 10.0, 18)
        y = np.linspace(0.0, 8.0, 16)
        X, Y = np.meshgrid(x, y)
        u = np.ones_like(X) * 2.0
        v = np.zeros_like(Y)
        Z = np.sin(X * 0.5) * np.cos(Y * 0.5)

        vectors = splt.curly_vector(ax, x, y, u, v, density=0.6)
        ac = splt.arrow_contour(ax, X, Y, Z, levels=4)
        scf = splt.shadow_contourf(ax, X, Y, Z, levels=4)

        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        px_per_pt = fig.dpi / 72.0

        # Passing plot set and proxy-backed contours keeps live references.
        coerced = _re._coerce_objects([vectors, ac, scf])
        assert coerced == (vectors, ac, scf)
        assert _re._extract_object_obstacle_boxes(coerced, renderer, px_per_pt).shape[0] > 0

        res = splt.repel_labels(
            ax,
            [3.0, 7.0],
            [4.0, 4.0],
            ["V0", "V1"],
            objects=[vectors, ac, scf],
            text_kwargs={"fontsize": 7.5},
        )
        assert res.overlaps == 0

        # Hiding all obstacle layers causes obstacle extraction to return zero boxes.
        vectors.set_visible(False)
        ac.set_visible(False)
        scf.set_visible(False)
        assert _re._extract_object_obstacle_boxes((vectors,), renderer, px_per_pt).shape[0] == 0
        assert _re._extract_object_obstacle_boxes((ac,), renderer, px_per_pt).shape[0] == 0
        assert _re._extract_object_obstacle_boxes((scf,), renderer, px_per_pt).shape[0] == 0

        # Subsequent axes limit change + refresh skips hidden obstacles without errors.
        ax.set_xlim(0.5, 9.5)
        fig.canvas.draw()
        res.refresh()
        assert res.overlaps == 0

        # Re-enabling visibility restores extracted obstacle boxes.
        vectors.set_visible(True)
        ac.set_visible(True)
        scf.set_visible(True)
        assert _re._extract_object_obstacle_boxes((vectors,), renderer, px_per_pt).shape[0] > 0
        assert _re._extract_object_obstacle_boxes((ac,), renderer, px_per_pt).shape[0] > 0
        assert _re._extract_object_obstacle_boxes((scf,), renderer, px_per_pt).shape[0] > 0

        # Removing proxy-backed contours clears their obstacle artists cleanly.
        ac.remove()
        scf.remove()
        assert tuple(ac._iter_obstacle_artists()) == ()
        assert tuple(scf._iter_obstacle_artists()) == ()
        ax.set_xlim(1.0, 9.0)
        fig.canvas.draw()
        res.refresh()
        assert res.overlaps == 0
    finally:
        plt.close(fig)
