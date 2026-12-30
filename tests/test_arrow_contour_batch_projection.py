"""Unit tests for batched compound-Path and packed-array contour projections."""

from __future__ import annotations

from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.path import Path

from skybornplot._core import contour_arrows as arrow_mod
from skybornplot.contour import arrow_contour


class _CountingTransformProxy:
    """Transparent proxy around a Matplotlib/Cartopy transform that records calls."""

    def __init__(self, inner: Any, *, fail_compound: bool = False) -> None:
        self._inner = inner
        self._fail_compound = fail_compound
        self.transform_path_calls = 0
        self.transform_calls = 0
        self.compound_path_calls = 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, _CountingTransformProxy):
            return bool(self._inner == other._inner)
        return bool(self._inner == other)

    def transform_path(self, path: Path) -> Path:
        self.transform_path_calls += 1
        codes = path.codes
        is_compound = codes is not None and int(np.sum(codes == Path.MOVETO)) > 1
        if is_compound:
            self.compound_path_calls += 1
            if self._fail_compound:
                raise RuntimeError("Synthetic compound-Path rejection")
        return self._inner.transform_path(path)

    def transform(self, values: Any) -> Any:
        self.transform_calls += 1
        return self._inner.transform(values)

    def inverted(self) -> Any:
        return self._inner.inverted()


def _global_multi_fragment_field():
    cartopy_util = pytest.importorskip("cartopy.util")
    lon = np.linspace(0.0, 355.0, 72)
    lat = np.linspace(-80.0, 80.0, 33)
    lon2d, lat2d = np.meshgrid(lon, lat)
    z = (
        np.sin(np.deg2rad(3.0 * lon2d)) * np.cos(np.deg2rad(2.0 * lat2d))
        + 0.6 * np.cos(np.deg2rad(4.0 * lon2d)) * np.cos(np.deg2rad(lat2d)) ** 2
        + 0.4 * np.sin(np.deg2rad(3.0 * lat2d))
    )
    z_cyc, lon_cyc = cartopy_util.add_cyclic_point(z, coord=lon)
    return lon_cyc, lat, z_cyc


def _collect_arrow_snapshot(artists: list[Any]) -> list[dict[str, Any]]:
    """Extract sorted, deterministic geometry and metadata snapshot for parity checks."""
    snapshot: list[dict[str, Any]] = []
    for artist in artists:
        entry: dict[str, Any] = {
            "level": float(artist._skyborn_contour_level),
            "direction": str(artist._skyborn_contour_direction),
            "kind": str(artist._skyborn_contour_kind),
            "path_count": int(getattr(artist, "_skyborn_contour_path_count", 0)),
        }
        meta = np.asarray(getattr(artist, "_skyborn_contour_arrow_segments", []), dtype=float)
        if meta.size > 0:
            order = np.lexsort((meta[:, 1, 1], meta[:, 1, 0], meta[:, 0, 1], meta[:, 0, 0]))
            meta = meta[order]
        entry["meta"] = meta
        snapshot.append(entry)
    snapshot.sort(key=lambda item: (item["level"], item["direction"], item["kind"]))
    return snapshot


@pytest.mark.parametrize("use_native_stitch", [True, False])
def test_projected_transform_path_call_count_scales_with_batches(monkeypatch, use_native_stitch):
    ccrs = pytest.importorskip("cartopy.crs")
    if not use_native_stitch:
        monkeypatch.setattr(arrow_mod, "_native_stitch_display_contour_subpaths", None)

    lon_cyc, lat, z_cyc = _global_multi_fragment_field()
    levels = [-1.0, -0.5, 0.5, 1.0]

    fig = plt.figure(figsize=(8, 4), dpi=100)
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.Robinson(central_longitude=0))
    ax.set_global()
    cs = ax.contour(lon_cyc, lat, z_cyc, levels=levels, transform=ccrs.PlateCarree(), colors="black")

    total_fragments = sum(len(segs) for segs in cs.allsegs)
    assert total_fragments >= 20

    proxy = _CountingTransformProxy(cs.get_transform())
    monkeypatch.setattr(cs, "get_transform", lambda: proxy)

    arrows = arrow_mod._add_contour_arrows(
        cs,
        ax,
        arrow_count=2,
        arrow_size=0.35,
        arrow_length_fraction=0.12,
        arrow_length_points=None,
        arrow_max_length=10.0,
        positive_direction="clockwise",
        arrow_color=None,
        arrow_linewidth=None,
        zorder=None,
    )
    assert len(arrows) > 0
    # At most 2 (raw_closed in {False, True}) batches per level.
    assert proxy.transform_path_calls <= 2 * len(levels)
    assert proxy.transform_path_calls < total_fragments // 2
    assert proxy.compound_path_calls > 0
    plt.close(fig)


def test_non_projected_transform_uses_single_batched_call(monkeypatch):
    x = np.linspace(0.0, 6.0 * np.pi, 120)
    y = np.linspace(0.0, 4.0 * np.pi, 80)
    xx, yy = np.meshgrid(x, y)
    zz = np.sin(xx) * np.cos(yy) + 0.3 * np.cos(2.0 * xx - yy)
    levels = np.linspace(-1.0, 1.0, 8)

    fig, ax = plt.subplots(figsize=(6, 4), dpi=100)
    cs = ax.contour(xx, yy, zz, levels=levels, colors="black")

    total_fragments = sum(len(segs) for segs in cs.allsegs)
    assert total_fragments >= 40

    proxy = _CountingTransformProxy(cs.get_transform())
    monkeypatch.setattr(cs, "get_transform", lambda: proxy)

    arrows = arrow_mod._add_contour_arrows(
        cs,
        ax,
        arrow_count=2,
        arrow_size=0.35,
        arrow_length_fraction=0.12,
        arrow_length_points=None,
        arrow_max_length=10.0,
        positive_direction="clockwise",
        arrow_color=None,
        arrow_linewidth=None,
        zorder=None,
    )
    assert len(arrows) > 0
    assert proxy.transform_calls == 1
    assert proxy.transform_path_calls == 0
    plt.close(fig)


def test_project_contour_segment_to_display_batches_multi_run_segment():
    ccrs = pytest.importorskip("cartopy.crs")
    fig = plt.figure(figsize=(6, 3), dpi=100)
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.Robinson())
    ax.set_global()
    tr = ccrs.PlateCarree()._as_mpl_transform(ax)
    proxy = _CountingTransformProxy(tr)

    verts = np.array(
        [
            [-40.0, 10.0],
            [-20.0, 20.0],
            [0.0, 15.0],
            [np.nan, np.nan],
            [20.0, -10.0],
            [40.0, -20.0],
            [60.0, -15.0],
        ],
        dtype=float,
    )
    subpaths = arrow_mod._project_contour_segment_to_display(verts, proxy)
    assert len(subpaths) == 2
    assert proxy.transform_path_calls == 1
    assert proxy.compound_path_calls == 1
    plt.close(fig)


def test_vertex_threshold_splitting_and_exception_fallback(monkeypatch):
    ccrs = pytest.importorskip("cartopy.crs")
    fig = plt.figure(figsize=(6, 3), dpi=100)
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.Robinson())
    ax.set_global()
    base_tr = ccrs.PlateCarree()._as_mpl_transform(ax)

    runs = [
        np.column_stack([np.linspace(-60.0, -30.0, 10), np.full(10, 10.0)]),
        np.column_stack([np.linspace(-20.0, 10.0, 10), np.full(10, 20.0)]),
        np.column_stack([np.linspace(20.0, 50.0, 10), np.full(10, -15.0)]),
    ]

    # 1. Vertex threshold forces 2 compound/single chunks (20 verts + 10 verts).
    proxy_split = _CountingTransformProxy(base_tr)
    polys_split = arrow_mod._project_runs_to_polygons(runs, proxy_split, max_vertices=20)
    assert len(polys_split) == 2
    assert proxy_split.transform_path_calls == 2
    assert proxy_split.compound_path_calls == 1

    # 2. Custom transform rejecting compound Paths falls back cleanly to per-run calls.
    proxy_fail = _CountingTransformProxy(base_tr, fail_compound=True)
    polys_fallback = arrow_mod._project_runs_to_polygons(runs, proxy_fail)
    assert len(polys_fallback) == len(runs)
    # 1 failed compound attempt + 3 per-run fallback calls
    assert proxy_fail.transform_path_calls == 1 + len(runs)

    # Verify fallback polygons match batched polygons exactly.
    flat_split = [p for group in polys_split for p in group]
    flat_fallback = [p for group in polys_fallback for p in group]
    assert len(flat_split) == len(flat_fallback)
    for p_batched, p_fb in zip(flat_split, flat_fallback):
        np.testing.assert_allclose(p_batched, p_fb, rtol=1e-12, atol=1e-12)
    plt.close(fig)


@pytest.mark.parametrize(
    "proj_factory",
    [
        lambda ccrs: ccrs.PlateCarree(),
        lambda ccrs: ccrs.Robinson(central_longitude=0),
        lambda ccrs: ccrs.Robinson(central_longitude=180),
        lambda ccrs: ccrs.NorthPolarStereo(),
        lambda ccrs: ccrs.Orthographic(central_longitude=0, central_latitude=30),
    ],
)
def test_batched_projection_parity_against_per_run_across_projections(monkeypatch, proj_factory):
    ccrs = pytest.importorskip("cartopy.crs")
    lon_cyc, lat, z_cyc = _global_multi_fragment_field()
    levels = [-0.9, -0.5, 0.5, 0.9]

    # Run 1: Batched compound Path projection (production path)
    fig_batch = plt.figure(figsize=(8, 4), dpi=100)
    ax_batch = fig_batch.add_subplot(1, 1, 1, projection=proj_factory(ccrs))
    ax_batch.set_global()
    cs_batch = arrow_contour(
        lon_cyc,
        lat,
        z_cyc,
        levels=levels,
        ax=ax_batch,
        transform=ccrs.PlateCarree(),
        arrow_count=2,
        colors="black",
    )
    snap_batch = _collect_arrow_snapshot(cs_batch._skyborn_arrow_contour_artists)
    plt.close(fig_batch)

    # Run 2: Force per-run projection via monkeypatch
    def _per_run_project(
        runs: list[np.ndarray],
        transform: Any,
        max_vertices: int | None = None,
    ) -> list[list[np.ndarray]]:
        return [transform.transform_path(Path(run)).to_polygons(closed_only=False) for run in runs]

    monkeypatch.setattr(arrow_mod, "_project_runs_to_polygons", _per_run_project)

    fig_indiv = plt.figure(figsize=(8, 4), dpi=100)
    ax_indiv = fig_indiv.add_subplot(1, 1, 1, projection=proj_factory(ccrs))
    ax_indiv.set_global()
    cs_indiv = arrow_contour(
        lon_cyc,
        lat,
        z_cyc,
        levels=levels,
        ax=ax_indiv,
        transform=ccrs.PlateCarree(),
        arrow_count=2,
        colors="black",
    )
    snap_indiv = _collect_arrow_snapshot(cs_indiv._skyborn_arrow_contour_artists)
    plt.close(fig_indiv)

    assert len(snap_batch) == len(snap_indiv)
    assert len(snap_batch) > 0
    for item_b, item_i in zip(snap_batch, snap_indiv):
        assert item_b["level"] == item_i["level"]
        assert item_b["direction"] == item_i["direction"]
        assert item_b["kind"] == item_i["kind"]
        assert item_b["path_count"] == item_i["path_count"]
        np.testing.assert_allclose(item_b["meta"], item_i["meta"], rtol=1e-10, atol=1e-10)
