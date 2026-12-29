"""Tests for the display-space-thinned scatter plotting helpers."""

import importlib
from unittest.mock import Mock, patch

import matplotlib.pyplot as plt
import numpy as np
import pytest
import xarray as xr
from matplotlib.collections import PathCollection

from skybornplot import scatter as public_scatter
from skybornplot.nclcurly_core import thin_display_candidates, thin_mapped_candidates
from skybornplot.scatter import _array_scatter as array_scatter

_scatter_module = importlib.import_module("skybornplot.scatter")


class TestScatterPlot:
    """Tests for the low-level scatter plotting core."""

    def test_native_display_thinning_matches_mapped_thinning(self):
        display_points = np.array(
            [
                [10.0, 20.0],
                [12.0, 22.0],
                [50.0, 80.0],
                [52.0, 83.0],
                [95.0, 110.0],
            ],
            dtype=float,
        )
        mapped_iso = display_points.copy()
        span = 200.0
        mapped_iso[:, 0] = (mapped_iso[:, 0] - 10.0) / span
        mapped_iso[:, 1] = (mapped_iso[:, 1] - 20.0) / span

        expected_iso = thin_mapped_candidates(
            mapped_points=mapped_iso,
            spacing_frac=0.05,
        )
        actual_iso = thin_display_candidates(
            display_points=display_points,
            viewport_x0=10.0,
            viewport_y0=20.0,
            viewport_width=100.0,
            viewport_height=200.0,
            spacing_frac=0.05,
        )
        np.testing.assert_array_equal(actual_iso, expected_iso)

        # Legacy anisotropic scaling remains accessible with isotropic=False
        mapped_legacy = display_points.copy()
        mapped_legacy[:, 0] = (mapped_legacy[:, 0] - 10.0) / 100.0
        mapped_legacy[:, 1] = (mapped_legacy[:, 1] - 20.0) / 200.0
        expected_legacy = thin_mapped_candidates(
            mapped_points=mapped_legacy,
            spacing_frac=0.05,
        )
        actual_legacy = thin_display_candidates(
            display_points=display_points,
            viewport_x0=10.0,
            viewport_y0=20.0,
            viewport_width=100.0,
            viewport_height=200.0,
            spacing_frac=0.05,
            isotropic=False,
        )
        np.testing.assert_array_equal(actual_legacy, expected_legacy)

    def test_array_scatter_grid_mask_uses_default_display_thinning(self):
        x = np.linspace(0.0, 359.0, 72)
        y = np.linspace(-90.0, 90.0, 37)
        mask = np.ones((37, 72), dtype=bool)

        fig, ax = plt.subplots(figsize=(6, 4))
        result = array_scatter(ax, x, y, where=mask, s=4.0, c="k")

        assert isinstance(result, PathCollection)
        assert 0 < len(result.get_offsets()) < mask.sum()

        plt.close(fig)

    def test_array_scatter_paired_points_preserves_all_points_by_default(self):
        x = np.linspace(0.0, 10.0, 25)
        y = np.sin(x)

        fig, ax = plt.subplots(figsize=(6, 4))
        result = array_scatter(ax, x, y, s=9.0, c="tab:blue")

        assert isinstance(result, PathCollection)
        assert len(result.get_offsets()) == len(x)

        plt.close(fig)

    def test_array_scatter_paired_points_can_be_thinned_explicitly(self):
        x = np.linspace(0.0, 1.0, 120)
        y = np.zeros_like(x) + 0.5

        fig, ax = plt.subplots(figsize=(6, 4))
        result = array_scatter(ax, x, y, density=0.2, s=6.0, c="0.2")

        assert isinstance(result, PathCollection)
        assert 0 < len(result.get_offsets()) < len(x)

        plt.close(fig)

    def test_array_scatter_accepts_2d_meshgrid_coordinates(self):
        x1d = np.linspace(100.0, 120.0, 8)
        y1d = np.linspace(10.0, 30.0, 6)
        x2d, y2d = np.meshgrid(x1d, y1d, indexing="xy")
        mask = (x2d + y2d) > 125.0

        fig, ax = plt.subplots(figsize=(6, 4))
        result = array_scatter(ax, x2d, y2d, where=mask, distance=1e-6)

        assert isinstance(result, PathCollection)
        assert len(result.get_offsets()) == int(mask.sum())

        plt.close(fig)

    def test_array_scatter_cells_place_points_between_rectilinear_centers(self):
        x = np.arange(1.0, 13.0, dtype=float)
        y = np.linspace(-30.0, 30.0, 3)
        mask = np.ones((3, 12), dtype=bool)

        fig, ax = plt.subplots(figsize=(6, 4))
        result = array_scatter(
            ax,
            x,
            y,
            where=mask,
            placement="cells",
            density=1.0,
            s=4.0,
            c="k",
        )
        offsets = np.asarray(result.get_offsets(), dtype=float)

        assert isinstance(result, PathCollection)
        assert np.any(np.abs(offsets[:, 0] - np.rint(offsets[:, 0])) > 1e-6)

        plt.close(fig)

    def test_array_scatter_auto_uses_points_for_gridded_mask(self):
        x = np.linspace(0.0, 4.0, 5)
        y = np.linspace(-1.0, 1.0, 3)
        mask = np.zeros((3, 5), dtype=bool)
        mask[1, 2] = True

        fig, ax = plt.subplots(figsize=(6, 4))
        try:
            with (
                patch(
                    "skybornplot._core.scatter_engine._generate_cell_candidates",
                    side_effect=AssertionError("auto should use point coordinates"),
                ),
                patch(
                    "skybornplot._shared.coords._scatter_cell_geometry",
                    side_effect=AssertionError("auto should not infer cell geometry"),
                ),
            ):
                result = array_scatter(ax, x, y, where=mask, distance=1e-6)
        finally:
            plt.close(fig)

        offsets = np.asarray(result.get_offsets(), dtype=float)
        np.testing.assert_allclose(offsets, np.array([[x[2], y[1]]]))

    def test_array_scatter_points_placement_preserves_selected_grid_nodes(self):
        x = np.arange(1.0, 6.0, dtype=float)
        y = np.array([-15.0, 0.0, 15.0], dtype=float)
        mask = np.array(
            [
                [True, False, True, False, True],
                [False, True, False, True, False],
                [True, False, False, False, True],
            ],
            dtype=bool,
        )

        fig, ax = plt.subplots(figsize=(6, 4))
        result = array_scatter(
            ax,
            x,
            y,
            where=mask,
            placement="points",
            distance=1e-6,
        )

        expected_x, expected_y = np.meshgrid(x, y, indexing="xy")
        expected = np.column_stack([expected_x[mask], expected_y[mask]])
        offsets = np.asarray(result.get_offsets(), dtype=float)

        np.testing.assert_allclose(offsets, expected)

        plt.close(fig)

    def test_array_scatter_cells_placement_repeats_selected_candidate_styles(self):
        x = np.arange(1.0, 5.0, dtype=float)
        y = np.array([-10.0, 10.0], dtype=float)
        mask = np.array(
            [
                [True, False, True, False],
                [False, True, False, True],
            ],
            dtype=bool,
        )
        sizes = np.array([7.0, 11.0, 13.0, 17.0], dtype=float)

        fig, ax = plt.subplots(figsize=(6, 4))
        result = array_scatter(
            ax,
            x,
            y,
            where=mask,
            placement="cells",
            density=2.0,
            s=sizes,
            c="k",
        )

        observed_sizes = np.unique(np.asarray(result.get_sizes(), dtype=float))
        np.testing.assert_allclose(observed_sizes, sizes)

        plt.close(fig)

    def test_array_scatter_cells_supports_curvilinear_2d_coordinates(self):
        x_base, y_base = np.meshgrid(
            np.linspace(100.0, 112.0, 5),
            np.linspace(10.0, 22.0, 4),
            indexing="xy",
        )
        x2d = x_base + 0.35 * (y_base - y_base.mean()) / max(np.ptp(y_base), 1.0)
        y2d = y_base + 0.55 * np.sin(np.deg2rad(x_base * 4.0))
        mask = np.ones(x2d.shape, dtype=bool)

        fig, ax = plt.subplots(figsize=(6, 4))
        result = array_scatter(
            ax,
            x2d,
            y2d,
            where=mask,
            placement="cells",
            density=2.0,
            s=4.0,
            c="k",
        )
        offsets = np.asarray(result.get_offsets(), dtype=float)
        centers = np.column_stack([x2d.ravel(), y2d.ravel()])
        min_distance_sq = np.min(
            np.sum((offsets[:, np.newaxis, :] - centers[np.newaxis, :, :]) ** 2, axis=2),
            axis=1,
        )

        assert isinstance(result, PathCollection)
        assert np.any(min_distance_sq > 1e-8)

        plt.close(fig)

    def test_array_scatter_curvilinear_cells_repeat_selected_candidate_styles(self):
        x_base, y_base = np.meshgrid(
            np.linspace(0.0, 4.0, 5),
            np.linspace(-2.0, 2.0, 4),
            indexing="xy",
        )
        x2d = x_base + 0.2 * y_base
        y2d = y_base + 0.15 * np.sin(x_base)
        mask = np.array(
            [
                [True, False, True, False, False],
                [False, True, False, False, True],
                [False, False, False, True, False],
                [True, False, False, False, True],
            ],
            dtype=bool,
        )
        sizes = np.arange(mask.size, dtype=float).reshape(mask.shape) + 3.0

        fig, ax = plt.subplots(figsize=(6, 4))
        result = array_scatter(
            ax,
            x2d,
            y2d,
            where=mask,
            placement="cells",
            density=2.5,
            s=sizes,
            c="k",
        )

        observed_sizes = np.unique(np.asarray(result.get_sizes(), dtype=float))
        np.testing.assert_allclose(observed_sizes, np.unique(sizes[mask]))

        plt.close(fig)

    def test_array_scatter_subsets_grid_shaped_size_and_color_fields(self):
        x = np.linspace(0.0, 4.0, 5)
        y = np.linspace(10.0, 13.0, 4)
        mask = np.array(
            [
                [True, False, True, False, True],
                [False, True, False, True, False],
                [True, True, False, False, True],
                [False, False, True, True, False],
            ],
            dtype=bool,
        )
        sizes = np.arange(mask.size, dtype=float).reshape(mask.shape) + 5.0
        colors = np.arange(mask.size, dtype=float).reshape(mask.shape)
        linewidths = sizes / 10.0

        fig, ax = plt.subplots(figsize=(6, 4))
        result = array_scatter(
            ax,
            x,
            y,
            where=mask,
            s=sizes,
            c=colors,
            linewidths=linewidths,
            cmap="viridis",
            distance=1e-6,
        )

        np.testing.assert_allclose(result.get_sizes(), sizes[mask])
        np.testing.assert_allclose(result.get_array(), colors[mask])
        np.testing.assert_allclose(result.get_linewidths(), linewidths[mask])

        plt.close(fig)

    def test_array_scatter_accepts_color_and_linewidth_aliases(self):
        x = np.linspace(0.0, 4.0, 5)
        y = np.linspace(10.0, 13.0, 4)
        mask = np.array(
            [
                [True, False, True, False, True],
                [False, True, False, True, False],
                [True, True, False, False, True],
                [False, False, True, True, False],
            ],
            dtype=bool,
        )
        colors = np.arange(mask.size, dtype=float).reshape(mask.shape)
        linewidth = colors / 10.0 + 0.5

        fig, ax = plt.subplots(figsize=(6, 4))
        result = array_scatter(
            ax,
            x,
            y,
            where=mask,
            color=colors,
            linewidth=linewidth,
            cmap="viridis",
            vmin=0.0,
            vmax=float(colors.max()),
            distance=1e-6,
        )

        np.testing.assert_allclose(result.get_array(), colors[mask])
        np.testing.assert_allclose(result.get_linewidths(), linewidth[mask])
        assert result.norm.vmin == pytest.approx(0.0)
        assert result.norm.vmax == pytest.approx(float(colors.max()))

        plt.close(fig)

    def test_array_scatter_accepts_facecolor_and_edgecolor_aliases(self):
        x = np.linspace(0.0, 1.0, 5)
        y = np.linspace(1.0, 2.0, 5)

        fig, ax = plt.subplots(figsize=(6, 4))
        result = array_scatter(
            ax,
            x,
            y,
            s=25.0,
            facecolor="gold",
            edgecolor="face",
        )

        face = np.asarray(result.get_facecolors(), dtype=float)
        edge = np.asarray(result.get_edgecolors(), dtype=float)
        assert face.shape[0] > 0
        np.testing.assert_allclose(edge, face)

        plt.close(fig)

    def test_array_scatter_rejects_conflicting_color_aliases(self):
        x = np.linspace(0.0, 1.0, 5)
        y = np.linspace(1.0, 2.0, 5)

        fig, ax = plt.subplots(figsize=(6, 4))
        with pytest.raises(ValueError, match="Use only one of 'c' or 'color'"):
            array_scatter(ax, x, y, c="tab:red", color="tab:blue")
        plt.close(fig)

    def test_array_scatter_rejects_conflicting_linewidth_aliases(self):
        x = np.linspace(0.0, 1.0, 5)
        y = np.linspace(1.0, 2.0, 5)

        fig, ax = plt.subplots(figsize=(6, 4))
        with pytest.raises(ValueError, match="Use only one of 'linewidth' or 'linewidths'"):
            array_scatter(ax, x, y, linewidth=1.0, linewidths=2.0)
        plt.close(fig)

    def test_array_scatter_transposes_dataarray_mask_to_xy_dims(self):
        lon = xr.DataArray(
            np.linspace(100.0, 110.0, 4),
            dims=("lon",),
            coords={"lon": np.linspace(100.0, 110.0, 4)},
        )
        lat = xr.DataArray(
            np.linspace(20.0, 26.0, 3),
            dims=("lat",),
            coords={"lat": np.linspace(20.0, 26.0, 3)},
        )
        mask = xr.DataArray(
            np.array(
                [
                    [False, True, False],
                    [True, False, False],
                    [False, False, True],
                    [False, True, False],
                ],
                dtype=bool,
            ),
            dims=("lon", "lat"),
            coords={"lon": lon, "lat": lat},
        )

        fig, ax = plt.subplots(figsize=(6, 4))
        result = array_scatter(ax, lon, lat, where=mask, distance=1e-6)

        expected_lon, expected_lat = np.meshgrid(lon.data, lat.data, indexing="xy")
        expected = np.column_stack(
            [
                expected_lon[mask.transpose("lat", "lon")],
                expected_lat[mask.transpose("lat", "lon")],
            ]
        )
        offsets = np.asarray(result.get_offsets(), dtype=float)

        np.testing.assert_allclose(offsets, expected)

        plt.close(fig)

    def test_array_scatter_rejects_where_and_mask_together(self):
        x = np.linspace(0.0, 1.0, 4)
        y = np.linspace(0.0, 1.0, 3)
        mask = np.ones((3, 4), dtype=bool)

        fig, ax = plt.subplots(figsize=(6, 4))
        with pytest.raises(ValueError, match="Use only one of 'where' or 'mask'"):
            array_scatter(ax, x, y, where=mask, mask=mask)
        plt.close(fig)

    def test_array_scatter_rejects_selection_shape_mismatch(self):
        x = np.linspace(0.0, 4.0, 5)
        y = np.linspace(0.0, 3.0, 4)
        bad_mask = np.ones((5, 4), dtype=bool)

        fig, ax = plt.subplots(figsize=(6, 4))
        with pytest.raises(ValueError, match="must match candidate shape"):
            array_scatter(ax, x, y, where=bad_mask)
        plt.close(fig)

    def test_array_scatter_accepts_min_distance_as_backward_compatible_alias(self):
        x = np.linspace(0.0, 1.0, 20)
        y = np.linspace(0.0, 1.0, 10)
        mask = np.ones((10, 20), dtype=bool)

        fig, ax = plt.subplots(figsize=(6, 4))
        result = array_scatter(ax, x, y, where=mask, min_distance=1e-6)

        assert isinstance(result, PathCollection)
        assert len(result.get_offsets()) == int(mask.sum())

        plt.close(fig)

    def test_array_scatter_rejects_distance_and_min_distance_together(self):
        x = np.linspace(0.0, 1.0, 4)
        y = np.linspace(0.0, 1.0, 3)
        mask = np.ones((3, 4), dtype=bool)

        fig, ax = plt.subplots(figsize=(6, 4))
        with pytest.raises(TypeError, match="Use only one of 'distance' or 'min_distance'"):
            array_scatter(ax, x, y, where=mask, distance=0.02, min_distance=0.01)
        plt.close(fig)

    def test_array_scatter_returns_empty_collection_for_empty_selection(self):
        x = np.linspace(0.0, 4.0, 5)
        y = np.linspace(0.0, 3.0, 4)
        mask = np.zeros((4, 5), dtype=bool)

        fig, ax = plt.subplots(figsize=(6, 4))
        result = array_scatter(ax, x, y, where=mask, c="k")

        assert isinstance(result, PathCollection)
        assert len(result.get_offsets()) == 0

        plt.close(fig)

    def test_array_scatter_cells_do_not_scramble_corners_across_cells(self):
        from skybornplot._core.scatter_engine import _generate_cell_candidates
        from skybornplot._shared.coords import _scatter_cell_geometry

        x = np.arange(0.5, 12.0, 1.0, dtype=float)
        y = np.arange(0.5, 12.0, 1.0, dtype=float)
        geom = _scatter_cell_geometry(x, y)
        source_indices = np.array([1 * 12 + 1, 9 * 12 + 9], dtype=int)
        source_points = np.array([[x[1], y[1]], [x[9], y[9]]], dtype=float)

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.set_xlim(0.0, 12.0)
        ax.set_ylim(0.0, 12.0)

        # Each cell spans 1/12 of the viewport (< 0.1), so each produces 1 candidate.
        coarse_pts, coarse_pos = _generate_cell_candidates(
            ax=ax,
            transform=ax.transData,
            source_points=source_points,
            source_indices=source_indices,
            candidate_shape=(12, 12),
            cell_geometry=geom,
            spacing_fraction=0.1,
        )
        assert len(coarse_pts) == 2
        np.testing.assert_array_equal(coarse_pos, np.array([0, 1]))
        np.testing.assert_allclose(coarse_pts, source_points)

        # Finer isotropic spacing subdivides each 6x4 cell into 3x2 strictly inside its own bounds.
        fine_pts, fine_pos = _generate_cell_candidates(
            ax=ax,
            transform=ax.transData,
            source_points=source_points,
            source_indices=source_indices,
            candidate_shape=(12, 12),
            cell_geometry=geom,
            spacing_fraction=0.04,
        )
        assert len(fine_pts) == 12
        cell0 = fine_pts[fine_pos == 0]
        cell1 = fine_pts[fine_pos == 1]
        assert len(cell0) == 6 and len(cell1) == 6
        assert np.all((cell0[:, 0] > 1.0) & (cell0[:, 0] < 2.0))
        assert np.all((cell0[:, 1] > 1.0) & (cell0[:, 1] < 2.0))
        assert np.all((cell1[:, 0] > 9.0) & (cell1[:, 0] < 10.0))
        assert np.all((cell1[:, 1] > 9.0) & (cell1[:, 1] < 10.0))

        plt.close(fig)

    def test_array_scatter_handles_boolean_and_integer_masked_arrays(self):
        x = np.arange(5.0)
        y = np.arange(5.0)

        fig, ax = plt.subplots(figsize=(6, 4))
        fully_masked_bool = np.ma.array(
            np.zeros((5, 5), dtype=bool),
            mask=np.ones((5, 5), dtype=bool),
        )
        res_empty = array_scatter(ax, x, y, where=fully_masked_bool)
        assert len(res_empty.get_offsets()) == 0

        mixed_bool = np.ma.array(
            np.array(
                [
                    [True, True, False, True, False],
                    [False, True, True, False, False],
                    [False, False, False, False, False],
                    [False, False, False, False, False],
                    [False, False, False, False, False],
                ],
                dtype=bool,
            ),
            mask=np.array(
                [
                    [False, True, True, False, False],
                    [False, False, True, False, False],
                    [False, False, False, False, False],
                    [False, False, False, False, False],
                    [False, False, False, False, False],
                ],
                dtype=bool,
            ),
        )
        res_mixed = array_scatter(ax, x, y, where=mixed_bool, distance=1e-6)
        assert len(res_mixed.get_offsets()) == 3

        ma_int = np.ma.array(
            np.arange(1, 26, dtype=np.int64).reshape(5, 5),
            mask=np.eye(5, dtype=bool),
        )
        res_int = array_scatter(
            ax,
            x,
            y,
            where=ma_int,
            s=ma_int * 2,
            c=ma_int,
            cmap="viridis",
            distance=1e-6,
        )
        assert len(res_int.get_offsets()) == 20
        expected_vals = np.arange(1, 26, dtype=float).reshape(5, 5)[~np.eye(5, dtype=bool)]
        np.testing.assert_allclose(res_int.get_sizes(), expected_vals * 2.0)
        np.testing.assert_allclose(res_int.get_array(), expected_vals)

        plt.close(fig)

    def test_array_scatter_empty_selection_preserves_rgb_and_rgba_tuples(self):
        x = np.array([0.0, 1.0, 2.0])
        y = np.array([0.0, 1.0, 2.0])
        mask = np.array([False, False, False])

        fig, ax = plt.subplots(figsize=(4, 3))
        res_rgb = array_scatter(ax, x, y, where=mask, c=(0.1, 0.2, 0.3))
        assert len(res_rgb.get_offsets()) == 0
        np.testing.assert_allclose(res_rgb.get_facecolors()[0, :3], [0.1, 0.2, 0.3])

        x4 = np.array([0.0, 1.0, 2.0, 3.0])
        y4 = np.array([0.0, 1.0, 2.0, 3.0])
        mask4 = np.zeros(4, dtype=bool)
        res_rgba = array_scatter(ax, x4, y4, where=mask4, c=(0.2, 0.4, 0.6, 0.5))
        assert len(res_rgba.get_offsets()) == 0
        np.testing.assert_allclose(res_rgba.get_facecolors()[0], [0.2, 0.4, 0.6, 0.5])

        plt.close(fig)

    def test_array_scatter_1d_grid_with_nan_axis_and_log_scale_datalim(self):
        x = np.array([1.0, np.nan, 10.0, 100.0])
        y = np.array([10.0, 100.0, np.nan])
        mask = np.ones((3, 4), dtype=bool)

        fig, ax = plt.subplots(figsize=(5, 4))
        ax.set_xscale("log")
        ax.set_yscale("log")
        result = array_scatter(ax, x, y, where=mask, distance=1e-6)
        offsets = np.asarray(result.get_offsets(), dtype=float)
        assert len(offsets) == 6
        assert np.all(np.isfinite(offsets))
        assert ax.get_xlim()[0] <= 1.0 and ax.get_xlim()[1] >= 100.0
        assert ax.get_ylim()[0] <= 10.0 and ax.get_ylim()[1] >= 100.0

        plt.close(fig)

    def test_scatter_cells_geographic_polar_clamp_dateline_unwrap_and_projected_meters(
        self,
    ):
        ccrs = pytest.importorskip("cartopy.crs")

        # Polar latitude edges must be clamped to [-90, 90] so polar rows subdivide cleanly.
        fig = plt.figure(figsize=(6, 4))
        ax = fig.add_subplot(111, projection=ccrs.Robinson(central_longitude=180))
        ax.set_global()
        lon_p = np.linspace(0.0, 360.0, 19)
        lat_p = np.linspace(-90.0, 90.0, 10)
        mask_p = np.zeros((10, 19), dtype=bool)
        mask_p[0, :] = True
        mask_p[-1, :] = True
        sc_p = public_scatter(
            ax,
            lon_p,
            lat_p,
            where=mask_p,
            placement="cells",
            distance=0.02,
            transform=ccrs.PlateCarree(),
        )
        offs_p = np.asarray(sc_p.get_offsets(), dtype=float)
        assert np.any((np.abs(offs_p[:, 1]) > 80.0) & (np.abs(offs_p[:, 1]) < 90.0))
        plt.close(fig)

        # Curvilinear dateline-crossing geographic grid must unwrap continuously without tearing to 0 deg.
        lon_dl = np.array(
            [
                [178.0, 179.5, -179.0, -177.5],
                [-179.5, -178.0, -176.5, -175.0],
                [-177.0, -175.5, -174.0, -172.5],
            ]
        )
        lat_dl = np.array(
            [
                [10.0, 10.2, 10.4, 10.6],
                [12.0, 12.2, 12.4, 12.6],
                [14.0, 14.2, 14.4, 14.6],
            ]
        )
        fig = plt.figure(figsize=(6, 4))
        ax = fig.add_subplot(111, projection=ccrs.Robinson(central_longitude=180))
        ax.set_extent([165.0, 200.0, 0.0, 25.0], crs=ccrs.PlateCarree())
        sc_dl = public_scatter(
            ax,
            lon_dl,
            lat_dl,
            where=np.ones_like(lon_dl, dtype=bool),
            placement="cells",
            distance=0.02,
            transform=ccrs.PlateCarree(),
        )
        offs_dl = np.asarray(sc_dl.get_offsets(), dtype=float)
        lons_360 = np.mod(offs_dl[:, 0], 360.0)
        assert len(offs_dl) > lon_dl.size
        assert lons_360.min() > 170.0 and lons_360.max() < 195.0
        plt.close(fig)

        # Projected meter coordinates must NOT be wrapped mod 360 or clamped to [-90, 90].
        x_m = np.array(
            [
                [0.0, 500000.0, 1000000.0],
                [100000.0, 600000.0, 1100000.0],
                [200000.0, 700000.0, 1200000.0],
            ]
        )
        y_m = np.array(
            [
                [0.0, 50000.0, 100000.0],
                [500000.0, 550000.0, 600000.0],
                [1000000.0, 1050000.0, 1100000.0],
            ]
        )
        fig = plt.figure(figsize=(6, 4))
        ax = fig.add_subplot(111, projection=ccrs.Robinson())
        ax.set_global()
        sc_m = public_scatter(
            ax,
            x_m,
            y_m,
            where=np.ones_like(x_m, dtype=bool),
            placement="cells",
            distance=0.01,
        )
        offs_m = np.asarray(sc_m.get_offsets(), dtype=float)
        assert offs_m[:, 0].max() > 1_000_000.0
        assert offs_m[:, 1].max() > 1_000_000.0
        plt.close(fig)

    def test_importing_scatter_does_not_eagerly_import_xarray(self):
        import os
        import subprocess
        import sys

        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        output = subprocess.check_output(
            [
                sys.executable,
                "-B",
                "-c",
                "import sys; from skybornplot import scatter; print('xarray' in sys.modules)",
            ],
            env=env,
            text=True,
        )
        assert output.strip() == "False"


class TestScatterWrapper:
    """Tests for the public scatter wrapper."""

    def test_public_scatter_is_exported(self):
        assert callable(public_scatter)

    def test_public_scatter_uses_current_axes_when_ax_is_omitted(self):
        fig, ax = plt.subplots(figsize=(6, 4))
        x = np.linspace(0.0, 1.0, 5)
        y = np.linspace(1.0, 2.0, 5)

        result = public_scatter(x, y, c="tab:red")

        assert isinstance(result, PathCollection)
        assert result.axes is ax

        plt.close(fig)

    @patch.object(_scatter_module, "_array_scatter")
    def test_public_scatter_converts_crs_like_transform(self, mock_array_scatter):
        fig, ax = plt.subplots(figsize=(6, 4))
        mock_result = Mock(spec=PathCollection)
        mock_array_scatter.return_value = mock_result
        converted_transform = Mock()

        class DummyCRS:
            def _as_mpl_transform(self, target_ax):
                assert target_ax is ax
                return converted_transform

        public_scatter(
            ax,
            np.linspace(0.0, 1.0, 4),
            np.linspace(0.0, 1.0, 4),
            transform=DummyCRS(),
        )

        assert mock_array_scatter.call_args.kwargs["transform"] is converted_transform
        plt.close(fig)

    @patch.object(_scatter_module, "_array_scatter")
    def test_public_scatter_rejects_duplicate_axes(self, mock_array_scatter):
        fig, ax = plt.subplots(figsize=(6, 4))

        with pytest.raises(TypeError, match="received Axes both positionally"):
            public_scatter(ax, [0, 1], [0, 1], ax=ax)

        mock_array_scatter.assert_not_called()
        plt.close(fig)

    def test_scatter_rejects_bool_numeric_controls(self):
        fig, ax = plt.subplots(figsize=(4, 3))
        x = np.linspace(0.0, 1.0, 4)
        y = np.linspace(0.0, 1.0, 4)
        try:
            with pytest.raises(ValueError, match="bool"):
                public_scatter(ax, x, y, density=True)
            with pytest.raises(ValueError, match="bool"):
                public_scatter(ax, x, y, density=[True, False])  # type: ignore[list-item]
            with pytest.raises(ValueError, match="bool"):
                public_scatter(ax, x, y, distance=True)  # type: ignore[arg-type]
            with pytest.raises(ValueError, match="finite real number"):
                public_scatter(
                    ax,
                    x,
                    y,
                    where=np.ones((4, 4), dtype=bool),
                    placement="pattern",
                    angle=np.bool_(True),  # type: ignore[arg-type]
                )
        finally:
            plt.close(fig)

    def test_scatter_geoaxes_missing_transform_warning_guardrail(self):
        import warnings

        ccrs = pytest.importorskip("cartopy.crs")

        lon = np.linspace(-20.0, 20.0, 6)
        lat = np.linspace(10.0, 40.0, 5)
        mask_da = xr.DataArray(
            np.ones((lat.size, lon.size), dtype=bool),
            dims=("lat", "lon"),
            coords={
                "lon": ("lon", lon, {"units": "degrees_east"}),
                "lat": ("lat", lat, {"units": "degrees_north"}),
            },
        )
        proj_mask_da = xr.DataArray(
            np.ones((5, 6), dtype=bool),
            dims=("y", "x"),
            coords={
                "x": (
                    "x",
                    np.linspace(-30.0, 30.0, 6),
                    {"standard_name": "projection_x_coordinate", "units": "m"},
                ),
                "y": (
                    "y",
                    np.linspace(-20.0, 20.0, 5),
                    {"standard_name": "projection_y_coordinate", "units": "m"},
                ),
            },
        )

        fig = plt.figure(figsize=(8, 4))
        ax_proj = fig.add_subplot(1, 2, 1, projection=ccrs.LambertConformal())
        ax_geo = fig.add_subplot(1, 2, 2, projection=ccrs.PlateCarree())
        try:
            with pytest.warns(UserWarning) as rec:
                public_scatter(ax_proj, np.array([-10.0, 0.0, 10.0]), np.array([20.0, 30.0, 40.0]))
            msg = str(rec[0].message)
            assert "scatter()" in msg
            assert "LambertConformal" in msg
            assert "transform=ccrs.PlateCarree()" in msg
            assert "transform=ax.projection" in msg

            with pytest.warns(UserWarning, match=r"scatter\(\).*LambertConformal"):
                public_scatter(ax_proj, mask_da)

            with warnings.catch_warnings(record=True) as silent_rec:
                warnings.simplefilter("always", UserWarning)
                public_scatter(ax_geo, np.array([-10.0, 10.0]), np.array([20.0, 40.0]))
                public_scatter(
                    ax_proj,
                    np.array([-10.0, 10.0]),
                    np.array([20.0, 40.0]),
                    transform=ccrs.PlateCarree(),
                )
                public_scatter(
                    ax_proj,
                    np.array([-10.0, 10.0]),
                    np.array([20.0, 40.0]),
                    transform=ax_proj.projection,
                )
                public_scatter(ax_proj, np.array([-1.0e6, 1.0e6]), np.array([-5.0e5, 5.0e5]))
                public_scatter(ax_proj, proj_mask_da)
                public_scatter(ax_proj, np.array([]), np.array([]))
                public_scatter(ax_proj, np.array([np.nan, np.nan]), np.array([np.nan, np.nan]))
            user_warns = [w for w in silent_rec if issubclass(w.category, UserWarning)]
            assert not user_warns, [str(w.message) for w in user_warns]
        finally:
            plt.close(fig)
