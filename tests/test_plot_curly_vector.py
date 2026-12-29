"""Tests for the dataset-level curly-vector plotting modules."""

import io
import warnings
from functools import partial
from unittest.mock import Mock, patch

import matplotlib.pyplot as plt
import numpy as np
import pytest
import xarray as xr
from matplotlib.transforms import Affine2D

import skybornplot as plot_module
import skybornplot.vector as vector_module
from skybornplot._adapters.dataset_vector import (
    _ISSUED_PLOT_WARNINGS,
    _apply_dataset_isel,
    _get_plot_dataarray,
)
from skybornplot._adapters.grid_prepare import (
    _append_cyclic_column,
    _build_curvilinear_target_grid,
    _grid_spans_full_longitude,
    _normalize_density_pair,
    _prepare_source_vector_grid,
    _wrap_periodic_grid_queries,
)
from skybornplot._artists.vector_artists import _build_open_arrow_segments_batch
from skybornplot._shared.style import (
    _ncl_arrow_edge_size_px,
    _resolve_open_arrow_size,
)
from skybornplot.vector import (
    CurlyVectorKey,
    CurlyVectorPlotSet,
    _default_cartopy_target_extent,
    _default_curvilinear_regrid_shape,
    _extract_curly_vector_dataset_source,
    _extract_regular_grid_from_regridded_vectors,
    _is_curvilinear_grid,
    _maybe_as_scalar_field,
    _normalize_regrid_shape,
    curly_vector,
    curly_vector_key,
)
from tests.plot_reference_geometry import open_arrow_geometry_reference


class TestVectorFacade:
    """Test the unified public vector facade module."""

    def test_vector_module_reexports_current_public_vector_names(self):
        assert vector_module.curly_vector is curly_vector
        assert vector_module.curly_vector_key is curly_vector_key
        assert vector_module.CurlyVectorKey is CurlyVectorKey
        assert vector_module.CurlyVectorPlotSet is CurlyVectorPlotSet

    def test_plot_package_reexports_only_function_surface(self):
        assert plot_module.curly_vector is vector_module.curly_vector
        assert plot_module.curly_vector_key is vector_module.curly_vector_key
        assert not hasattr(plot_module, "CurlyVectorKey")
        assert not hasattr(plot_module, "CurlyVectorPlotSet")


class TestDatasetCurlyVector:
    """Test the curly_vector function."""

    @pytest.fixture
    def sample_data(self):
        """Create sample wind data for testing."""
        # Create 2D coordinate arrays
        x = np.linspace(-10, 10, 15)
        y = np.linspace(-5, 5, 10)

        # Create 2D grid
        X, Y = np.meshgrid(x, y)

        # Create sample wind field (circular pattern)
        u = -Y * 0.5  # u component
        v = X * 0.3  # v component

        # Create xarray Dataset
        ds = xr.Dataset(
            {
                "u": (["y", "x"], u),
                "v": (["y", "x"], v),
            },
            coords={"x": (["x"], x), "y": (["y"], y)},
        )

        return ds

    def test_curly_vector_basic(self, sample_data):
        """Test basic curly_vector functionality."""
        fig, ax = plt.subplots(figsize=(8, 6))

        # Create dataset curly-vector plot
        result = curly_vector(sample_data, x="x", y="y", u="u", v="v", ax=ax, density=1)

        # Check return type
        assert isinstance(result, CurlyVectorPlotSet)

        # Check that result has required attributes
        assert hasattr(result, "lines")
        assert hasattr(result, "arrows")
        assert hasattr(result, "resolution")
        assert hasattr(result, "magnitude")

        plt.close(fig)

    def test_curly_vector_with_parameters(self, sample_data):
        """Test curly_vector with various parameters."""
        fig, ax = plt.subplots(figsize=(8, 6))

        result = curly_vector(
            sample_data,
            x="x",
            y="y",
            u="u",
            v="v",
            ax=ax,
            density=2,
            linewidth=2.0,
            color="red",
            arrowsize=1.5,
            arrowstyle="->",
        )

        assert isinstance(result, CurlyVectorPlotSet)
        assert result.linewidth == 2.0
        assert result.color == "red"
        assert result.arrowsize == 1.5
        assert result.arrowstyle == "->"

        plt.close(fig)

    def test_curly_vector_no_axes(self, sample_data):
        """Test curly_vector without providing axes."""
        # This should use current axes
        plt.figure(figsize=(8, 6))

        result = curly_vector(sample_data, x="x", y="y", u="u", v="v", density=1)

        assert isinstance(result, CurlyVectorPlotSet)
        plt.close()

    @patch("skybornplot.vector._array_curly_vector")
    def test_curly_vector_array_input_uses_current_axes(self, mock_curly_vector):
        """Array input should default to the current axes when ax is omitted."""
        mock_result = Mock(spec=CurlyVectorPlotSet)
        mock_curly_vector.return_value = mock_result

        x = np.linspace(-10.0, 10.0, 6)
        y = np.linspace(-5.0, 5.0, 5)
        u = np.ones((5, 6))
        v = np.ones((5, 6)) * 2.0

        fig, ax = plt.subplots(figsize=(8, 6))
        result = curly_vector(x, y, u, v, density=0.8)

        call_args = mock_curly_vector.call_args
        assert call_args[0][0] is ax
        np.testing.assert_allclose(call_args[0][1], x)
        np.testing.assert_allclose(call_args[0][2], y)
        np.testing.assert_allclose(call_args[0][3], u)
        np.testing.assert_allclose(call_args[0][4], v)
        assert call_args[1]["density"] == 0.8
        assert result is mock_result

        plt.close(fig)

    @patch("skybornplot.vector._array_curly_vector")
    def test_curly_vector_array_input_accepts_ax_keyword(self, mock_curly_vector):
        """Array input should also accept ax=... like pyplot.quiver()."""
        mock_result = Mock(spec=CurlyVectorPlotSet)
        mock_curly_vector.return_value = mock_result

        x = np.linspace(100.0, 110.0, 4)
        y = np.linspace(20.0, 26.0, 3)
        u = np.ones((3, 4)) * 3.0
        v = np.ones((3, 4)) * -1.5

        fig, ax = plt.subplots(figsize=(8, 6))
        result = curly_vector(x, y, u, v, ax=ax, color="k")

        call_args = mock_curly_vector.call_args
        assert call_args[0][0] is ax
        assert call_args[1]["color"] == "k"
        assert result is mock_result

        plt.close(fig)

    @patch("skybornplot.vector._array_curly_vector")
    def test_curly_vector_array_input_forwards_quiver_style_kwargs(self, mock_curly_vector):
        """The public wrapper should pass through supported quiver-like style kwargs."""
        mock_result = Mock(spec=CurlyVectorPlotSet)
        mock_curly_vector.return_value = mock_result

        x = np.linspace(100.0, 110.0, 4)
        y = np.linspace(20.0, 26.0, 3)
        u = np.ones((3, 4)) * 3.0
        v = np.ones((3, 4)) * -1.5

        fig, ax = plt.subplots(figsize=(8, 6))
        result = curly_vector(
            x,
            y,
            u,
            v,
            ax=ax,
            alpha=0.4,
            facecolor="gold",
            edgecolor="firebrick",
            pivot="mid",
            rasterized=True,
        )

        call_args = mock_curly_vector.call_args
        assert call_args[0][0] is ax
        assert call_args[1]["alpha"] == pytest.approx(0.4)
        assert call_args[1]["facecolor"] == "gold"
        assert call_args[1]["edgecolor"] == "firebrick"
        assert call_args[1]["pivot"] == "mid"
        assert call_args[1]["rasterized"] is True
        assert result is mock_result

        plt.close(fig)

    @patch("skybornplot.vector._array_curly_vector")
    def test_curly_vector_array_input_forwards_quiver_style_aliases(self, mock_curly_vector):
        """The public wrapper should resolve Matplotlib-style aliases."""
        mock_result = Mock(spec=CurlyVectorPlotSet)
        mock_curly_vector.return_value = mock_result

        x = np.linspace(100.0, 110.0, 4)
        y = np.linspace(20.0, 26.0, 3)
        u = np.ones((3, 4)) * 3.0
        v = np.ones((3, 4)) * -1.5
        color_field = np.arange(12, dtype=float).reshape(3, 4)

        fig, ax = plt.subplots(figsize=(8, 6))
        result = curly_vector(
            x,
            y,
            u,
            v,
            ax=ax,
            c=color_field,
            linewidths=1.75,
            facecolors="gold",
            edgecolors="navy",
            vmin=0.0,
            vmax=10.0,
        )

        call_args = mock_curly_vector.call_args
        np.testing.assert_allclose(call_args[1]["color"], color_field)
        assert call_args[1]["linewidth"] == pytest.approx(1.75)
        assert call_args[1]["facecolor"] == "gold"
        assert call_args[1]["edgecolor"] == "navy"
        assert call_args[1]["vmin"] == pytest.approx(0.0)
        assert call_args[1]["vmax"] == pytest.approx(10.0)
        assert result is mock_result

        plt.close(fig)

    @patch("skybornplot.vector._array_curly_vector")
    def test_curly_vector_dataset_input_resolves_quiver_style_aliases(self, mock_curly_vector, sample_data):
        """Dataset wrapper should apply aliases before style-field preparation."""
        mock_result = Mock(spec=CurlyVectorPlotSet)
        mock_curly_vector.return_value = mock_result

        fig, ax = plt.subplots(figsize=(8, 6))
        color_field = sample_data["u"] ** 2 + sample_data["v"] ** 2
        linewidth_field = xr.full_like(sample_data["u"], 1.25)

        result = curly_vector(
            sample_data,
            x="x",
            y="y",
            u="u",
            v="v",
            ax=ax,
            c=color_field,
            linewidths=linewidth_field,
            facecolors="gold",
            edgecolors="navy",
            vmin=0.0,
            vmax=50.0,
        )

        call_args = mock_curly_vector.call_args
        assert call_args[0][0] is ax
        np.testing.assert_allclose(call_args[0][1], sample_data["x"].values)
        np.testing.assert_allclose(call_args[0][2], sample_data["y"].values)
        np.testing.assert_allclose(call_args[1]["color"], color_field.values)
        np.testing.assert_allclose(call_args[1]["linewidth"], linewidth_field.values)
        assert call_args[1]["facecolor"] == "gold"
        assert call_args[1]["edgecolor"] == "navy"
        assert call_args[1]["vmin"] == pytest.approx(0.0)
        assert call_args[1]["vmax"] == pytest.approx(50.0)
        assert result is mock_result

        plt.close(fig)

    @patch("skybornplot.vector._array_curly_vector")
    def test_curly_vector_wrapper_default_arrowstyle_matches_core(self, mock_curly_vector, sample_data):
        """Dataset wrapper should use the same default arrowstyle as the core API."""
        fig, ax = plt.subplots(figsize=(8, 6))
        mock_result = Mock(spec=CurlyVectorPlotSet)
        mock_curly_vector.return_value = mock_result

        curly_vector(sample_data, x="x", y="y", u="u", v="v", ax=ax)

        assert mock_curly_vector.call_args.kwargs["arrowstyle"] == "->"

        plt.close(fig)

    def test_curly_vector_integration_directions(self, sample_data):
        """Test different integration directions."""
        directions = ["forward", "backward", "both"]

        for direction in directions:
            fig, ax = plt.subplots(figsize=(6, 4))

            result = curly_vector(
                sample_data,
                x="x",
                y="y",
                u="u",
                v="v",
                ax=ax,
                integration_direction=direction,
            )

            assert isinstance(result, CurlyVectorPlotSet)
            assert result.integration_direction == direction

            plt.close(fig)

    def test_curly_vector_with_start_points(self, sample_data):
        """Test curly_vector with custom start points."""
        fig, ax = plt.subplots(figsize=(8, 6))

        # Define custom start points
        start_points = np.array([[-5, -2], [0, 0], [5, 2]])

        result = curly_vector(sample_data, x="x", y="y", u="u", v="v", ax=ax, start_points=start_points)

        assert isinstance(result, CurlyVectorPlotSet)
        np.testing.assert_array_equal(result.start_points, start_points)

        plt.close(fig)

    def test_curly_vector_with_transform(self, sample_data):
        """Test curly_vector with transform parameter."""
        fig, ax = plt.subplots(figsize=(8, 6))

        # Skip this test due to complex mock transform requirements
        plt.close(fig)
        pytest.skip("Transform test requires complex matplotlib transform mocking")

    @patch("skybornplot.vector._array_curly_vector")
    def test_curly_vector_converts_crs_like_transform(self, mock_curly_vector, sample_data):
        """Test CRS-like objects are converted through _as_mpl_transform."""
        fig, ax = plt.subplots(figsize=(8, 6))
        mock_result = Mock(spec=CurlyVectorPlotSet)
        mock_curly_vector.return_value = mock_result
        converted_transform = Mock()

        class DummyCRS:
            def _as_mpl_transform(self, target_ax):
                assert target_ax is ax
                return converted_transform

        curly_vector(
            sample_data,
            x="x",
            y="y",
            u="u",
            v="v",
            ax=ax,
            transform=DummyCRS(),
        )

        assert mock_curly_vector.call_args[1]["transform"] is converted_transform
        plt.close(fig)

    def test_curly_vector_with_colormap(self, sample_data):
        """Test curly_vector with colormap settings."""
        fig, ax = plt.subplots(figsize=(8, 6))

        # Create color data
        color_data = np.random.randn(10, 15)

        result = curly_vector(
            sample_data,
            x="x",
            y="y",
            u="u",
            v="v",
            ax=ax,
            color=color_data,
            cmap="viridis",
            norm=plt.Normalize(vmin=0, vmax=1),
        )

        assert isinstance(result, CurlyVectorPlotSet)
        plt.close(fig)

    @patch("skybornplot.vector._array_curly_vector")
    def test_curly_vector_coerces_arraylike_color_and_linewidth(self, mock_curly_vector, sample_data):
        """Array-like color/linewidth inputs should be normalized to ndarrays."""
        mock_result = Mock(spec=CurlyVectorPlotSet)
        mock_curly_vector.return_value = mock_result

        fig, ax = plt.subplots(figsize=(8, 6))
        color = sample_data["u"]
        linewidth = xr.DataArray(
            np.full(sample_data["u"].shape, 0.75),
            dims=sample_data["u"].dims,
            coords=sample_data["u"].coords,
        )

        curly_vector(
            sample_data,
            x="x",
            y="y",
            u="u",
            v="v",
            ax=ax,
            color=color,
            linewidth=linewidth,
        )

        call_args = mock_curly_vector.call_args
        assert isinstance(call_args[1]["color"], np.ndarray)
        assert isinstance(call_args[1]["linewidth"], np.ndarray)
        np.testing.assert_allclose(call_args[1]["color"], color.data)
        np.testing.assert_allclose(call_args[1]["linewidth"], linewidth.data)

        plt.close(fig)

    @patch("skybornplot.vector._regrid_cartopy_vectors")
    @patch("skybornplot.vector._array_curly_vector")
    def test_curly_vector_regrids_cartopy_vectors(self, mock_curly_vector, mock_regrid_vectors, sample_data):
        """Test projection-aware vector regridding before calling curly_vector."""
        fig, ax = plt.subplots(figsize=(8, 6))
        mock_result = Mock(spec=CurlyVectorPlotSet)
        mock_curly_vector.return_value = mock_result

        x_grid, y_grid = np.meshgrid(np.linspace(-2, 2, 4), np.linspace(-1, 1, 3))
        u_grid = np.full_like(x_grid, 5.0)
        v_grid = np.full_like(y_grid, 1.5)
        color_grid = np.full_like(x_grid, 7.0)
        linewidth_grid = np.full_like(x_grid, 0.8)
        mock_regrid_vectors.return_value = (
            x_grid,
            y_grid,
            u_grid,
            v_grid,
            color_grid,
            linewidth_grid,
        )

        class DummyCRS:
            def _as_mpl_transform(self, target_ax):
                return Mock()

        ax.projection = Mock()
        curly_vector(
            sample_data,
            x="x",
            y="y",
            u="u",
            v="v",
            ax=ax,
            transform=DummyCRS(),
            regrid_shape=(4, 3),
            color=sample_data["u"],
            linewidth=xr.DataArray(
                np.ones_like(sample_data["u"].data),
                dims=sample_data["u"].dims,
                coords=sample_data["u"].coords,
            ),
        )

        mock_regrid_vectors.assert_called_once()
        call_args = mock_curly_vector.call_args
        np.testing.assert_allclose(call_args[0][1], x_grid[0, :])
        np.testing.assert_allclose(call_args[0][2], y_grid[:, 0])
        np.testing.assert_allclose(call_args[0][3], u_grid)
        np.testing.assert_allclose(call_args[0][4], v_grid)
        np.testing.assert_allclose(call_args[1]["color"], color_grid)
        np.testing.assert_allclose(call_args[1]["linewidth"], linewidth_grid)
        assert call_args[1]["transform"] is None

        plt.close(fig)

    def test_curly_vector_regrid_requires_cartopy_crs(self, sample_data):
        """Test that regrid_shape requires a CRS-like transform."""
        fig, ax = plt.subplots(figsize=(8, 6))

        with pytest.raises(ValueError, match="regrid_shape requires a Cartopy CRS"):
            curly_vector(
                sample_data,
                x="x",
                y="y",
                u="u",
                v="v",
                ax=ax,
                regrid_shape=20,
            )

        plt.close(fig)

    @patch("skybornplot.vector._array_curly_vector")
    def test_curly_vector_supports_isel_for_multidimensional_inputs(self, mock_curly_vector):
        """Test that curly_vector can select a 2D slice via isel."""
        mock_result = Mock(spec=CurlyVectorPlotSet)
        mock_curly_vector.return_value = mock_result
        _ISSUED_PLOT_WARNINGS.clear()

        x = np.linspace(100.0, 110.0, 6)
        y = np.linspace(20.0, 28.0, 5)
        u = np.arange(2 * 3 * 5 * 6, dtype=float).reshape(2, 3, 5, 6)
        v = -u
        ds = xr.Dataset(
            {
                "u": (["time", "level", "y", "x"], u),
                "v": (["time", "level", "y", "x"], v),
            },
            coords={"x": x, "y": y},
        )

        fig, ax = plt.subplots(figsize=(8, 6))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            curly_vector(
                ds,
                x="x",
                y="y",
                u="u",
                v="v",
                ax=ax,
                isel={"time": 1, "level": 2},
            )

        call_args = mock_curly_vector.call_args
        np.testing.assert_allclose(call_args[0][1], x)
        np.testing.assert_allclose(call_args[0][2], y)
        np.testing.assert_allclose(call_args[0][3], u[1, 2])
        np.testing.assert_allclose(call_args[0][4], v[1, 2])
        messages = [str(item.message) for item in caught if "Ignoring isel indexers" in str(item.message)]
        assert len(messages) == 1

        plt.close(fig)

    @patch("skybornplot.vector._array_curly_vector")
    def test_curly_vector_sorts_descending_rectilinear_coordinates(self, mock_curly_vector):
        """Descending 1D x/y coordinates should be normalized for plotting."""
        mock_result = Mock(spec=CurlyVectorPlotSet)
        mock_curly_vector.return_value = mock_result

        x = np.array([110.0, 108.0, 106.0, 104.0])
        y = np.array([30.0, 25.0, 20.0])
        u = np.arange(12, dtype=float).reshape(3, 4)
        v = -u
        ds = xr.Dataset(
            {"u": (["y", "x"], u), "v": (["y", "x"], v)},
            coords={"x": x, "y": y},
        )

        fig, ax = plt.subplots(figsize=(8, 6))
        curly_vector(ds, x="x", y="y", u="u", v="v", ax=ax)

        call_args = mock_curly_vector.call_args
        np.testing.assert_allclose(call_args[0][1], x[::-1])
        np.testing.assert_allclose(call_args[0][2], y[::-1])
        np.testing.assert_allclose(call_args[0][3], u[::-1, ::-1])
        np.testing.assert_allclose(call_args[0][4], v[::-1, ::-1])

        plt.close(fig)

    @patch("skybornplot.vector._regrid_curvilinear_vectors")
    @patch("skybornplot.vector._array_curly_vector")
    def test_curly_vector_regularizes_curvilinear_coordinates(
        self, mock_curly_vector, mock_regrid_curvilinear
    ):
        """Test that 2D curvilinear coordinates are regularized before plotting."""
        mock_result = Mock(spec=CurlyVectorPlotSet)
        mock_curly_vector.return_value = mock_result

        x = np.array(
            [
                [100.0, 102.0, 104.0, 106.0],
                [100.4, 102.4, 104.4, 106.4],
                [100.8, 102.8, 104.8, 106.8],
            ]
        )
        y = np.array(
            [
                [20.0, 20.2, 20.4, 20.6],
                [22.0, 22.2, 22.4, 22.6],
                [24.0, 24.2, 24.4, 24.6],
            ]
        )
        u = np.ones_like(x)
        v = np.ones_like(x) * 2.0
        ds = xr.Dataset(
            {
                "x2d": (["y", "x"], x),
                "y2d": (["y", "x"], y),
                "u": (["y", "x"], u),
                "v": (["y", "x"], v),
            }
        )

        lon1d = np.linspace(100.0, 107.0, 5)
        lat1d = np.linspace(20.0, 24.5, 4)
        u_reg = np.full((4, 5), 3.0)
        v_reg = np.full((4, 5), 1.0)
        mock_regrid_curvilinear.return_value = (lon1d, lat1d, u_reg, v_reg)

        fig, ax = plt.subplots(figsize=(8, 6))
        curly_vector(
            ds,
            x="x2d",
            y="y2d",
            u="u",
            v="v",
            ax=ax,
            curvilinear_regrid_shape=(5, 4),
        )

        mock_regrid_curvilinear.assert_called_once()
        call_args = mock_curly_vector.call_args
        np.testing.assert_allclose(call_args[0][1], lon1d)
        np.testing.assert_allclose(call_args[0][2], lat1d)
        np.testing.assert_allclose(call_args[0][3], u_reg)
        np.testing.assert_allclose(call_args[0][4], v_reg)

        plt.close(fig)

    def test_curly_vector_rejects_unaligned_vector_components(self):
        """Vector components must already live on the same physical grid."""
        x = np.linspace(100.0, 110.0, 6)
        y = np.linspace(20.0, 28.0, 5)
        ds = xr.Dataset(
            {
                "u": (["y", "x_u"], np.ones((5, 7))),
                "v": (["y_v", "x"], np.ones((6, 6))),
            },
            coords={"x": x, "y": y},
        )

        fig, ax = plt.subplots(figsize=(8, 6))
        with pytest.raises(ValueError, match="same physical grid"):
            curly_vector(ds, x="x", y="y", u="u", v="v", ax=ax)
        plt.close(fig)

    def test_curly_vector_with_zorder(self, sample_data):
        """Test curly_vector with zorder parameter."""
        fig, ax = plt.subplots(figsize=(8, 6))

        result = curly_vector(sample_data, x="x", y="y", u="u", v="v", ax=ax, zorder=10)

        assert isinstance(result, CurlyVectorPlotSet)
        plt.close(fig)

    def test_curly_vector_grains_parameter(self, sample_data):
        """Test curly_vector with different grains settings."""
        fig, ax = plt.subplots(figsize=(8, 6))

        with pytest.warns(FutureWarning, match="compatibility-only"):
            result = curly_vector(
                sample_data,
                x="x",
                y="y",
                u="u",
                v="v",
                ax=ax,
                grains=20,
                broken_streamlines=False,
            )

        assert isinstance(result, CurlyVectorPlotSet)
        plt.close(fig)

    @patch("skybornplot.vector._array_curly_vector")
    def test_curly_vector_calls_curly_vector(self, mock_curly_vector, sample_data):
        """Test that curly_vector properly calls curly_vector."""
        mock_result = Mock(spec=CurlyVectorPlotSet)
        mock_curly_vector.return_value = mock_result

        fig, ax = plt.subplots(figsize=(8, 6))

        result = curly_vector(sample_data, x="x", y="y", u="u", v="v", ax=ax, density=2, linewidth=1.5)

        # Check that curly_vector was called
        mock_curly_vector.assert_called_once()

        # Check some of the arguments passed to curly_vector
        call_args = mock_curly_vector.call_args
        assert call_args[0][0] == ax  # First argument should be axes
        assert call_args[1]["density"] == 2
        assert call_args[1]["linewidth"] == 1.5
        assert "render_mode" not in call_args[1]

        assert result == mock_result
        plt.close(fig)

    @patch("skybornplot.vector._array_curly_vector")
    def test_curly_vector_forwards_ncl_options(self, mock_curly_vector, sample_data):
        """Test forwarding of the NCL-like rendering options."""
        mock_result = Mock(spec=CurlyVectorPlotSet)
        mock_curly_vector.return_value = mock_result

        fig, ax = plt.subplots(figsize=(8, 6))

        curly_vector(
            sample_data,
            x="x",
            y="y",
            u="u",
            v="v",
            ax=ax,
            anchor="tail",
            ref_magnitude=12.0,
            ref_length=0.05,
            min_frac_length=0.6,
            min_distance=0.02,
            ncl_preset="profile",
        )

        call_args = mock_curly_vector.call_args
        assert "render_mode" not in call_args[1]
        assert call_args[1]["anchor"] == "tail"
        assert call_args[1]["ref_magnitude"] == 12.0
        assert call_args[1]["ref_length"] == 0.05
        assert call_args[1]["min_frac_length"] == 0.6
        assert call_args[1]["min_distance"] == 0.02
        assert call_args[1]["ncl_preset"] == "profile"

        plt.close(fig)

    @patch("skybornplot.vector._array_curly_vector")
    def test_curly_vector_forwards_ref_length_px(self, mock_curly_vector, sample_data):
        """Test forwarding of ref_length_px for cross-figure comparison."""
        mock_result = Mock(spec=CurlyVectorPlotSet)
        mock_curly_vector.return_value = mock_result

        fig, ax = plt.subplots(figsize=(8, 6))

        curly_vector(
            sample_data,
            x="x",
            y="y",
            u="u",
            v="v",
            ax=ax,
            ref_magnitude=10.0,
            ref_length_px=50.0,
        )

        call_args = mock_curly_vector.call_args
        assert call_args[1]["ref_magnitude"] == 10.0
        assert call_args[1]["ref_length_px"] == 50.0

        plt.close(fig)

    def test_curly_vector_no_longer_accepts_render_mode_argument(self, sample_data):
        """The wrapper should expose only the NCL-like path."""
        fig, ax = plt.subplots(figsize=(8, 6))

        with pytest.raises(TypeError):
            curly_vector(
                sample_data,
                x="x",
                y="y",
                u="u",
                v="v",
                ax=ax,
                render_mode="ncl_curly",
            )

        plt.close(fig)


class TestDatasetCurlyVectorHelpers:
    """Unit tests for dataset/cartopy helper branches."""

    def test_apply_dataset_isel_warns_once_for_unused_indexers(self):
        da = xr.DataArray(
            np.arange(2 * 3 * 4).reshape(2, 3, 4),
            dims=("time", "level", "x"),
        )
        _ISSUED_PLOT_WARNINGS.clear()

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            selected = _apply_dataset_isel(da, {"time": 1, "lat": 0})
            repeated = _apply_dataset_isel(da, {"time": 1, "lat": 0})

        assert selected.dims == ("level", "x")
        np.testing.assert_array_equal(selected.data, da.isel(time=1).data)
        np.testing.assert_array_equal(repeated.data, da.isel(time=1).data)
        messages = [str(item.message) for item in caught if "Ignoring isel indexers" in str(item.message)]
        assert len(messages) == 1

    def test_get_plot_dataarray_rejects_scalar_after_selection(self):
        ds = xr.Dataset({"x": (["time"], np.array([1.0]))})

        with pytest.raises(ValueError, match="x must resolve to at least one dimension"):
            _get_plot_dataarray(ds, "x", isel={"time": 0}, role="x")

    def test_get_plot_dataarray_rejects_more_than_2d_after_selection(self):
        data = np.arange(2 * 3 * 4 * 5, dtype=float).reshape(2, 3, 4, 5)
        ds = xr.Dataset({"u": (["time", "level", "y", "x"], data)})

        with pytest.raises(
            ValueError,
            match=r"u must resolve to 1D or 2D data after selection; remaining dims",
        ):
            _get_plot_dataarray(ds, "u", isel={"time": 0}, role="u")

    def test_extract_curly_vector_dataset_source_rejects_non_2d_vectors(self):
        ds = xr.Dataset(
            {
                "x": (["x"], np.linspace(0.0, 2.0, 3)),
                "y": (["y"], np.linspace(0.0, 1.0, 2)),
                "u": (["x"], np.linspace(1.0, 3.0, 3)),
                "v": (["y", "x"], np.ones((2, 3))),
            }
        )

        with pytest.raises(ValueError, match="u and v must each resolve to 2D arrays"):
            _extract_curly_vector_dataset_source(ds, "x", "y", "u", "v")

    def test_extract_curly_vector_dataset_source_rejects_mixed_coordinate_dims(self):
        x = xr.DataArray(np.linspace(0.0, 2.0, 3), dims=("x",))
        y = xr.DataArray(np.ones((2, 3)), dims=("y", "x"))
        ds = xr.Dataset(
            {
                "x": x,
                "y2d": y,
                "u": (["y", "x"], np.ones((2, 3))),
                "v": (["y", "x"], np.ones((2, 3))),
            }
        )

        with pytest.raises(ValueError, match="x and y must both be 1D or both be 2D"):
            _extract_curly_vector_dataset_source(ds, "x", "y2d", "u", "v")

    def test_default_cartopy_target_extent_uses_axes_when_available(self):
        ax = Mock()
        ax.projection = object()
        ax.get_extent.return_value = (-10.0, 10.0, -5.0, 5.0)

        assert _default_cartopy_target_extent(ax, None) == (-10.0, 10.0, -5.0, 5.0)
        assert _default_cartopy_target_extent(ax, (1.0, 2.0, 3.0, 4.0)) == (
            1.0,
            2.0,
            3.0,
            4.0,
        )

    def test_default_cartopy_target_extent_handles_axes_errors(self):
        ax = Mock()
        ax.projection = object()
        ax.get_extent.side_effect = RuntimeError("boom")

        assert _default_cartopy_target_extent(ax, None) is None
        assert _default_cartopy_target_extent(object(), None) is None

    def test_normalize_regrid_shape_and_density_pair_helpers(self):
        assert _normalize_regrid_shape(1) == (2, 2)
        assert _normalize_regrid_shape((7.9, 3.1)) == (7, 3)
        assert _normalize_density_pair(0.8) == (0.8, 0.8)
        assert _normalize_density_pair((0.6, 1.4)) == (0.6, 1.4)

        with pytest.raises(ValueError, match="density must be a scalar"):
            _normalize_density_pair((1.0, 2.0, 3.0))

    def test_is_curvilinear_grid_distinguishes_rectilinear_and_warped_meshes(self):
        x1d = np.linspace(100.0, 106.0, 4)
        y1d = np.linspace(20.0, 24.0, 3)
        x_rect, y_rect = np.meshgrid(x1d, y1d)

        assert bool(_is_curvilinear_grid(x_rect, y_rect)) is False

        x_warped = x_rect + np.array(
            [
                [0.0, 0.0, 0.0, 0.0],
                [0.2, 0.2, 0.2, 0.2],
                [0.4, 0.4, 0.4, 0.4],
            ]
        )
        assert bool(_is_curvilinear_grid(x_warped, y_rect)) is True

        with pytest.raises(ValueError, match="matching shapes"):
            _is_curvilinear_grid(np.ones((2, 3)), np.ones((3, 2)))

    def test_default_curvilinear_regrid_shape_respects_density_and_source_size(self):
        x = np.zeros((12, 20))

        assert _default_curvilinear_regrid_shape(x, density=0.4) == (20, 12)
        assert _default_curvilinear_regrid_shape(x, density=(2.0, 3.0)) == (20, 12)

    def test_build_curvilinear_target_grid_unwraps_longitude_and_rejects_all_nan(self):
        lon = np.array([[170.0, 175.0, -179.0], [170.0, 175.0, -179.0]])
        lat = np.array([[10.0, 10.0, 10.0], [20.0, 20.0, 20.0]])

        lon1d, lat1d = _build_curvilinear_target_grid(lon, lat, (4, 3))

        assert lon1d[0] == pytest.approx(170.0)
        assert lon1d[-1] == pytest.approx(181.0)
        assert lat1d[0] == pytest.approx(10.0)
        assert lat1d[-1] == pytest.approx(20.0)

        with pytest.raises(ValueError, match="contain no finite points"):
            _build_curvilinear_target_grid(
                np.full((2, 2), np.nan),
                np.full((2, 2), np.nan),
                (3, 3),
            )

    def test_maybe_as_scalar_field_accepts_only_matching_arrays(self):
        expected_shape = (2, 3)

        assert _maybe_as_scalar_field(None, expected_shape) is None
        assert _maybe_as_scalar_field("k", expected_shape) is None
        assert _maybe_as_scalar_field(2.0, expected_shape) is None
        assert _maybe_as_scalar_field(np.ones((3, 2)), expected_shape) is None
        np.testing.assert_allclose(
            _maybe_as_scalar_field([[1, 2, 3], [4, 5, 6]], expected_shape),
            np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
        )

    def test_prepare_source_vector_grid_sorts_descending_coordinates(self):
        x = np.array([30.0, 20.0, 10.0])
        y = np.array([50.0, 40.0])
        u = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        v = -u
        scalar = u + 100.0

        x_out, y_out, u_out, v_out, scalars_out = _prepare_source_vector_grid(x, y, u, v, scalars=(scalar,))

        np.testing.assert_allclose(x_out, np.array([10.0, 20.0, 30.0]))
        np.testing.assert_allclose(y_out, np.array([40.0, 50.0]))
        np.testing.assert_allclose(u_out, np.array([[6.0, 5.0, 4.0], [3.0, 2.0, 1.0]]))
        np.testing.assert_allclose(v_out, -u_out)
        np.testing.assert_allclose(scalars_out[0], u_out + 100.0)

    def test_prepare_source_vector_grid_appends_cyclic_column_for_global_longitude(
        self,
    ):
        x = np.array([0.0, 90.0, 180.0, 270.0])
        y = np.array([-30.0, 30.0])
        u = np.arange(8.0).reshape(2, 4)
        v = -u
        scalar = np.full((2, 4), 7.0)

        x_out, y_out, u_out, v_out, scalars_out = _prepare_source_vector_grid(x, y, u, v, scalars=(scalar,))

        np.testing.assert_allclose(x_out, np.array([0.0, 90.0, 180.0, 270.0, 360.0]))
        np.testing.assert_allclose(y_out, y)
        np.testing.assert_allclose(u_out[:, -1], u[:, 0])
        np.testing.assert_allclose(v_out[:, -1], v[:, 0])
        np.testing.assert_allclose(scalars_out[0][:, -1], scalar[:, 0])

    def test_prepare_source_vector_grid_rejects_non_rectilinear_axes(self):
        with pytest.raises(ValueError, match="requires 1D or meshgrid"):
            _prepare_source_vector_grid(
                np.ones((2, 2, 2)),
                np.ones((2, 2)),
                np.ones((2, 2)),
                np.ones((2, 2)),
            )

    def test_periodic_grid_helpers_wrap_queries_and_append_cyclic_data(self):
        x = np.array([0.0, 120.0, 240.0])
        field = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

        assert bool(_grid_spans_full_longitude(x)) is True
        x_cyclic, field_cyclic = _append_cyclic_column(x, field)
        np.testing.assert_allclose(x_cyclic, np.array([0.0, 120.0, 240.0, 360.0]))
        np.testing.assert_allclose(field_cyclic[:, -1], field[:, 0])
        np.testing.assert_allclose(
            _wrap_periodic_grid_queries(np.array([-10.0, 361.0]), x),
            np.array([-10.0, 1.0]),
        )
        np.testing.assert_allclose(
            _wrap_periodic_grid_queries(np.array([-10.0, 361.0]), np.array([0.0, 1.0])),
            np.array([-10.0, 361.0]),
        )

    def test_periodic_grid_helpers_wrap_queries_after_cyclic_append(self):
        x = np.array([0.0, 120.0, 240.0])
        field = np.array([[1.0, 2.0, 3.0]])

        x_cyclic, _ = _append_cyclic_column(x, field)

        np.testing.assert_allclose(
            _wrap_periodic_grid_queries(np.array([-10.0, 361.0]), x_cyclic),
            np.array([350.0, 1.0]),
        )

    def test_extract_curly_vector_dataset_source_transposes_2d_coords_to_match_uv_dims(
        self,
    ):
        x_values = np.array([[10.0, 20.0], [30.0, 40.0]])
        y_values = np.array([[50.0, 60.0], [70.0, 80.0]])
        u_values = np.array([[1.0, 2.0], [3.0, 4.0]])
        v_values = -u_values

        ds = xr.Dataset(
            {
                "u": (("y", "x"), u_values),
                "v": (("y", "x"), v_values),
                "lon": (("x", "y"), x_values),
                "lat": (("x", "y"), y_values),
            }
        )

        x_out, y_out, u_out, v_out = _extract_curly_vector_dataset_source(ds, "lon", "lat", "u", "v")

        np.testing.assert_allclose(x_out, x_values.transpose())
        np.testing.assert_allclose(y_out, y_values.transpose())
        np.testing.assert_allclose(u_out, u_values)
        np.testing.assert_allclose(v_out, v_values)

    @patch("skybornplot.vector._array_curly_vector")
    def test_curly_vector_dataset_flips_external_style_fields_with_descending_axes(self, mock_curly_vector):
        u_values = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        v_values = -u_values
        color = xr.DataArray(100.0 + u_values, dims=("y", "x"))
        linewidth = xr.DataArray((200.0 + u_values).transpose(), dims=("x", "y"))
        ds = xr.Dataset(
            {
                "u": (("y", "x"), u_values),
                "v": (("y", "x"), v_values),
            },
            coords={
                "x": ("x", np.array([2.0, 1.0, 0.0])),
                "y": ("y", np.array([10.0, 0.0])),
            },
        )
        mock_result = Mock(spec=CurlyVectorPlotSet)
        mock_curly_vector.return_value = mock_result

        fig, ax = plt.subplots(figsize=(8, 6))

        curly_vector(ds, x="x", y="y", u="u", v="v", ax=ax, color=color, linewidth=linewidth)

        call_args = mock_curly_vector.call_args
        np.testing.assert_allclose(call_args.args[1], np.array([0.0, 1.0, 2.0]))
        np.testing.assert_allclose(call_args.args[2], np.array([0.0, 10.0]))
        expected = u_values[::-1, ::-1]
        np.testing.assert_allclose(np.asarray(call_args.kwargs["color"], dtype=float), 100.0 + expected)
        np.testing.assert_allclose(np.asarray(call_args.kwargs["linewidth"], dtype=float), 200.0 + expected)
        assert call_args.args[0] is ax
        assert mock_result is not None

        plt.close(fig)

    def test_extract_curly_vector_dataset_source_rejects_unmatched_2d_coord_dims(
        self,
    ):
        ds = xr.Dataset(
            {
                "u": (("y", "x"), np.ones((2, 3))),
                "v": (("y", "x"), np.ones((2, 3))),
                "lon": (("row", "col"), np.ones((2, 3))),
                "lat": (("row", "col"), np.ones((2, 3))),
            }
        )

        with pytest.raises(ValueError, match="dims"):
            _extract_curly_vector_dataset_source(ds, "lon", "lat", "u", "v")

    def test_extract_regular_grid_from_regridded_vectors_sorts_descending_axes(self):
        x_grid = np.array([[30.0, 20.0, 10.0], [30.0, 20.0, 10.0]])
        y_grid = np.array([[60.0, 60.0, 60.0], [50.0, 50.0, 50.0]])
        u_grid = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        v_grid = -u_grid
        scalar_grid = u_grid + 10.0

        x_1d, y_1d, u_out, v_out, scalar_grids = _extract_regular_grid_from_regridded_vectors(
            x_grid,
            y_grid,
            u_grid,
            v_grid,
            [scalar_grid],
        )

        np.testing.assert_allclose(x_1d, np.array([10.0, 20.0, 30.0]))
        np.testing.assert_allclose(y_1d, np.array([50.0, 60.0]))
        np.testing.assert_allclose(u_out, np.array([[6.0, 5.0, 4.0], [3.0, 2.0, 1.0]]))
        np.testing.assert_allclose(v_out, -u_out)
        np.testing.assert_allclose(scalar_grids[0], u_out + 10.0)

    def test_curly_vector_dispatch_rejects_missing_and_unsupported_arguments(self):
        with pytest.raises(TypeError, match="expects either"):
            curly_vector()

        with pytest.raises(TypeError, match="Unsupported arguments"):
            curly_vector(np.array([1.0]), np.array([2.0]), np.array([3.0]))


class TestCurlyVectorKey:
    """Focused tests for the NCL-like reference annotation."""

    @pytest.fixture
    def mock_curly_vector_set(self):
        mock_set = Mock(spec=CurlyVectorPlotSet)
        mock_set.resolution = 0.5
        mock_set.magnitude = np.array([[0.5, 1.0], [1.5, 2.0]])
        mock_set.max_magnitude = 20.0
        mock_set.ref_length_fraction = 0.12
        mock_set.arrowstyle = "->"
        mock_set.arrowsize = 1.0
        mock_set.glyph_length_axes_fraction.side_effect = lambda value: float(value) / 100.0
        return mock_set

    def test_curly_vector_legend_default_ncl_layout(self, mock_curly_vector_set):
        fig, ax = plt.subplots(figsize=(8, 6))

        legend = CurlyVectorKey(ax=ax, curly_vector_set=mock_curly_vector_set, U=10.0, units="m/s")
        fig.canvas.draw()

        assert legend in ax.artists
        assert legend.labelpos == "N"
        assert legend.text.get_text() == "10 m/s"
        assert legend.text2.get_text() == "Reference Vector"
        assert legend.patch.get_width() > 0.0
        assert legend.patch.get_height() > 0.0
        assert len(legend.arrow.get_xdata()) == 2
        assert legend.head_left.get_visible() is True
        assert legend.head_right.get_visible() is True

        plt.close(fig)

    def test_curly_vector_legend_uses_plot_glyph_length(self, mock_curly_vector_set):
        fig, ax = plt.subplots(figsize=(8, 6))

        legend = CurlyVectorKey(ax=ax, curly_vector_set=mock_curly_vector_set, U=12.0, units="m/s")

        assert legend._calculate_arrow_length() == pytest.approx(0.12)

        plt.close(fig)

    def test_short_key_matches_plot_scale_in_display_pixels(self):
        fig, ax = plt.subplots(figsize=(8, 4), dpi=100)
        try:
            ax.set(xlim=(0, 10), ylim=(0, 10))
            grid = np.arange(11.0)
            u = np.full((11, 11), 10.0)
            glyphs = curly_vector(
                ax,
                grid,
                grid,
                u,
                np.zeros_like(u),
                start_points=np.array([[5.0, 5.0]]),
                ref_magnitude=10,
                ref_length_px=4,
            )
            key = curly_vector_key(ax, glyphs, U=10)
            fig.canvas.draw()

            endpoints = key.arrow.get_transform().transform(key.arrow.get_xydata())
            assert endpoints[1, 0] - endpoints[0, 0] == pytest.approx(4)
        finally:
            plt.close(fig)

    def test_tight_png_includes_axes_external_key(self, mock_curly_vector_set):
        fig, ax = plt.subplots(figsize=(8, 4), dpi=100)
        try:
            key = curly_vector_key(
                ax,
                mock_curly_vector_set,
                U=10,
                x=1.1,
                y=0.5,
                patch_props={"facecolor": "magenta", "alpha": 1.0},
            )
            # Layout queries can precede the first draw.
            bounds = key.get_tightbbox(fig.canvas.get_renderer())
            assert bounds is not None and bounds.x0 > ax.bbox.x1
            assert bounds.x1 >= key.patch.get_window_extent().x1

            buf = io.BytesIO()
            fig.savefig(buf, format="png", bbox_inches="tight")
            buf.seek(0)
            rgb = plt.imread(buf)[..., :3]
            colored_columns = np.where(np.all(rgb == [1, 0, 1], axis=2).any(axis=0))[0]
            # Allow for the frame stroke and antialiasing on both sides.
            assert colored_columns.size >= key.patch.get_window_extent().width - 5
        finally:
            plt.close(fig)

    def test_curly_vector_legend_supports_horizontal_layout(self, mock_curly_vector_set):
        fig, ax = plt.subplots(figsize=(8, 6))

        legend = CurlyVectorKey(
            ax=ax,
            curly_vector_set=mock_curly_vector_set,
            U=8.0,
            units="m/s",
            labelpos="E",
        )
        fig.canvas.draw()

        assert legend.text.get_text() == "8 m/s\nReference Vector"
        assert legend.text2.get_visible() is False
        assert legend.patch.get_width() > legend.patch.get_height()

        plt.close(fig)

    def test_curly_vector_legend_can_hide_frame(self, mock_curly_vector_set):
        """frameon=False should suppress the annotation box."""
        fig, ax = plt.subplots(figsize=(8, 6))

        legend = CurlyVectorKey(
            ax=ax,
            curly_vector_set=mock_curly_vector_set,
            U=8.0,
            units="m/s",
            frameon=False,
        )
        fig.canvas.draw()

        assert legend.patch.get_visible() is False

        plt.close(fig)

    def test_curly_vector_legend_can_hide_description(self, mock_curly_vector_set):
        """show_description=False should suppress the default Reference Vector text."""
        fig, ax = plt.subplots(figsize=(8, 6))

        legend = CurlyVectorKey(
            ax=ax,
            curly_vector_set=mock_curly_vector_set,
            U=8.0,
            units="m/s",
            show_description=False,
        )
        fig.canvas.draw()

        assert legend.text.get_text() == "8 m/s"
        assert legend.text2.get_visible() is False
        assert legend.text2.get_text() == ""

        plt.close(fig)

    def test_curly_vector_legend_open_arrow_shaft_reaches_tip(self, mock_curly_vector_set):
        """Open key arrows should render as one connected glyph."""
        fig, ax = plt.subplots(figsize=(8, 6))

        legend = CurlyVectorKey(
            ax=ax,
            curly_vector_set=mock_curly_vector_set,
            U=8.0,
            units="m/s",
            labelpos="E",
        )
        fig.canvas.draw()

        arrow_tip = float(legend.head_left.get_xdata()[-1])
        shaft_tip = float(legend.arrow.get_xdata()[-1])
        assert shaft_tip == pytest.approx(arrow_tip)

        plt.close(fig)

    def test_curly_vector_legend_supports_explicit_xy_axes_position(self, mock_curly_vector_set):
        fig, ax = plt.subplots(figsize=(8, 6))

        legend = CurlyVectorKey(
            ax=ax,
            curly_vector_set=mock_curly_vector_set,
            U=8.0,
            x=0.8,
            y=1.05,
            labelpos="E",
        )
        fig.canvas.draw()

        assert legend._calculate_position() == pytest.approx((0.8, 1.05))
        assert legend.patch.get_x() == pytest.approx(0.8)
        assert legend.patch.get_y() == pytest.approx(1.05)

        plt.close(fig)

    def test_curly_vector_legend_explicit_label_and_description(self, mock_curly_vector_set):
        fig, ax = plt.subplots(figsize=(8, 6))

        legend = CurlyVectorKey(
            ax=ax,
            curly_vector_set=mock_curly_vector_set,
            U=5.0,
            units="m/s",
            label="20 m/s",
            description="Jet Core",
        )
        fig.canvas.draw()

        assert legend.text.get_text() == "20 m/s"
        assert legend.text2.get_text() == "Jet Core"

        plt.close(fig)

    def test_curly_vector_legend_invalid_location(self, mock_curly_vector_set):
        fig, ax = plt.subplots(figsize=(8, 6))

        with pytest.raises(ValueError):
            CurlyVectorKey(
                ax=ax,
                curly_vector_set=mock_curly_vector_set,
                U=2.0,
                units="m/s",
                loc="invalid_location",
            )

        plt.close(fig)


class TestCurlyVectorKeyInternals:
    """Focused unit tests for reference-key helper branches."""

    @pytest.fixture
    def mock_curly_vector_set(self):
        mock_set = Mock(spec=CurlyVectorPlotSet)
        mock_set.resolution = 0.5
        mock_set.magnitude = np.array([[0.5, 1.0], [1.5, 2.0]])
        mock_set.max_magnitude = 20.0
        mock_set.ref_length_fraction = 0.12
        mock_set.arrowstyle = "->"
        mock_set.arrowsize = 1.0
        mock_set.glyph_length_axes_fraction.side_effect = lambda value: float(value) / 100.0
        return mock_set

    def test_curly_vector_key_rejects_invalid_labelpos(self, mock_curly_vector_set):
        fig, ax = plt.subplots(figsize=(8, 6))

        with pytest.raises(ValueError, match="labelpos must be one of"):
            CurlyVectorKey(ax=ax, curly_vector_set=mock_curly_vector_set, U=2.0, labelpos="Q")

        plt.close(fig)

    def test_curly_vector_key_requires_x_and_y_together(self, mock_curly_vector_set):
        fig, ax = plt.subplots(figsize=(8, 6))

        with pytest.raises(ValueError, match="x and y must both be provided together"):
            CurlyVectorKey(ax=ax, curly_vector_set=mock_curly_vector_set, U=2.0, x=0.8)

        plt.close(fig)

    @pytest.mark.parametrize("bad_u", [np.nan, np.inf, -1.0, 0.0])
    def test_curly_vector_key_rejects_non_positive_or_non_finite_u(self, mock_curly_vector_set, bad_u):
        fig, ax = plt.subplots(figsize=(8, 6))

        with pytest.raises(ValueError, match="U must be a finite positive reference magnitude"):
            CurlyVectorKey(ax=ax, curly_vector_set=mock_curly_vector_set, U=bad_u)

        plt.close(fig)

    def test_curly_vector_key_rejects_unsupported_arrowstyle(self, mock_curly_vector_set):
        fig, ax = plt.subplots(figsize=(8, 6))

        with pytest.raises(ValueError, match="arrowstyle must be one of"):
            CurlyVectorKey(
                ax=ax,
                curly_vector_set=mock_curly_vector_set,
                U=4.0,
                arrow_props={"arrowstyle": "fancy"},
            )

        plt.close(fig)

    def test_curly_vector_key_center_label_hides_description(self, mock_curly_vector_set):
        fig, ax = plt.subplots(figsize=(8, 6))

        legend = CurlyVectorKey(
            ax=ax,
            curly_vector_set=mock_curly_vector_set,
            U=6.0,
            label="6 m/s",
            description="Reference Vector",
            center_label=True,
        )
        fig.canvas.draw()

        assert legend.text.get_text() == "6 m/s"
        assert legend.text2.get_visible() is False

        plt.close(fig)

    def test_calculate_head_geometry_falls_back_when_shared_helper_returns_invalid_values(
        self, mock_curly_vector_set
    ):
        fig, ax = plt.subplots(figsize=(8, 6))
        legend = CurlyVectorKey(ax=ax, curly_vector_set=mock_curly_vector_set, U=10.0)
        with patch(
            "skybornplot._artists.vector_key_artist._curly_head_axes_dimensions",
            return_value=(np.nan, np.nan),
        ):
            head_length, head_width = legend._calculate_head_geometry()

        assert 0.0 < head_length <= legend.arrow_length * 0.5
        assert head_width > 0.0

        plt.close(fig)

    @pytest.mark.parametrize("speed", [10.0, 1.0])
    def test_calculate_arrow_length_uses_ref_length_fraction_fallback(self, mock_curly_vector_set, speed):
        fig, ax = plt.subplots(figsize=(8, 6))
        mock_curly_vector_set.glyph_length_axes_fraction.side_effect = ValueError("bad")

        legend = CurlyVectorKey(ax=ax, curly_vector_set=mock_curly_vector_set, U=speed)

        assert legend._calculate_arrow_length() == pytest.approx(speed / 20.0 * 0.12)

        plt.close(fig)

    def test_calculate_arrow_length_uses_reference_speed_fallback(self, mock_curly_vector_set):
        fig, ax = plt.subplots(figsize=(8, 6))
        mock_curly_vector_set.glyph_length_axes_fraction.side_effect = TypeError("bad")
        mock_curly_vector_set.max_magnitude = None
        mock_curly_vector_set.ref_length_fraction = None

        legend = CurlyVectorKey(
            ax=ax,
            curly_vector_set=mock_curly_vector_set,
            U=4.0,
            reference_speed=2.0,
            max_arrow_length=0.08,
        )

        assert legend._calculate_arrow_length() == pytest.approx(0.16)

        plt.close(fig)

    def test_calculate_arrow_length_handles_unexpected_exception(self, mock_curly_vector_set):
        fig, ax = plt.subplots(figsize=(8, 6))
        legend = CurlyVectorKey(
            ax=ax,
            curly_vector_set=mock_curly_vector_set,
            U=4.0,
            max_arrow_length=0.08,
        )
        legend.curly_vector_set = object()
        legend.reference_speed = object()

        assert legend._calculate_arrow_length() == pytest.approx(0.048)

        plt.close(fig)

    def test_calculate_position_supports_all_corner_locations(self, mock_curly_vector_set):
        fig, ax = plt.subplots(figsize=(8, 6))
        legend = CurlyVectorKey(ax=ax, curly_vector_set=mock_curly_vector_set, U=4.0)

        legend.loc = "lower left"
        assert legend._calculate_position() == pytest.approx((legend.margin, legend.margin))

        legend.loc = "upper left"
        assert legend._calculate_position() == pytest.approx(
            (legend.margin, 1.0 - legend.height - legend.margin)
        )

        legend.loc = "upper right"
        assert legend._calculate_position() == pytest.approx(
            (1.0 - legend.width - legend.margin, 1.0 - legend.height - legend.margin)
        )

        plt.close(fig)

    def test_setup_prop_helpers_merge_user_overrides(self, mock_curly_vector_set):
        fig, ax = plt.subplots(figsize=(8, 6))
        legend = CurlyVectorKey(
            ax=ax,
            curly_vector_set=mock_curly_vector_set,
            U=4.0,
            arrow_props={
                "color": "green",
                "linewidth": 4.0,
                "alpha": 0.3,
                "facecolor": "yellow",
                "edgecolor": "red",
            },
        )

        merged = legend._setup_props({"alpha": 0.5}, {"linewidth": 1.0, "alpha": 1.0})
        assert merged == {"linewidth": 1.0, "alpha": 0.5}
        assert legend._setup_line_props()["color"] == "green"
        assert legend._setup_line_props()["linewidth"] == 4.0
        assert legend._setup_head_fill_props()["facecolor"] == "yellow"
        assert legend._setup_head_fill_props()["edgecolor"] == "red"

        plt.close(fig)

    def test_set_figure_propagates_to_child_artists(self, mock_curly_vector_set):
        fig1, ax1 = plt.subplots(figsize=(8, 6))
        legend = CurlyVectorKey(ax=ax1, curly_vector_set=mock_curly_vector_set, U=4.0)
        legend.set_figure(fig1)

        assert legend.figure is fig1
        assert legend.patch.figure is fig1
        assert legend.arrow.figure is fig1
        assert legend.text.figure is fig1

        plt.close(fig1)

    def test_draw_returns_early_when_invisible(self, mock_curly_vector_set, monkeypatch):
        fig, ax = plt.subplots(figsize=(8, 6))
        legend = CurlyVectorKey(ax=ax, curly_vector_set=mock_curly_vector_set, U=4.0)
        legend.set_visible(False)
        monkeypatch.setattr(
            legend,
            "_update_layout",
            lambda renderer: (_ for _ in ()).throw(AssertionError("should not run")),
        )

        legend.draw(fig.canvas.get_renderer())

        plt.close(fig)

    def test_curly_vector_key_rejects_missing_args_and_extra_positionals(self, mock_curly_vector_set):
        fig, ax = plt.subplots(figsize=(8, 6))

        with pytest.raises(TypeError, match="expects either"):
            curly_vector_key()

        with pytest.raises(TypeError, match="missing required curly_vector_set"):
            curly_vector_key(ax)

        with pytest.raises(TypeError, match="too many positional arguments"):
            curly_vector_key(ax, mock_curly_vector_set, 2.0, "m/s", "extra")

        plt.close(fig)


class TestCurlyVectorKeyHelper:
    """Test the curly_vector_key convenience function."""

    @pytest.fixture
    def mock_curly_vector_set(self):
        mock_set = Mock(spec=CurlyVectorPlotSet)
        mock_set.resolution = 0.5
        mock_set.magnitude = np.array([[0.5, 1.0], [1.5, 2.0]])
        mock_set.max_magnitude = 20.0
        mock_set.ref_length_fraction = 0.1
        mock_set.arrowstyle = "->"
        mock_set.arrowsize = 1.0
        mock_set.glyph_length_axes_fraction.return_value = 0.1
        return mock_set

    def test_curly_vector_key_basic(self, mock_curly_vector_set):
        fig, ax = plt.subplots(figsize=(8, 6))

        result = curly_vector_key(ax=ax, curly_vector_set=mock_curly_vector_set, U=2.0, units="m/s")

        assert isinstance(result, CurlyVectorKey)
        assert result.U == 2.0
        assert result.units == "m/s"
        assert result.loc == "lower right"
        assert result.labelpos == "N"

        plt.close(fig)

    def test_curly_vector_key_uses_current_axes_when_ax_is_omitted(self, mock_curly_vector_set):
        fig, ax = plt.subplots(figsize=(8, 6))

        result = curly_vector_key(mock_curly_vector_set, U=2.0, units="m/s")

        assert isinstance(result, CurlyVectorKey)
        assert result.ax is ax

        plt.close(fig)

    def test_curly_vector_key_accepts_positional_plotset_and_ax_keyword(self, mock_curly_vector_set):
        fig, ax = plt.subplots(figsize=(8, 6))

        result = curly_vector_key(mock_curly_vector_set, 3.0, ax=ax, labelpos="E")

        assert isinstance(result, CurlyVectorKey)
        assert result.ax is ax
        assert result.U == 3.0
        assert result.labelpos == "E"

        plt.close(fig)

    def test_curly_vector_key_kwargs_passed(self, mock_curly_vector_set):
        fig, ax = plt.subplots(figsize=(8, 6))

        result = curly_vector_key(
            ax=ax,
            curly_vector_set=mock_curly_vector_set,
            U=3.0,
            arrow_props={"color": "green", "linewidth": 3},
            margin=0.05,
            description="Reference Vector",
        )

        assert isinstance(result, CurlyVectorKey)
        assert result.arrow_props["color"] == "green"
        assert result.arrow_props["linewidth"] == 3
        assert result.margin == 0.05

        plt.close(fig)

    def test_curly_vector_key_frame_and_description_options(self, mock_curly_vector_set):
        fig, ax = plt.subplots(figsize=(8, 6))

        result = curly_vector_key(
            mock_curly_vector_set,
            U=4.0,
            ax=ax,
            frameon=False,
            show_description=False,
        )
        fig.canvas.draw()

        assert result.patch.get_visible() is False
        assert result.text.get_text() == "4 m/s"
        assert result.text2.get_visible() is False

        plt.close(fig)

    def test_curly_vector_key_accepts_explicit_xy_kwargs(self, mock_curly_vector_set):
        fig, ax = plt.subplots(figsize=(8, 6))

        result = curly_vector_key(
            mock_curly_vector_set,
            U=4.0,
            ax=ax,
            x=0.8,
            y=1.05,
            labelpos="E",
        )
        fig.canvas.draw()

        assert result.x == pytest.approx(0.8)
        assert result.y == pytest.approx(1.05)
        assert result.patch.get_x() == pytest.approx(0.8)
        assert result.patch.get_y() == pytest.approx(1.05)

        plt.close(fig)

    def test_curly_vector_key_flat_quiverkey_kwargs_and_precedence(self, mock_curly_vector_set):
        from matplotlib.font_manager import FontProperties

        fig, ax = plt.subplots(figsize=(8, 6))
        try:
            key = curly_vector_key(
                ax,
                mock_curly_vector_set,
                U=5.0,
                color="crimson",
                labelcolor="navy",
                fontproperties={"size": 13, "weight": "bold"},
                zorder=25,
                linewidth=2.8,
                alpha=0.7,
                linestyle="--",
            )
            fig.canvas.draw()

            assert key.arrow.get_color() == "crimson"
            assert key.arrow.get_linewidth() == pytest.approx(2.8)
            assert key.arrow.get_alpha() == pytest.approx(0.7)
            assert key.arrow.get_linestyle() == "--"
            assert key.text.get_color() == "navy"
            assert key.text.get_fontsize() == pytest.approx(13.0)
            assert key.text.get_fontweight() == "bold"
            assert key.get_zorder() == pytest.approx(25.0)
            assert key.patch.get_zorder() == pytest.approx(24.0)
            assert key.arrow.get_zorder() == pytest.approx(25.0)
            assert key.text.get_zorder() == pytest.approx(25.0)

            # Explicit arrow_props/text_props override flat shortcuts; zorder=None keeps default 10.
            fp = FontProperties(size=15, style="italic")
            key_override = curly_vector_key(
                ax,
                mock_curly_vector_set,
                U=5.0,
                color="crimson",
                labelcolor="navy",
                fontproperties=fp,
                zorder=None,
                linewidth=2.8,
                arrow_props={"color": "darkgreen", "linewidth": 1.2},
                text_props={"color": "purple", "fontsize": 11},
            )
            fig.canvas.draw()

            assert key_override.arrow.get_color() == "darkgreen"
            assert key_override.arrow.get_linewidth() == pytest.approx(1.2)
            assert key_override.text.get_color() == "purple"
            assert key_override.text.get_fontsize() == pytest.approx(11.0)
            assert key_override.text.get_fontstyle() == "italic"
            assert key_override.get_zorder() == pytest.approx(10.0)
            assert key_override.patch.get_zorder() == pytest.approx(9.0)
        finally:
            plt.close(fig)

    def test_curly_vector_key_labelsep_controls_gap_vertical_and_horizontal(self, mock_curly_vector_set):
        fig, ax = plt.subplots(figsize=(6, 4), dpi=100)
        try:
            key_h_tight = curly_vector_key(ax, mock_curly_vector_set, U=5.0, labelpos="E", labelsep=0.05)
            key_h_wide = curly_vector_key(ax, mock_curly_vector_set, U=5.0, labelpos="E", labelsep=0.35)
            key_v_tight = curly_vector_key(ax, mock_curly_vector_set, U=5.0, labelpos="N", labelsep=0.05)
            key_v_wide = curly_vector_key(ax, mock_curly_vector_set, U=5.0, labelpos="N", labelsep=0.35)
            fig.canvas.draw()

            gap_h_tight = float(key_h_tight.text.get_position()[0]) - float(key_h_tight.arrow.get_xdata()[1])
            gap_h_wide = float(key_h_wide.text.get_position()[0]) - float(key_h_wide.arrow.get_xdata()[1])
            assert gap_h_wide > gap_h_tight + 0.03
            assert key_v_wide.patch.get_height() > key_v_tight.patch.get_height()
        finally:
            plt.close(fig)

    @pytest.mark.parametrize("angle", [45.0, 90.0, 180.0])
    @pytest.mark.parametrize("arrowstyle", ["->", "-|>"])
    def test_curly_vector_key_angle_rotates_arrow_preserving_display_length(
        self, angle: float, arrowstyle: str
    ):
        fig, ax = plt.subplots(figsize=(8, 4), dpi=100)
        try:
            ax.set(xlim=(0, 10), ylim=(0, 10))
            grid = np.arange(11.0)
            u = np.full((11, 11), 10.0)
            glyphs = curly_vector(
                ax,
                grid,
                grid,
                u,
                np.zeros_like(u),
                start_points=np.array([[5.0, 5.0]]),
                ref_magnitude=10,
                ref_length_px=40,
                arrowstyle=arrowstyle,
            )
            key = curly_vector_key(ax, glyphs, U=10, angle=angle, arrowstyle=arrowstyle)
            fig.canvas.draw()

            if arrowstyle == "->":
                endpoints = key.arrow.get_transform().transform(key.arrow.get_xydata())
                start_disp, tip_disp = endpoints[0], endpoints[1]
            else:
                start_disp = key.arrow.get_transform().transform(key.arrow.get_xydata())[0]
                tip_disp = key.head_fill.get_transform().transform(key.head_fill.get_xy())[0]

            dx = float(tip_disp[0] - start_disp[0])
            dy = float(tip_disp[1] - start_disp[1])
            assert np.hypot(dx, dy) == pytest.approx(40.0, rel=1e-3)
            actual_deg = np.degrees(np.arctan2(dy, dx)) % 360.0
            assert actual_deg == pytest.approx(angle % 360.0, abs=1e-2)
        finally:
            plt.close(fig)

    @pytest.mark.parametrize(
        ("coordinates", "xy"),
        [
            ("axes", (0.75, 0.85)),
            ("figure", (0.50, 0.06)),
            ("data", (3.0, 7.0)),
            ("inches", (2.5, 1.2)),
        ],
    )
    def test_curly_vector_key_coordinates_modes_preserve_anchor_and_arrow_length(
        self, coordinates: str, xy: tuple[float, float]
    ):
        fig, ax = plt.subplots(figsize=(8, 4), dpi=100)
        try:
            ax.set(xlim=(0, 10), ylim=(0, 10))
            grid = np.arange(11.0)
            u = np.full((11, 11), 10.0)
            glyphs = curly_vector(
                ax,
                grid,
                grid,
                u,
                np.zeros_like(u),
                start_points=np.array([[5.0, 5.0]]),
                ref_magnitude=10,
                ref_length_px=36,
            )
            key = curly_vector_key(
                ax,
                glyphs,
                U=10,
                x=xy[0],
                y=xy[1],
                coordinates=coordinates,  # type: ignore[arg-type]
                labelpos="E",
            )
            fig.canvas.draw()

            expected_anchor_disp = key.get_transform().transform(xy)
            patch_disp = key.patch.get_transform().transform((0.0, 0.0))
            assert patch_disp[0] == pytest.approx(expected_anchor_disp[0], abs=1e-2)
            assert patch_disp[1] == pytest.approx(expected_anchor_disp[1], abs=1e-2)

            endpoints = key.arrow.get_transform().transform(key.arrow.get_xydata())
            arrow_len_disp = float(
                np.hypot(endpoints[1, 0] - endpoints[0, 0], endpoints[1, 1] - endpoints[0, 1])
            )
            assert arrow_len_disp == pytest.approx(36.0, rel=1e-3)

            renderer = fig.canvas.get_renderer()
            extent = key.get_window_extent(renderer)
            assert extent.width > 0.0 and extent.height > 0.0
        finally:
            plt.close(fig)

    def test_curly_vector_key_shared_multipanel_figure_coordinates(self):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4), dpi=100)
        try:
            fig.subplots_adjust(bottom=0.25)
            grid = np.arange(11.0)
            u = np.full((11, 11), 10.0)
            v = np.zeros_like(u)
            ax1.set(xlim=(0, 10), ylim=(0, 10))
            ax2.set(xlim=(0, 10), ylim=(0, 10))
            cv1 = curly_vector(
                ax1,
                grid,
                grid,
                u,
                v,
                start_points=np.array([[5.0, 5.0]]),
                ref_magnitude=10,
                ref_length_px=30,
            )
            curly_vector(
                ax2,
                grid,
                grid,
                u,
                v,
                start_points=np.array([[5.0, 5.0]]),
                ref_magnitude=10,
                ref_length_px=30,
            )
            key = curly_vector_key(
                ax1,
                cv1,
                U=10,
                x=0.45,
                y=0.04,
                coordinates="figure",
                labelpos="E",
                show_description=False,
            )
            fig.canvas.draw()

            assert key.get_transform() is fig.transFigure
            renderer = fig.canvas.get_renderer()
            extent = key.get_window_extent(renderer)
            # Placed below both subplots in figure coordinates
            assert extent.y1 < ax1.bbox.y0
            assert extent.x0 == pytest.approx(0.45 * fig.bbox.width, abs=2.0)

            endpoints = key.arrow.get_transform().transform(key.arrow.get_xydata())
            assert endpoints[1, 0] - endpoints[0, 0] == pytest.approx(30.0, rel=1e-3)
        finally:
            plt.close(fig)

    @pytest.mark.parametrize(
        ("bad_kwargs", "match"),
        [
            ({"coordinates": "screen"}, "coordinates must be one of"),
            ({"angle": np.nan}, "angle must be a finite number"),
            ({"labelsep": -0.1}, "labelsep must be a finite non-negative number"),
            ({"labelsep": np.inf}, "labelsep must be a finite non-negative number"),
            ({"zorder": np.nan}, "zorder must be a finite number"),
        ],
    )
    def test_curly_vector_key_rejects_invalid_quiverkey_kwargs(
        self, mock_curly_vector_set, bad_kwargs: dict[str, object], match: str
    ):
        fig, ax = plt.subplots(figsize=(6, 4))
        try:
            with pytest.raises(ValueError, match=match):
                curly_vector_key(ax, mock_curly_vector_set, U=4.0, **bad_kwargs)  # type: ignore[arg-type]
        finally:
            plt.close(fig)

    @pytest.mark.parametrize("param", ["angle", "labelsep", "zorder"])
    @pytest.mark.parametrize("bad_bool", [True, False, np.bool_(True), np.bool_(False)])
    def test_curly_vector_key_rejects_bool_for_numeric_kwargs(
        self, mock_curly_vector_set, param: str, bad_bool: object
    ):
        fig, ax = plt.subplots(figsize=(6, 4))
        try:
            with pytest.raises(TypeError, match="not bool"):
                curly_vector_key(ax, mock_curly_vector_set, U=4.0, **{param: bad_bool})  # type: ignore[arg-type]
            with pytest.raises(TypeError, match="not bool"):
                CurlyVectorKey(ax, mock_curly_vector_set, U=4.0, **{param: bad_bool})  # type: ignore[arg-type]
        finally:
            plt.close(fig)

    def test_curly_vector_key_transform_and_clip_on_kwargs(self, mock_curly_vector_set):
        fig, ax = plt.subplots(figsize=(8, 4), dpi=100)
        try:
            ax.set(xlim=(0.0, 10.0), ylim=(0.0, 10.0))

            key_axes = curly_vector_key(
                ax,
                mock_curly_vector_set,
                U=10.0,
                x=0.5,
                y=0.5,
                transform=ax.transAxes,
            )
            fig.canvas.draw()
            assert key_axes.get_transform() is ax.transAxes
            assert key_axes.arrow.get_transform() is ax.transAxes
            expected_axes = ax.transAxes.transform((0.5, 0.5))
            actual_axes = key_axes.patch.get_transform().transform((0.0, 0.0))
            assert actual_axes[0] == pytest.approx(expected_axes[0], abs=1e-2)
            assert actual_axes[1] == pytest.approx(expected_axes[1], abs=1e-2)

            key_fig = curly_vector_key(
                ax,
                mock_curly_vector_set,
                U=10.0,
                x=0.45,
                y=0.06,
                transform=fig.transFigure,
            )
            fig.canvas.draw()
            assert key_fig.get_transform() is fig.transFigure
            expected_fig = fig.transFigure.transform((0.45, 0.06))
            actual_fig = key_fig.patch.get_transform().transform((0.0, 0.0))
            assert actual_fig[0] == pytest.approx(expected_fig[0], abs=1e-2)
            assert actual_fig[1] == pytest.approx(expected_fig[1], abs=1e-2)

            key_data = curly_vector_key(
                ax,
                mock_curly_vector_set,
                U=10.0,
                x=4.0,
                y=6.0,
                transform=ax.transData,
            )
            fig.canvas.draw()
            x_before = float(key_data.patch.get_transform().transform((0.0, 0.0))[0])
            ax.set_xlim(0.0, 20.0)
            fig.canvas.draw()
            x_after = float(key_data.patch.get_transform().transform((0.0, 0.0))[0])
            expected_after = float(ax.transData.transform((4.0, 6.0))[0])
            assert x_after == pytest.approx(expected_after, abs=1e-2)
            assert x_after < x_before

            key_clipped = curly_vector_key(
                ax,
                mock_curly_vector_set,
                U=10.0,
                x=0.5,
                y=0.5,
                clip_on=True,
            )
            fig.canvas.draw()
            assert key_clipped.get_clip_on() is True
            parent_clip_box = key_clipped.get_clip_box()
            assert parent_clip_box is not None
            np.testing.assert_allclose(parent_clip_box.extents, ax.bbox.extents)
            for child in key_clipped.get_children():
                assert child.get_clip_on() is True
                child_clip_box = child.get_clip_box()
                assert child_clip_box is not None
                np.testing.assert_allclose(child_clip_box.extents, ax.bbox.extents)

            key_clipped.set_clip_on(False)
            fig.canvas.draw()
            assert key_clipped.get_clip_on() is False
            for child in key_clipped.get_children():
                assert child.get_clip_on() is False

            key_prop_overrides = curly_vector_key(
                ax,
                mock_curly_vector_set,
                U=10.0,
                x=0.2,
                y=0.2,
                arrow_props={"transform": ax.transAxes, "clip_on": True},
                patch_props={"transform": ax.transAxes, "clip_on": True},
            )
            fig.canvas.draw()
            assert key_prop_overrides.arrow.get_clip_on() is True
            assert key_prop_overrides.patch.get_clip_on() is True

            with pytest.raises(TypeError, match="transform must be"):
                curly_vector_key(
                    ax,
                    mock_curly_vector_set,
                    U=10.0,
                    transform="axes",  # type: ignore[arg-type]
                )
        finally:
            plt.close(fig)

    def test_curly_vector_key_fontproperties_fontsize_alias_and_precedence(self, mock_curly_vector_set):
        fig, ax = plt.subplots(figsize=(6, 4))
        try:
            fp_alias = {"fontsize": 11, "weight": "bold"}
            key_alias = curly_vector_key(
                ax,
                mock_curly_vector_set,
                U=5.0,
                fontproperties=fp_alias,
            )
            fig.canvas.draw()
            assert fp_alias == {"fontsize": 11, "weight": "bold"}
            assert key_alias.text.get_fontsize() == pytest.approx(11.0)
            assert key_alias.text.get_fontweight() == "bold"

            fp_both = {"size": 14, "fontsize": 11}
            key_both = curly_vector_key(
                ax,
                mock_curly_vector_set,
                U=5.0,
                fontproperties=fp_both,
            )
            fig.canvas.draw()
            assert fp_both == {"size": 14, "fontsize": 11}
            assert key_both.text.get_fontsize() == pytest.approx(14.0)

            fp_none_size = {"size": None, "fontsize": 12}
            key_none_size = curly_vector_key(
                ax,
                mock_curly_vector_set,
                U=5.0,
                fontproperties=fp_none_size,
            )
            fig.canvas.draw()
            assert fp_none_size == {"size": None, "fontsize": 12}
            assert key_none_size.text.get_fontsize() == pytest.approx(12.0)

            key_text_override = curly_vector_key(
                ax,
                mock_curly_vector_set,
                U=5.0,
                fontproperties={"weight": "bold"},
                text_props={"fontsize": 15},
            )
            fig.canvas.draw()
            assert key_text_override.text.get_fontsize() == pytest.approx(15.0)
            assert key_text_override.text.get_fontweight() == "bold"
        finally:
            plt.close(fig)

    def test_curly_vector_key_legacy_positional_init_signature(self, mock_curly_vector_set):
        fig, ax = plt.subplots(figsize=(6, 4))
        try:
            key = CurlyVectorKey(
                ax,
                mock_curly_vector_set,
                10.0,
                "m/s",
                None,
                None,
                0.15,
                0.10,
                "lower right",
                0.5,
                0.5,
                "E",
            )
            fig.canvas.draw()
            assert key.labelpos == "E"
            assert key.coordinates == "axes"
            assert key.x == pytest.approx(0.5)
            assert key.y == pytest.approx(0.5)
            assert key.U == pytest.approx(10.0)

            key_full = CurlyVectorKey(
                ax,
                mock_curly_vector_set,
                8.0,
                "m/s",
                "8 m/s",
                None,
                0.16,
                0.11,
                "upper left",
                None,
                None,
                "S",
                0.09,
                {"color": "navy"},
                {"facecolor": "ivory"},
                {"fontsize": 9},
                0.015,
                0.025,
                3.0,
                True,
                False,
                False,
            )
            fig.canvas.draw()
            assert key_full.labelpos == "S"
            assert key_full.max_arrow_length == pytest.approx(0.09)
            assert key_full.frameon is False
            assert key_full.show_description is False
            assert key_full.coordinates == "axes"

            with pytest.raises(TypeError):
                CurlyVectorKey(
                    ax,
                    mock_curly_vector_set,
                    8.0,
                    "m/s",
                    None,
                    None,
                    0.15,
                    0.10,
                    "lower right",
                    None,
                    None,
                    "N",
                    0.08,
                    None,
                    None,
                    None,
                    0.012,
                    0.02,
                    2.0,
                    None,
                    True,
                    True,
                    "figure",  # type: ignore[misc]
                )
        finally:
            plt.close(fig)


class TestDatasetCurlyVectorIntegration:
    """Integration tests for dataset curly-vector plotting."""

    @pytest.fixture
    def wind_data(self):
        """Create realistic wind data for integration testing."""
        # Create coordinate arrays
        lon = np.linspace(-10, 10, 20)
        lat = np.linspace(-5, 5, 15)

        # Create 2D grid
        LON, LAT = np.meshgrid(lon, lat)

        # Create realistic wind pattern (westerly jet with some curvature)
        u = 10 * (1 - (LAT / 5) ** 2) * np.exp(-0.1 * LON**2)  # Westerly component
        v = 2 * np.sin(LON * np.pi / 10) * np.exp(-0.1 * LAT**2)  # Meridional component

        # Add some noise
        np.random.seed(42)
        u += np.random.normal(0, 0.5, u.shape)
        v += np.random.normal(0, 0.3, v.shape)

        # Create xarray Dataset
        ds = xr.Dataset(
            {
                "u": (["lat", "lon"], u),
                "v": (["lat", "lon"], v),
            },
            coords={"lon": (["lon"], lon), "lat": (["lat"], lat)},
        )

        return ds

    def test_curly_vector_with_legend_integration(self, wind_data):
        """Test full integration of dataset curly vectors with the key."""
        fig, ax = plt.subplots(figsize=(10, 8))

        # Create dataset curly-vector plot
        quiver_set = curly_vector(
            wind_data,
            x="lon",
            y="lat",
            u="u",
            v="v",
            ax=ax,
            density=1.5,
            color="blue",
            linewidth=1.5,
            arrowsize=1.2,
        )

        # Add legend
        legend = curly_vector_key(
            ax=ax,
            curly_vector_set=quiver_set,
            U=10.0,
            units="m/s",
            loc="upper right",
        )

        # Verify everything was created properly
        assert isinstance(quiver_set, CurlyVectorPlotSet)
        assert isinstance(legend, CurlyVectorKey)

        assert len(ax.collections) > 0  # Should have LineCollection
        assert legend in ax.artists

        # Set some basic plot properties
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        ax.set_title("Dataset Curly Vector Plot with Key")
        ax.grid(True, alpha=0.3)

        plt.close(fig)

    def test_multiple_legends_different_positions(self, wind_data):
        """Test multiple legends in different positions."""
        fig, ax = plt.subplots(figsize=(12, 8))

        # Create dataset curly-vector plot
        quiver_set = curly_vector(wind_data, x="lon", y="lat", u="u", v="v", ax=ax, density=1)

        # Add multiple legends
        positions = ["lower left", "lower right", "upper left"]
        speeds = [5.0, 10.0, 15.0]

        legends = []
        for pos, speed in zip(positions, speeds):
            legend = curly_vector_key(
                ax=ax,
                curly_vector_set=quiver_set,
                U=speed,
                units="m/s",
                loc=pos,
                width=0.15,
                height=0.10,
            )
            legends.append(legend)

        # All legends should be created
        assert len(legends) == 3
        for legend in legends:
            assert isinstance(legend, CurlyVectorKey)

        plt.close(fig)


class TestDatasetCurlyVectorErrorHandling:
    """Test error handling in dataset curly-vector plotting."""

    def test_curly_vector_with_invalid_data(self):
        """Test curly_vector with invalid data shapes."""
        u_data = np.random.randn(10, 15)

        x = np.linspace(-10, 10, 15)
        y = np.linspace(-5, 5, 10)

        # Test with missing variables should raise error
        ds = xr.Dataset(
            {"u": (["y", "x"], u_data)},
            coords={"x": x, "y": y},  # Missing v variable
        )

        fig, ax = plt.subplots()

        # Should handle gracefully or raise appropriate error
        with pytest.raises((ValueError, KeyError)):
            curly_vector(ds, x="x", y="y", u="u", v="v", ax=ax)

        plt.close(fig)

    def test_legend_with_invalid_location(self):
        """Test legend creation with invalid location."""
        fig, ax = plt.subplots()
        mock_set = Mock(spec=CurlyVectorPlotSet)
        mock_set.resolution = 0.5
        mock_set.magnitude = np.array([[1.0, 2.0]])

        # Should raise error for invalid location
        with pytest.raises(ValueError):
            CurlyVectorKey(
                ax=ax,
                curly_vector_set=mock_set,
                U=2.0,
                units="m/s",
                loc="invalid_location",
            )

        plt.close(fig)


class TestCurlyVectorOpenHeadGeometry:
    """Verify closed open-arrow tip geometry and display-space accuracy."""

    def test_curly_vector_open_head_is_single_closed_polyline(self):
        fig, ax = plt.subplots(figsize=(3, 3), dpi=600)
        try:
            x = np.linspace(-2.0, 2.0, 9)
            y = np.linspace(-2.0, 2.0, 9)
            angle = np.deg2rad(151.35)
            u = np.full((9, 9), np.cos(angle))
            v = np.full((9, 9), np.sin(angle))

            ax.set_xlim(-2.0, 2.0)
            ax.set_ylim(-2.0, 2.0)
            ax.set_axis_off()

            result = curly_vector(
                ax,
                x,
                y,
                u,
                v,
                start_points=np.array([[0.0, 0.0]]),
                integration_direction="forward",
                arrowstyle="->",
                color="black",
                linewidth=2.0,
                arrowsize=2.0,
            )

            segments = result.lines.get_segments()
            assert len(segments) == 2
            shaft = np.asarray(segments[0], dtype=float)
            head = np.asarray(segments[1], dtype=float)
            assert head.shape == (3, 2)
            np.testing.assert_allclose(head[1], shaft[-1], rtol=0.0, atol=1e-12)
            assert result.lines.get_capstyle() == "butt"
            assert result.lines.get_joinstyle() == "round"

            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=600, facecolor="white")
            buf.seek(0)
            img = plt.imread(buf)

            tip_disp = ax.transData.transform(head[1])
            col = int(round(tip_disp[0]))
            row = int(round(img.shape[0] - tip_disp[1]))
            assert 1 <= row < img.shape[0] - 1
            assert 1 <= col < img.shape[1] - 1
            assert float(img[row, col, :3].mean()) < 0.25
            patch_lum = img[row - 1 : row + 2, col - 1 : col + 2, :3].mean(axis=-1)
            assert int(np.sum(patch_lum < 0.25)) >= 4
        finally:
            plt.close(fig)

    def test_curly_vector_open_head_accuracy_matches_reference(self):
        native_builder = partial(
            vector_module._native_helpers._call_native_build_open_arrow_segments,
            vector_module._build_open_arrow_segments_native,
        )
        display_curves = [
            np.array([[10.0, 20.0], [35.0, 28.0], [52.0, 44.0]], dtype=float),
            np.array([[120.0, 90.0], [95.0, 102.0], [74.0, 108.0]], dtype=float),
        ]
        head_lengths = np.array([8.4, 6.2], dtype=float)
        head_widths = np.array([5.2, 4.0], dtype=float)

        for transform in (
            Affine2D().scale(2.5, 2.5).translate(10.0, 15.0),
            Affine2D().scale(12.0, -0.35).translate(40.0, 480.0),
        ):
            data_polylines, sources = _build_open_arrow_segments_batch(
                transform=transform,
                display_curves=display_curves,
                head_lengths_px=head_lengths,
                head_widths_px=head_widths,
                build_open_arrow_segments_batch_fn=native_builder,
            )
            assert data_polylines.shape == (2, 3, 2)
            np.testing.assert_array_equal(sources, np.array([0, 1], dtype=int))
            disp_polylines = transform.transform(data_polylines.reshape(-1, 2)).reshape(-1, 3, 2)
            for idx, (curve, hlen, hwid) in enumerate(
                zip(display_curves, head_lengths, head_widths, strict=True)
            ):
                ref = open_arrow_geometry_reference(curve, hlen, hwid)
                assert ref is not None
                expected = np.vstack([ref["left_display"], ref["tip_display"], ref["right_display"]])
                assert float(np.max(np.abs(disp_polylines[idx] - expected))) < 1e-11

        cases = [
            ("uniform", (6, 4), (-10.0, 10.0), (-5.0, 5.0), False),
            ("cross_section", (8, 3), (-60.0, 60.0), (1000.0, 100.0), True),
        ]
        for _, figsize, xlim, ylim, invert_y in cases:
            fig_open, ax_open = plt.subplots(figsize=figsize, dpi=100)
            fig_fill, ax_fill = plt.subplots(figsize=figsize, dpi=100)
            try:
                for ax in (ax_open, ax_fill):
                    ax.set_xlim(*xlim)
                    ax.set_ylim(min(ylim), max(ylim))
                    if invert_y:
                        ax.invert_yaxis()

                x = np.linspace(xlim[0], xlim[1], 13)
                y = np.linspace(min(ylim), max(ylim), 11)
                xx, _ = np.meshgrid(x, y, indexing="xy")
                theta = 0.08 * (xx - xlim[0])
                u = 5.0 * np.cos(theta)
                v = 5.0 * np.sin(theta)

                res_open = curly_vector(
                    ax_open,
                    x,
                    y,
                    u,
                    v,
                    density=0.7,
                    integration_direction="forward",
                    arrowstyle="->",
                )
                res_fill = curly_vector(
                    ax_fill,
                    x,
                    y,
                    u,
                    v,
                    density=0.7,
                    integration_direction="forward",
                    arrowstyle="-|>",
                )

                open_segs = res_open.lines.get_segments()
                fill_segs = res_fill.lines.get_segments()
                assert len(open_segs) == 2 * len(fill_segs)
                assert len(fill_segs) > 0

                arrow_min_edge_px = max(ax_open.bbox.width * 0.003, 1.2)
                arrow_max_edge_px = max(ax_open.bbox.width * 0.012, arrow_min_edge_px)
                head_len_px, head_wid_px = _resolve_open_arrow_size(
                    _ncl_arrow_edge_size_px(
                        5.0,
                        max_mag=5.0,
                        min_edge_px=arrow_min_edge_px,
                        max_edge_px=arrow_max_edge_px,
                    )
                )

                for idx, fill_shaft in enumerate(fill_segs):
                    open_shaft = np.asarray(open_segs[2 * idx], dtype=float)
                    open_head = np.asarray(open_segs[2 * idx + 1], dtype=float)
                    np.testing.assert_allclose(
                        open_shaft,
                        np.asarray(fill_shaft, dtype=float),
                        rtol=0.0,
                        atol=1e-12,
                    )
                    assert open_head.shape == (3, 2)
                    shaft_disp = ax_open.transData.transform(open_shaft)
                    head_disp = ax_open.transData.transform(open_head)
                    ref = open_arrow_geometry_reference(shaft_disp, head_len_px, head_wid_px)
                    assert ref is not None
                    expected = np.vstack([ref["left_display"], ref["tip_display"], ref["right_display"]])
                    assert float(np.max(np.abs(head_disp - expected))) < 1e-11
            finally:
                plt.close(fig_open)
                plt.close(fig_fill)


class TestVectorAdapterAndKeyBugRegressions:
    """Regression tests for vector grid preparation, Cartopy adapters, and key layout."""

    def test_curvilinear_unwrap_is_continuous_in_2d_and_skips_projected_meters(self):
        """Continuous 2D unwrap on degree grids, no-op on projected meters, single unwrap."""
        from skybornplot._adapters import grid_prepare as gp

        slanted_lon = np.array(
            [
                [178.0, 179.5, -179.0, -176.0],
                [-179.5, -177.0, -174.0, -171.0],
            ]
        )
        slanted_lat = np.array(
            [
                [10.0, 10.0, 10.0, 10.0],
                [15.0, 15.0, 15.0, 15.0],
            ]
        )
        unwrapped = gp._unwrap_curvilinear_longitudes(slanted_lon)
        np.testing.assert_allclose(
            unwrapped,
            np.array(
                [
                    [178.0, 179.5, 181.0, 184.0],
                    [180.5, 183.0, 186.0, 189.0],
                ]
            ),
        )
        lon1d, lat1d = _build_curvilinear_target_grid(slanted_lon, slanted_lat, (5, 3))
        assert lon1d[0] == pytest.approx(178.0)
        assert lon1d[-1] == pytest.approx(189.0)
        assert lon1d[-1] - lon1d[0] < 20.0
        assert lat1d[0] == pytest.approx(10.0)
        assert lat1d[-1] == pytest.approx(15.0)

        # NaN in column 0 should still keep row 1 continuously aligned with row 0
        slanted_nan = slanted_lon.copy()
        slanted_nan[1, 0] = np.nan
        unwrapped_nan = gp._unwrap_curvilinear_longitudes(slanted_nan)
        assert np.isnan(unwrapped_nan[1, 0])
        np.testing.assert_allclose(unwrapped_nan[1, 1:], np.array([183.0, 186.0, 189.0]))

        # Projected curvilinear coordinates in meters must NOT be corrupted mod 360
        proj_x = np.array(
            [
                [0.0, 10000.0, 20000.0],
                [500.0, 10500.0, 20500.0],
            ]
        )
        proj_y = np.array(
            [
                [0.0, 0.0, 0.0],
                [10000.0, 10000.0, 10000.0],
            ]
        )
        np.testing.assert_allclose(gp._unwrap_curvilinear_longitudes(proj_x), proj_x)
        px1d, py1d = _build_curvilinear_target_grid(proj_x, proj_y, (4, 3))
        assert px1d[0] == pytest.approx(0.0)
        assert px1d[-1] == pytest.approx(20500.0)
        assert py1d[0] == pytest.approx(0.0)
        assert py1d[-1] == pytest.approx(10000.0)

        # _regrid_curvilinear_vectors must only unwrap once (no double unwrap)
        unwrap_calls = []
        orig_unwrap = gp._unwrap_curvilinear_longitudes

        def _spy_unwrap(arr):
            unwrap_calls.append(np.shape(arr))
            return orig_unwrap(arr)

        with (
            patch.object(gp, "_unwrap_curvilinear_longitudes", side_effect=_spy_unwrap),
            patch.object(
                gp,
                "_rcm2rgrid_fields",
                return_value=[np.ones((3, 5)), np.ones((3, 5))],
            ),
        ):
            gp._regrid_curvilinear_vectors(
                slanted_lon,
                slanted_lat,
                np.ones_like(slanted_lon),
                np.ones_like(slanted_lon),
                target_shape=(5, 3),
            )
        assert len(unwrap_calls) == 1

    def test_curly_vector_regrid_shape_transforms_start_points_into_projection(self):
        """start_points in src_crs are transformed into ax.projection when regrid_shape is set."""
        ccrs = pytest.importorskip("cartopy.crs")

        lon = np.linspace(60.0, 150.0, 19)
        lat = np.linspace(0.0, 60.0, 13)
        u = np.full((13, 19), 5.0)
        v = np.full((13, 19), 2.0)

        fig = plt.figure(figsize=(6, 4), dpi=100)
        try:
            ax = plt.axes(projection=ccrs.Robinson())
            ax.set_extent([70.0, 140.0, 10.0, 55.0], crs=ccrs.PlateCarree())
            cv_arr = curly_vector(
                ax,
                lon,
                lat,
                u,
                v,
                transform=ccrs.PlateCarree(),
                regrid_shape=15,
                start_points=[[100.0, 30.0]],
            )
            assert len(cv_arr.lines.get_segments()) >= 2
            expected_xy = ax.projection.transform_point(100.0, 30.0, ccrs.PlateCarree())
            np.testing.assert_allclose(cv_arr.start_points[0], expected_xy)
        finally:
            plt.close(fig)

        ds = xr.Dataset(
            {"u": (["lat", "lon"], u), "v": (["lat", "lon"], v)},
            coords={"lon": lon, "lat": lat},
        )
        fig2 = plt.figure(figsize=(6, 4), dpi=100)
        try:
            ax2 = plt.axes(projection=ccrs.Robinson())
            ax2.set_extent([70.0, 140.0, 10.0, 55.0], crs=ccrs.PlateCarree())
            cv_ds = curly_vector(
                ds,
                x="lon",
                y="lat",
                u="u",
                v="v",
                ax=ax2,
                transform=ccrs.PlateCarree(),
                regrid_shape=15,
                start_points=[[100.0, 30.0]],
            )
            assert len(cv_ds.lines.get_segments()) >= 2
        finally:
            plt.close(fig2)

    def test_curly_vector_key_get_window_extent_tight_bbox_and_text_cache(self):
        """CurlyVectorKey reports real window extent and caches _measure_text."""
        from matplotlib.text import Text as MplText

        x = np.linspace(0.0, 10.0, 8)
        y = np.linspace(0.0, 8.0, 6)
        u = np.ones((6, 8)) * 4.0
        v = np.zeros_like(u)

        for frameon in (True, False):
            fig, ax = plt.subplots(figsize=(5, 4), dpi=100)
            try:
                cv = curly_vector(ax, x, y, u, v)
                key = curly_vector_key(ax, cv, U=4.0, x=0.75, y=1.08, labelpos="E", frameon=frameon)
                renderer = fig.canvas.get_renderer()
                ext = key.get_window_extent(renderer)
                assert ext.width > 0.0 and ext.height > 0.0
                assert ext.y1 > ax.bbox.y1

                tight = key.get_tightbbox(renderer)
                assert tight is not None
                assert tight.y1 > ax.bbox.y1

                buf = io.BytesIO()
                fig.savefig(buf, format="png", bbox_inches="tight")
                assert buf.tell() > 0
            finally:
                plt.close(fig)

        # Verify _measure_text caching across repeated draws and invalidation on prop changes
        fig2, ax2 = plt.subplots(figsize=(5, 4), dpi=100)
        try:
            cv2 = curly_vector(ax2, x, y, u, v)
            key2 = curly_vector_key(ax2, cv2, U=4.0)
            renderer2 = fig2.canvas.get_renderer()

            with patch("skybornplot._artists.vector_key_artist.Text", wraps=MplText) as spy_text:
                key2.get_window_extent(renderer2)
                after_extent = spy_text.call_count
                key2.draw(renderer2)
                key2.draw(renderer2)
                after_draws = spy_text.call_count
                assert after_extent == 2
                assert after_draws == after_extent

                key2.text_props["fontsize"] = 14
                key2.draw(renderer2)
                assert spy_text.call_count > after_draws

            key2.set_visible(False)
            assert key2.get_window_extent(renderer2).width <= 0.0
        finally:
            plt.close(fig2)

    def test_curly_vector_regrid_shape_rejects_geodetic_and_stacks_interpolator(self):
        """Geodetic CRS raises clear ValueError; regridding uses one stacked interpolator."""
        ccrs = pytest.importorskip("cartopy.crs")
        from scipy.interpolate import RegularGridInterpolator as RealRGI
        from skybornplot._adapters import cartopy_vector as cv_adapter

        lon = np.linspace(0.0, 350.0, 12)
        lat = np.linspace(-60.0, 60.0, 6)
        u = np.ones((6, 12)) * 3.0
        v = np.ones((6, 12)) * -1.0
        scalar = np.arange(72.0).reshape(6, 12)

        fig = plt.figure(figsize=(5, 4), dpi=100)
        try:
            ax = plt.axes(projection=ccrs.Robinson())
            with pytest.raises(ValueError, match="regrid_shape requires a Cartopy Projection"):
                curly_vector(ax, lon, lat, u, v, transform=ccrs.Geodetic(), regrid_shape=10)
        finally:
            plt.close(fig)

        rgi_shapes = []

        def _spy_rgi(*args, **kwargs):
            rgi_shapes.append(np.shape(args[1]))
            return RealRGI(*args, **kwargs)

        with patch("scipy.interpolate.RegularGridInterpolator", side_effect=_spy_rgi):
            cv_adapter._regrid_cartopy_vectors(
                ccrs.PlateCarree(),
                ccrs.Robinson(),
                (6, 4),
                lon,
                lat,
                u,
                v,
                scalar,
            )
        assert rgi_shapes == [(6, 13, 3)]

        rgi_shapes.clear()
        with patch("scipy.interpolate.RegularGridInterpolator", side_effect=_spy_rgi):
            res_non_uniform = vector_module._regrid_non_uniform_vectors_to_uniform(
                np.array([0.0, 1.0, 4.0]),
                np.array([10.0, 30.0]),
                np.ones((2, 3)) * 2.0,
                np.ones((2, 3)) * -1.0,
                np.arange(6.0).reshape(2, 3),
            )
        assert rgi_shapes == [(2, 3, 3)]
        assert res_non_uniform[2].flags.c_contiguous
        assert res_non_uniform[3].flags.c_contiguous

    def test_vector_and_dataset_adapter_have_no_eager_xarray_import(self):
        """vector.py and dataset_vector.py do not eagerly import xarray at module scope."""
        import ast
        from pathlib import Path

        from skybornplot._adapters import dataset_vector as dv_mod

        for mod in (vector_module, dv_mod):
            source = Path(mod.__file__).read_text(encoding="utf-8")
            tree = ast.parse(source)
            for node in tree.body:
                if (
                    isinstance(node, ast.If)
                    and isinstance(node.test, ast.Name)
                    and node.test.id == "TYPE_CHECKING"
                ):
                    continue
                for child in ast.walk(node):
                    if isinstance(child, ast.Import):
                        assert all(alias.name != "xarray" for alias in child.names), (
                            f"Eager xarray import found in {mod.__file__}"
                        )
                    elif isinstance(child, ast.ImportFrom):
                        assert child.module != "xarray", f"Eager xarray import found in {mod.__file__}"

    def test_curly_vector_log_y_arrowheads_attach_to_shafts(self):
        """Log-y curly_vector shafts and arrowhead tips must stay aligned (<1e-6 px)."""
        lat = np.linspace(-60.0, 60.0, 25)
        pres = np.array([1000.0, 700.0, 500.0, 200.0, 50.0, 20.0, 10.0])
        lat2d, pres2d = np.meshgrid(lat, pres)
        u = np.cos(np.deg2rad(lat2d * 2.0)) * 5.0
        v = np.zeros_like(u)

        for style in ("->", "-|>"):
            fig, ax = plt.subplots(figsize=(6, 4), dpi=100)
            try:
                ax.set_yscale("log")
                ax.invert_yaxis()
                cv = curly_vector(
                    ax,
                    lat,
                    pres,
                    u,
                    v,
                    c=lat2d if style == "->" else None,
                    color_along_curve=(style == "->"),
                    allow_non_uniform_grid=True,
                    arrowstyle=style,
                )
                fig.canvas.draw()
                segs = cv.lines.get_segments()
                if style == "->":
                    shafts = [ax.transData.transform(np.asarray(s, dtype=float)) for s in segs if len(s) != 3]
                    tips = [
                        ax.transData.transform(np.asarray(s, dtype=float))[1] for s in segs if len(s) == 3
                    ]
                else:
                    shafts = [ax.transData.transform(np.asarray(s, dtype=float)) for s in segs]
                    tips = [
                        ax.transData.transform(np.asarray(p.vertices[:1], dtype=float))[0]
                        for p in cv.arrows[0].get_paths()
                    ]
                assert len(shafts) > 0
                assert len(tips) > 0
                max_gap = max(
                    min(float(np.hypot(*(tip - shaft[j]))) for j in range(len(shaft)))
                    for tip in tips
                    for shaft in [min(shafts, key=lambda s: float(np.hypot(*(tip - s[-1]))))]
                )
                assert max_gap < 1e-6, f"Detached curly_vector tip: {max_gap:.6g} px"
            finally:
                plt.close(fig)

    def test_masked_array_helpers_preserve_masks_without_fill_value_leak(self):
        from skybornplot._adapters.dataset_vector import _prepare_dataset_style_field
        from skybornplot._core.native import _as_f64, _native_field_array
        from skybornplot._shared.coords import _coerce_matching_plot_field

        mask = np.array([[False, True], [False, False]])
        f64_raw = np.array([[1.0, 1e20], [3.0, 4.0]], dtype=np.float64)
        f64_ma = np.ma.masked_array(f64_raw, mask=mask, fill_value=1e20)
        i64_raw = np.array([[1, 999999], [3, 4]], dtype=np.int64)
        i64_ma = np.ma.masked_array(i64_raw, mask=mask, fill_value=999999)

        coerced, is_field = _coerce_matching_plot_field(f64_ma, (2, 2))
        assert is_field is True
        assert np.isnan(coerced[0, 1])
        assert coerced[0, 0] == pytest.approx(1.0)

        maybe = _maybe_as_scalar_field(i64_ma, (2, 2))
        assert maybe is not None
        assert np.isnan(maybe[0, 1])
        assert maybe[1, 1] == pytest.approx(4.0)

        ds_field = _prepare_dataset_style_field(
            f64_ma,
            isel=None,
            expected_shape=(2, 2),
            vector_dims=("y", "x"),
            x_descending=False,
            y_descending=False,
            role="color",
        )
        assert np.isnan(ds_field[0, 1])

        for fn in (_as_f64, _native_field_array):
            out_f = fn(f64_ma)
            out_i = fn(i64_ma)
            assert np.isnan(out_f[0, 1])
            assert np.isnan(out_i[0, 1])
            assert out_i.dtype == np.float64

    def test_regional_geographic_wrap_and_curvilinear_plate_carree_unwrap(self):
        ccrs = pytest.importorskip("cartopy.crs")
        from skybornplot._adapters.curly_vector_entry import (
            _prepare_curly_vector_dataset_inputs_impl,
        )

        # 1. Regional [230..320] geographic query wrapping
        x_reg = np.linspace(230.0, 320.0, 10)
        wrapped = _wrap_periodic_grid_queries(
            np.array([-130.0, -85.0, -40.0, 50.0]), x_reg, is_geographic=True
        )
        np.testing.assert_allclose(wrapped[:3], np.array([230.0, 275.0, 320.0]))
        assert wrapped[3] > 320.0

        # 2. PlateCarree transform passes unwrap_longitudes=True to curvilinear regridder
        captured_kwargs = {}

        def _fake_curv(x, y, u, v, *scalars, **kwargs):
            captured_kwargs.update(kwargs)
            return (
                np.array([170.0, 180.0, 190.0]),
                np.array([10.0, 20.0]),
                np.ones((2, 3)),
                np.ones((2, 3)),
            )

        fig = plt.figure(figsize=(4, 3))
        ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
        try:
            _prepare_curly_vector_dataset_inputs_impl(
                ax=ax,
                x=np.array([[170.0, 175.0, -179.0], [170.5, 175.5, -178.5]]),
                y=np.array([[10.0, 10.2, 10.4], [20.0, 20.2, 20.4]]),
                u=np.ones((2, 3)),
                v=np.ones((2, 3)),
                transform=ccrs.PlateCarree(),
                regrid_shape=None,
                curvilinear_regrid_shape=(3, 2),
                target_extent=None,
                color=None,
                linewidth=None,
                density=1.0,
                regrid_curvilinear_vectors_fn=_fake_curv,
            )
            assert captured_kwargs.get("unwrap_longitudes") is True
        finally:
            plt.close(fig)

    def test_curly_vector_mercator_cos_lat_and_polar_axes_and_live_head_sync(self):
        ccrs = pytest.importorskip("cartopy.crs")
        import matplotlib.colors as mcolors

        # 1. Mercator curly_vector direct & regrid_shape=20 conformal ~45 deg NE at 60N
        lon = np.linspace(-30.0, 30.0, 25)
        lat = np.linspace(45.0, 75.0, 19)
        u = np.full((len(lat), len(lon)), 10.0)
        v = np.full((len(lat), len(lon)), 10.0)
        for regrid in (None, 20):
            fig_m = plt.figure(figsize=(5, 5), dpi=100)
            ax_m = fig_m.add_subplot(1, 1, 1, projection=ccrs.Mercator())
            ax_m.set_extent([-25.0, 25.0, 50.0, 70.0], crs=ccrs.PlateCarree())
            try:
                cv = curly_vector(
                    ax_m,
                    lon,
                    lat,
                    u,
                    v,
                    transform=ccrs.PlateCarree(),
                    regrid_shape=regrid,
                    start_points=np.array([[0.0, 60.0]]),
                    anchor="tail",
                    ref_length=0.15,
                    arrowstyle="-|>",
                )
                fig_m.canvas.draw()
                shaft = ax_m.transData.transform(cv.lines.get_segments()[0])
                delta = shaft[-1] - shaft[0]
                angle = float(np.degrees(np.arctan2(delta[1], delta[0])))
                assert angle == pytest.approx(45.0, abs=3.0)
            finally:
                plt.close(fig_m)

        # 3. Matplotlib PolarAxes unwraps branch-cut shafts and arrowheads
        theta = np.linspace(0.0, 2.0 * np.pi, 37)
        r = np.linspace(0.5, 4.0, 9)
        fig_p, ax_p = plt.subplots(figsize=(5, 5), dpi=100, subplot_kw={"projection": "polar"})
        try:
            cv_p = curly_vector(
                ax_p,
                theta,
                r,
                np.ones((len(r), len(theta))),
                np.zeros((len(r), len(theta))),
                cyclic=True,
                arrowstyle="-|>",
            )
            fig_p.canvas.draw()
            for seg in cv_p.lines.get_segments():
                arr = np.asarray(seg, dtype=float)
                assert np.all(np.abs(np.diff(arr[:, 0])) < np.pi)
            for path in cv_p.arrows[0].get_paths():
                verts = np.asarray(path.vertices, dtype=float)
                assert float(np.ptp(verts[:, 0])) < np.pi
        finally:
            plt.close(fig_p)

        # 4. Unscaled norm + live set_cmap/set_clim sync on curly_vector filled heads
        x = np.linspace(0.0, 10.0, 11)
        y = np.linspace(0.0, 10.0, 11)
        xx, _ = np.meshgrid(x, y, indexing="xy")
        fig_c, ax_c = plt.subplots(figsize=(5, 4), dpi=100)
        try:
            cv_c = curly_vector(
                ax_c,
                x,
                y,
                np.full((11, 11), 3.0),
                np.full((11, 11), 1.0),
                color=1.0 + xx,
                cmap="viridis",
                norm=mcolors.Normalize(),
                arrowstyle="-|>",
            )
            fig_c.canvas.draw()
            fc0 = np.asarray(cv_c.arrows[0].get_facecolor(), dtype=float).copy()
            cv_c.lines.set_cmap("magma")
            fc1 = np.asarray(cv_c.arrows[0].get_facecolor(), dtype=float).copy()
            assert not np.allclose(fc0, fc1)
        finally:
            plt.close(fig_c)

    def test_curly_vector_keyword_dispatch_dataarray_dims_validation_minpos_all_nan(
        self,
    ):
        lon = xr.DataArray(np.linspace(0.0, 10.0, 11), dims=("lon",))
        lat = xr.DataArray(np.linspace(0.0, 10.0, 9), dims=("lat",))
        u_t = xr.DataArray(np.full((11, 9), 3.0), dims=("lon", "lat"))
        v_t = xr.DataArray(np.full((11, 9), 1.0), dims=("lon", "lat"))
        ds = xr.Dataset({"u": u_t, "v": v_t}, coords={"lon": lon, "lat": lat})

        fig, (ax1, ax2, ax3, ax4) = plt.subplots(1, 4, figsize=(14, 4), dpi=100)
        try:
            cv1 = curly_vector(ax=ax1, x=lon, y=lat, u=u_t, v=v_t)
            cv2 = curly_vector(ds=ds, x="lon", y="lat", u="u", v="v", ax=ax2)
            assert len(cv1.lines.get_segments()) > 0
            assert len(cv2.lines.get_segments()) > 0

            # Validation rejects Inf/NaN/<=0/bool density and arrowsize with ValueError
            for bad in (
                {"density": np.inf},
                {"density": np.nan},
                {"density": 0.0},
                {"density": True},
                {"arrowsize": None},
                {"arrowsize": np.nan},
                {"arrowsize": np.inf},
                {"arrowsize": -1.0},
            ):
                with pytest.raises(ValueError):
                    curly_vector(
                        ax3,
                        np.linspace(0.0, 4.0, 5),
                        np.linspace(0.0, 4.0, 5),
                        np.ones((5, 5)),
                        np.zeros((5, 5)),
                        **bad,
                    )

            # Log-scale minpos when y[0] == 0.0
            y_pos0 = np.array([0.0, 50.0, 100.0, 150.0, 200.0])
            curly_vector(
                ax3,
                np.linspace(0.0, 4.0, 5),
                y_pos0,
                np.ones((5, 5)),
                np.zeros((5, 5)),
            )
            assert ax3.dataLim.minposy == pytest.approx(50.0)

            # All-NaN preserves cmap/clim and supports colorbar
            cv_nan = curly_vector(
                ax4,
                np.linspace(0.0, 4.0, 5),
                np.linspace(0.0, 4.0, 5),
                np.full((5, 5), np.nan),
                np.full((5, 5), np.nan),
                cmap="plasma",
                vmin=0.0,
                vmax=5.0,
            )
            assert cv_nan.lines.get_cmap().name == "plasma"
            assert cv_nan.lines.get_clim() == pytest.approx((0.0, 5.0))
            assert fig.colorbar(cv_nan.lines, ax=ax4) is not None
        finally:
            plt.close(fig)

    @patch("skybornplot.vector._regrid_cartopy_vectors")
    @patch("skybornplot.vector._array_curly_vector")
    def test_curly_vector_wrappers_forward_regridded_flag(self, mock_array_cv, mock_regrid_cv):
        mock_array_cv.return_value = Mock(spec=CurlyVectorPlotSet)
        x_grid, y_grid = np.meshgrid(np.linspace(-2.0, 2.0, 4), np.linspace(-1.0, 1.0, 3))
        u_grid = np.ones_like(x_grid)
        v_grid = np.zeros_like(y_grid)
        mock_regrid_cv.return_value = (x_grid, y_grid, u_grid, v_grid)

        class DummyCRS:
            def _as_mpl_transform(self, target_ax):
                return Mock()

        x = np.linspace(0.0, 3.0, 4)
        y = np.linspace(0.0, 2.0, 3)
        u = np.ones((3, 4))
        v = np.zeros((3, 4))
        ds = xr.Dataset(
            {"u": (["y", "x"], u), "v": (["y", "x"], v)},
            coords={"x": x, "y": y},
        )

        fig, ax = plt.subplots(figsize=(5, 4))
        ax.projection = Mock()
        try:
            curly_vector(ax, x, y, u, v, transform=DummyCRS())
            assert mock_array_cv.call_args.kwargs["regridded"] is False

            curly_vector(ax, x, y, u, v, transform=DummyCRS(), regrid_shape=(4, 3))
            assert mock_array_cv.call_args.kwargs["regridded"] is True

            curly_vector(
                ds,
                x="x",
                y="y",
                u="u",
                v="v",
                ax=ax,
                transform=DummyCRS(),
                regrid_shape=(4, 3),
            )
            assert mock_array_cv.call_args.kwargs["regridded"] is True
        finally:
            plt.close(fig)

    def test_geoaxes_missing_transform_warning_guardrail(self):
        import warnings

        ccrs = pytest.importorskip("cartopy.crs")

        lon = np.linspace(-30.0, 30.0, 7)
        lat = np.linspace(10.0, 50.0, 5)
        u = np.ones((lat.size, lon.size), dtype=float)
        v = np.zeros_like(u)

        lon_da = xr.DataArray(
            lon, dims=("lon",), attrs={"units": "degrees_east", "standard_name": "longitude"}
        )
        lat_da = xr.DataArray(
            lat, dims=("lat",), attrs={"units": "degrees_north", "standard_name": "latitude"}
        )
        ds_geo = xr.Dataset(
            {"u": (("lat", "lon"), u), "v": (("lat", "lon"), v)},
            coords={"lon": lon_da, "lat": lat_da},
        )

        # Projected meter coordinates (both large values and small values with CF projected metadata)
        xm = np.linspace(-2.0e6, 2.0e6, 7)
        ym = np.linspace(-1.0e6, 1.0e6, 5)
        xm_small_cf = xr.DataArray(
            np.linspace(-50.0, 50.0, 7),
            dims=("x",),
            attrs={"standard_name": "projection_x_coordinate", "units": "m"},
        )
        ym_small_cf = xr.DataArray(
            np.linspace(-40.0, 40.0, 5),
            dims=("y",),
            attrs={"standard_name": "projection_y_coordinate", "units": "m"},
        )

        fig = plt.figure(figsize=(8, 4))
        ax_proj = fig.add_subplot(1, 2, 1, projection=ccrs.Robinson())
        ax_geo = fig.add_subplot(1, 2, 2, projection=ccrs.PlateCarree())
        try:
            # 1. Degree-range numpy arrays on projected GeoAxes without transform -> warns
            with pytest.warns(UserWarning) as rec:
                curly_vector(ax_proj, lon, lat, u, v, density=0.5)
            msg = str(rec[0].message)
            assert "curly_vector()" in msg
            assert "Robinson" in msg
            assert "transform=ccrs.PlateCarree()" in msg
            assert "transform=ax.projection" in msg

            # 2. CF geographic Dataset on projected GeoAxes without transform -> warns
            with pytest.warns(UserWarning, match=r"curly_vector\(\).*Robinson"):
                curly_vector(ds_geo, u="u", v="v", ax=ax_proj, density=0.5)

            # 3. Silent cases: PlateCarree axes, explicit transforms, projected meters, CF projected, regrid_shape
            with warnings.catch_warnings(record=True) as silent_rec:
                warnings.simplefilter("always", UserWarning)
                curly_vector(ax_geo, lon, lat, u, v, density=0.5)
                curly_vector(ax_proj, lon, lat, u, v, transform=ccrs.PlateCarree(), density=0.5)
                curly_vector(ax_proj, lon, lat, u, v, transform=ax_proj.projection, density=0.5)
                curly_vector(ax_proj, xm, ym, u, v, density=0.5)
                curly_vector(ax_proj, xm_small_cf, ym_small_cf, u, v, density=0.5)
                curly_vector(
                    ax_proj,
                    lon,
                    lat,
                    u,
                    v,
                    transform=ccrs.PlateCarree(),
                    regrid_shape=(6, 5),
                    density=0.5,
                )
            user_warns = [w for w in silent_rec if issubclass(w.category, UserWarning)]
            assert not user_warns, [str(w.message) for w in user_warns]
        finally:
            plt.close(fig)
