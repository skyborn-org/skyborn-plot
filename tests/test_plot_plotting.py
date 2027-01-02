"""
Tests for skybornplot.plotting module.

This module tests the plotting functionality in skybornplot.plotting,
including matplotlib integration and image comparison tests.
"""

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.image import AxesImage
from matplotlib.patches import PathPatch

from skybornplot import plotting as plotting_module
from skybornplot.plotting import (
    add_centered_axes,
    add_equal_axes,
    createFigure,
    gradient_fill_between,
)


class TestCreateFigure:
    """Test the createFigure function."""

    def test_createFigure_basic(self):
        """Test basic createFigure functionality."""
        fig = createFigure()

        # Check default parameters
        assert fig.get_figwidth() == 12
        assert fig.get_figheight() == 8
        assert fig.dpi == 300

        plt.close(fig)

    def test_createFigure_custom_figsize(self):
        """Test createFigure with custom figsize."""
        fig = createFigure(figsize=(8, 6))

        assert fig.get_figwidth() == 8
        assert fig.get_figheight() == 6
        assert fig.dpi == 300

        plt.close(fig)

    def test_createFigure_custom_dpi(self):
        """Test createFigure with custom DPI."""
        fig = createFigure(dpi=150)

        assert fig.get_figwidth() == 12
        assert fig.get_figheight() == 8
        assert fig.dpi == 150

        plt.close(fig)

    def test_createFigure_with_subplotAdj(self):
        """Test createFigure with subplot adjustments."""
        subplot_params = {
            "left": 0.1,
            "right": 0.9,
            "top": 0.9,
            "bottom": 0.1,
            "hspace": 0.2,
            "wspace": 0.2,
        }

        fig = createFigure(subplotAdj=subplot_params)

        # Check that figure was created successfully
        assert fig.get_figwidth() == 12
        assert fig.get_figheight() == 8

        plt.close(fig)

    def test_createFigure_kwargs(self):
        """Test createFigure with additional keyword arguments."""
        fig = createFigure(facecolor="lightblue", edgecolor="red")

        # Check that figure was created successfully
        assert fig.get_figwidth() == 12
        assert fig.get_figheight() == 8

        plt.close(fig)

    def test_createFigure_all_parameters(self):
        """Test createFigure with all parameters specified."""
        subplot_params = {"left": 0.2, "right": 0.8}

        fig = createFigure(
            figsize=(10, 5),
            dpi=200,
            subplotAdj=subplot_params,
            facecolor="white",
            edgecolor="black",
        )

        assert fig.get_figwidth() == 10
        assert fig.get_figheight() == 5
        assert fig.dpi == 200

        plt.close(fig)


class TestAddEqualAxes:
    """Test the add_equal_axes function."""

    @pytest.mark.mpl_image_compare(remove_text=True, tolerance=20)
    def test_add_equal_axes_right(self):
        """Test adding axes to the right."""
        fig, ax = plt.subplots(figsize=(8, 6))

        # Create some sample data
        x = np.linspace(0, 10, 100)
        y = np.sin(x)
        ax.plot(x, y, "b-", linewidth=2)
        ax.set_xlabel("X axis")
        ax.set_ylabel("Y axis")
        ax.set_title("Main Plot")
        ax.grid(True, alpha=0.3)

        # Add new axes to the right
        ax_new = add_equal_axes(ax, loc="right", pad=0.05, width=0.1)

        # Add content to new axes
        ax_new.plot(y, x, "r-", linewidth=2)
        ax_new.set_xlabel("Y values")
        ax_new.set_ylabel("X values")
        ax_new.grid(True, alpha=0.3)

        return fig

    @pytest.mark.mpl_image_compare(remove_text=True, tolerance=20)
    def test_add_equal_axes_left(self):
        """Test adding axes to the left."""
        fig, ax = plt.subplots(figsize=(8, 6))

        # Create some sample data
        x = np.linspace(0, 2 * np.pi, 100)
        y = np.cos(x)
        ax.plot(x, y, "g-", linewidth=2)
        ax.set_xlabel("X axis")
        ax.set_ylabel("Cosine values")
        ax.set_title("Main Plot")
        ax.grid(True, alpha=0.3)

        # Add new axes to the left
        ax_new = add_equal_axes(ax, loc="left", pad=0.05, width=0.15)

        # Add histogram to new axes
        ax_new.hist(y, bins=20, orientation="horizontal", alpha=0.7, color="orange")
        ax_new.set_xlabel("Frequency")
        ax_new.set_ylabel("Cosine values")

        return fig

    @pytest.mark.mpl_image_compare(remove_text=True, tolerance=20)
    def test_add_equal_axes_top(self):
        """Test adding axes to the top."""
        fig, ax = plt.subplots(figsize=(8, 6))

        # Create 2D data
        x = np.linspace(-2, 2, 50)
        y = np.linspace(-2, 2, 50)
        X, Y = np.meshgrid(x, y)
        Z = np.exp(-(X**2 + Y**2))

        # Main contour plot
        ax.contourf(X, Y, Z, levels=20, cmap="viridis")
        ax.set_xlabel("X coordinate")
        ax.set_ylabel("Y coordinate")
        ax.set_title("2D Gaussian")

        # Add colorbar-like axes at top
        ax_new = add_equal_axes(ax, loc="top", pad=0.05, width=0.05)

        # Show mean values along x-axis
        mean_z = np.mean(Z, axis=0)
        ax_new.plot(x, mean_z, "k-", linewidth=2)
        ax_new.set_xlabel("X coordinate")
        ax_new.set_ylabel("Mean Z")
        ax_new.grid(True, alpha=0.3)

        return fig

    @pytest.mark.mpl_image_compare(remove_text=True, tolerance=20)
    def test_add_equal_axes_bottom(self):
        """Test adding axes to the bottom."""
        fig, ax = plt.subplots(figsize=(8, 6))

        # Create scatter plot
        np.random.seed(42)
        x = np.random.randn(200)
        y = 2 * x + np.random.randn(200) * 0.5

        ax.scatter(x, y, alpha=0.6, c="blue", s=30)
        ax.set_xlabel("X values")
        ax.set_ylabel("Y values")
        ax.set_title("Scatter Plot with Correlation")
        ax.grid(True, alpha=0.3)

        # Add marginal histogram at bottom
        ax_new = add_equal_axes(ax, loc="bottom", pad=0.05, width=0.1)

        ax_new.hist(x, bins=30, alpha=0.7, color="red", edgecolor="black")
        ax_new.set_xlabel("X values")
        ax_new.set_ylabel("Frequency")
        ax_new.grid(True, alpha=0.3)

        return fig

    @pytest.mark.mpl_image_compare(remove_text=True, tolerance=20)
    def test_add_equal_axes_multiple(self):
        """Test adding multiple axes around a central plot."""
        fig, ax = plt.subplots(figsize=(10, 8))

        # Central heatmap
        np.random.seed(123)
        data = np.random.randn(20, 20)
        ax.imshow(data, cmap="RdBu_r", aspect="equal")
        ax.set_title("Central Heatmap")
        ax.set_xlabel("X index")
        ax.set_ylabel("Y index")

        # Add axes on all sides
        ax_right = add_equal_axes(ax, loc="right", pad=0.02, width=0.08)
        ax_top = add_equal_axes(ax, loc="top", pad=0.02, width=0.08)

        # Right: row means
        row_means = np.mean(data, axis=1)
        ax_right.plot(row_means, np.arange(len(row_means)), "k-", linewidth=2)
        ax_right.set_xlabel("Row mean")
        ax_right.set_ylim(ax.get_ylim())
        ax_right.grid(True, alpha=0.3)

        # Top: column means
        col_means = np.mean(data, axis=0)
        ax_top.plot(np.arange(len(col_means)), col_means, "k-", linewidth=2)
        ax_top.set_ylabel("Col mean")
        ax_top.set_xlim(ax.get_xlim())
        ax_top.grid(True, alpha=0.3)

        return fig

    def test_add_equal_axes_array_input(self):
        """Test add_equal_axes with array of axes as input."""
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))

        # Plot on both axes
        x = np.linspace(0, 10, 100)
        axes[0].plot(x, np.sin(x))
        axes[1].plot(x, np.cos(x))

        # Add axes to the right of both subplots
        ax_new = add_equal_axes(axes, loc="right", pad=0.05, width=0.1)

        # Check that new axes was created
        assert ax_new is not None
        assert hasattr(ax_new, "plot")  # Should be a valid axes object

        plt.close(fig)

    def test_add_equal_axes_invalid_location(self):
        """Test add_equal_axes with invalid location parameter."""
        fig, ax = plt.subplots()

        with pytest.raises(ValueError):
            add_equal_axes(ax, loc="invalid_location", pad=0.05, width=0.1)

        plt.close(fig)

    def test_add_equal_axes_parameters(self):
        """Test add_equal_axes parameter validation."""
        fig, ax = plt.subplots()

        # Test with various parameter values
        ax_new1 = add_equal_axes(ax, loc="right", pad=0.1, width=0.2)
        ax_new2 = add_equal_axes(ax, loc="left", pad=0.01, width=0.05)

        # Check that axes were created successfully
        assert ax_new1 is not None
        assert ax_new2 is not None

        plt.close(fig)

    def test_add_equal_axes_validates_non_empty_axes_and_shared_figure(self):
        fig1, ax1 = plt.subplots()
        fig2, ax2 = plt.subplots()

        with pytest.raises(ValueError, match="at least one"):
            add_equal_axes([], loc="right", pad=0.05, width=0.1)
        with pytest.raises(ValueError, match="at least one"):
            add_equal_axes(np.array([], dtype=object), loc="right", pad=0.05, width=0.1)
        with pytest.raises(TypeError, match="Axes"):
            add_equal_axes(object(), loc="right", pad=0.05, width=0.1)
        with pytest.raises(TypeError, match="Axes"):
            add_equal_axes([ax1, object()], loc="right", pad=0.05, width=0.1)
        with pytest.raises(ValueError, match="same figure"):
            add_equal_axes([ax1, ax2], loc="right", pad=0.05, width=0.1)

        plt.close(fig1)
        plt.close(fig2)

    @pytest.mark.parametrize(
        "bad_pad", [-0.01, float("nan"), float("inf"), float("-inf"), True, np.bool_(False)]
    )
    def test_add_equal_axes_rejects_invalid_pad(self, bad_pad):
        fig, ax = plt.subplots()
        with pytest.raises(ValueError, match="pad"):
            add_equal_axes(ax, loc="right", pad=bad_pad, width=0.05)
        plt.close(fig)

    @pytest.mark.parametrize(
        "bad_width", [0.0, -0.05, float("nan"), float("inf"), float("-inf"), True, np.bool_(True)]
    )
    def test_add_equal_axes_rejects_invalid_width(self, bad_width):
        fig, ax = plt.subplots()
        with pytest.raises(ValueError, match="width"):
            add_equal_axes(ax, loc="right", pad=0.02, width=bad_width)
        plt.close(fig)

    def test_add_equal_axes_rejects_detached_axes(self):
        fig, ax = plt.subplots()
        ax.remove()
        with pytest.raises(ValueError, match="figure"):
            add_equal_axes(ax, loc="right", pad=0.02, width=0.05)
        plt.close(fig)

    def test_add_equal_axes_tracks_equal_aspect_after_draw_and_resize(self):
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.imshow(np.arange(16).reshape(4, 4), aspect="equal")
        cax_right = add_equal_axes(ax, loc="right", pad=0.02, width=0.03)
        cax_bottom = add_equal_axes(ax, loc="bottom", pad=0.03, width=0.04)

        for size in ((8, 4), (10, 4), (4, 10)):
            fig.set_size_inches(*size)
            fig.canvas.draw()
            parent = ax.get_position(original=False)
            right = cax_right.get_position(original=False)
            bottom = cax_bottom.get_position(original=False)

            assert right.x0 == pytest.approx(parent.x1 + 0.02, abs=1e-6)
            assert right.width == pytest.approx(0.03, abs=1e-6)
            assert right.y0 == pytest.approx(parent.y0, abs=1e-6)
            assert right.y1 == pytest.approx(parent.y1, abs=1e-6)

            assert bottom.x0 == pytest.approx(parent.x0, abs=1e-6)
            assert bottom.x1 == pytest.approx(parent.x1, abs=1e-6)
            assert bottom.y1 == pytest.approx(parent.y0 - 0.03, abs=1e-6)
            assert bottom.height == pytest.approx(0.04, abs=1e-6)

        plt.close(fig)

    def test_add_equal_axes_tracks_cartopy_geoaxes_and_allows_override(self):
        ccrs = pytest.importorskip("cartopy.crs")
        fig, ax = plt.subplots(figsize=(8, 4), subplot_kw={"projection": ccrs.PlateCarree()})
        ax.set_extent([70, 140, 15, 55], crs=ccrs.PlateCarree())
        im = ax.imshow(np.arange(9).reshape(3, 3), extent=[70, 140, 15, 55], transform=ccrs.PlateCarree())
        cax = add_equal_axes(ax, loc="right", pad=0.02, width=0.03)
        fig.colorbar(im, cax=cax)

        for size, extent in (
            ((8, 4), [70, 140, 15, 55]),
            ((4, 8), [70, 140, 15, 55]),
            ((9, 4), [80, 120, 10, 50]),
        ):
            ax.set_extent(extent, crs=ccrs.PlateCarree())
            fig.set_size_inches(*size)
            fig.canvas.draw()
            parent = ax.get_position(original=False)
            pos = cax.get_position(original=False)
            assert pos.x0 == pytest.approx(parent.x1 + 0.02, abs=1e-6)
            assert pos.width == pytest.approx(0.03, abs=1e-6)
            assert pos.y0 == pytest.approx(parent.y0, abs=1e-6)
            assert pos.y1 == pytest.approx(parent.y1, abs=1e-6)

        # Explicit user set_position override must stick across subsequent draws.
        cax.set_position([0.9, 0.2, 0.04, 0.5])
        fig.canvas.draw()
        overridden = cax.get_position(original=False)
        assert overridden.bounds == pytest.approx((0.9, 0.2, 0.04, 0.5), abs=1e-6)
        plt.close(fig)


class TestAddCenteredAxes:
    """Test shared axes centered across two panels."""

    def test_add_centered_axes_bottom_with_custom_length(self):
        fig, axes = plt.subplots(1, 2, figsize=(8, 3))
        axes[0].set_position([0.1, 0.2, 0.3, 0.6])
        axes[1].set_position([0.55, 0.2, 0.3, 0.6])

        cax = add_centered_axes(axes[0], axes[1], loc="bottom", pad=0.04, width=0.03, length=0.5)
        position = cax.get_position()

        assert position.x0 == pytest.approx(0.225)
        assert position.x1 == pytest.approx(0.725)
        assert position.y0 == pytest.approx(0.13)
        assert position.y1 == pytest.approx(0.16)
        plt.close(fig)

    def test_add_centered_axes_top_and_right_use_full_span(self):
        fig, axes = plt.subplots(1, 2, figsize=(8, 3))
        axes[0].set_position([0.1, 0.2, 0.3, 0.4])
        axes[1].set_position([0.55, 0.3, 0.3, 0.2])

        top = add_centered_axes(axes[0], axes[1], loc="top")
        right = add_centered_axes(axes[0], axes[1], loc="right")

        top_position = top.get_position()
        right_position = right.get_position()
        assert top_position.x0 == pytest.approx(0.1)
        assert top_position.x1 == pytest.approx(0.85)
        assert right_position.y0 == pytest.approx(0.2)
        assert right_position.y1 == pytest.approx(0.6)
        plt.close(fig)

    def test_add_centered_axes_left(self):
        fig, axes = plt.subplots(1, 2, figsize=(8, 3))
        axes[0].set_position([0.2, 0.2, 0.25, 0.6])
        axes[1].set_position([0.55, 0.3, 0.25, 0.4])

        cax = add_centered_axes(axes[0], axes[1], loc="left", pad=0.04, width=0.03, length=0.4)
        position = cax.get_position()

        assert position.x0 == pytest.approx(0.13)
        assert position.x1 == pytest.approx(0.16)
        assert position.y0 == pytest.approx(0.3)
        assert position.y1 == pytest.approx(0.7)
        plt.close(fig)

    def test_add_centered_axes_validates_inputs(self):
        fig, ax = plt.subplots()
        other_fig, other_ax = plt.subplots()

        with pytest.raises(TypeError, match="Axes"):
            add_centered_axes(ax, object())
        with pytest.raises(ValueError, match="same figure"):
            add_centered_axes(ax, other_ax)
        with pytest.raises(ValueError, match="loc"):
            add_centered_axes(ax, ax, loc="middle")
        for bad_pad in (-0.1, float("nan"), float("inf"), float("-inf"), True, np.bool_(False)):
            with pytest.raises(ValueError, match="pad"):
                add_centered_axes(ax, ax, pad=bad_pad)
        for bad_width in (0, -0.02, float("nan"), float("inf"), float("-inf"), True, np.bool_(True)):
            with pytest.raises(ValueError, match="width"):
                add_centered_axes(ax, ax, width=bad_width)
        for bad_length in (0, -0.5, float("nan"), float("inf"), float("-inf"), True, np.bool_(True)):
            with pytest.raises(ValueError, match="length"):
                add_centered_axes(ax, ax, length=bad_length)

        ax.remove()
        with pytest.raises(ValueError, match="figure"):
            add_centered_axes(ax, ax)

        plt.close(fig)
        plt.close(other_fig)

    def test_add_centered_axes_can_be_used_as_colorbar_cax(self):
        fig, axes = plt.subplots(1, 2, figsize=(8, 3))
        data = np.arange(9).reshape(3, 3)
        image = axes[0].imshow(data)
        axes[1].imshow(data)
        cax = add_centered_axes(axes[0], axes[1], loc="bottom", pad=0.05, width=0.04, length=0.5)

        colorbar = fig.colorbar(image, cax=cax, orientation="horizontal")

        assert colorbar.ax is cax
        plt.close(fig)

    def test_add_centered_axes_tracks_equal_aspect_and_geoaxes_across_resize(self):
        ccrs = pytest.importorskip("cartopy.crs")
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), subplot_kw={"projection": ccrs.PlateCarree()})
        for ax in axes:
            ax.set_extent([70, 140, 15, 55], crs=ccrs.PlateCarree())
        cax_full = add_centered_axes(axes[0], axes[1], loc="bottom", pad=0.04, width=0.03)
        cax_fixed = add_centered_axes(axes[0], axes[1], loc="top", pad=0.04, width=0.03, length=0.4)

        for size in ((10, 4), (6, 6), (12, 3)):
            fig.set_size_inches(*size)
            fig.canvas.draw()
            p0 = axes[0].get_position(original=False)
            p1 = axes[1].get_position(original=False)
            union_x0 = min(p0.x0, p1.x0)
            union_x1 = max(p0.x1, p1.x1)
            union_y0 = min(p0.y0, p1.y0)
            union_y1 = max(p0.y1, p1.y1)
            center_x = 0.5 * (union_x0 + union_x1)

            full_pos = cax_full.get_position(original=False)
            assert full_pos.x0 == pytest.approx(union_x0, abs=1e-6)
            assert full_pos.x1 == pytest.approx(union_x1, abs=1e-6)
            assert full_pos.y1 == pytest.approx(union_y0 - 0.04, abs=1e-6)
            assert full_pos.height == pytest.approx(0.03, abs=1e-6)

            fixed_pos = cax_fixed.get_position(original=False)
            assert fixed_pos.x0 == pytest.approx(center_x - 0.2, abs=1e-6)
            assert fixed_pos.x1 == pytest.approx(center_x + 0.2, abs=1e-6)
            assert fixed_pos.y0 == pytest.approx(union_y1 + 0.04, abs=1e-6)
            assert fixed_pos.height == pytest.approx(0.03, abs=1e-6)

        cax_full.set_position([0.2, 0.05, 0.6, 0.03])
        fig.canvas.draw()
        assert cax_full.get_position(original=False).bounds == pytest.approx((0.2, 0.05, 0.6, 0.03), abs=1e-6)
        plt.close(fig)


class TestGradientFillBetween:
    """Test smooth gradient filling between curves."""

    def test_gradient_fill_between_object_x_falls_back_to_float(self):
        fig, ax = plt.subplots(figsize=(4, 3))
        x = np.array([0.0, 1.0, 2.0], dtype=object)

        result = gradient_fill_between(ax, x, [0.0, 1.0, 0.0], [2.0, 3.0, 2.0], resolution=8)

        assert result.images[0].get_extent()[:2] == [0.0, 2.0]
        plt.close(fig)

    def test_gradient_fill_between_edge_modes(self):
        fig, ax = plt.subplots(figsize=(4, 3))
        x = np.array([0.0, 1.0, 2.0])
        y1 = np.array([0.0, 2.0, 0.0])
        y2 = np.array([3.0, 1.0, 3.0])

        y1_result = gradient_fill_between(ax, x, y1, y2, edge_mode="y1", resolution=8)
        y2_result = gradient_fill_between(ax, x, y1, y2, edge_mode="y2", resolution=8)

        assert y1_result.images[0].get_array().shape == (8, 8)
        assert y2_result.images[0].get_array().shape == (8, 8)
        plt.close(fig)

    def test_gradient_fill_between_basic(self):
        fig, ax = plt.subplots(figsize=(4, 3), dpi=100)
        x = np.linspace(0, 10, 20)
        y1 = 1 + 0.2 * np.sin(x)
        y2 = 4 + 0.3 * np.cos(x)

        result = gradient_fill_between(
            ax,
            x,
            y1,
            y2,
            cmap="YlOrBr",
            resolution=(32, 24),
            zorder=2,
        )

        assert len(result.images) == 1
        assert len(result.clip_paths) == 1
        assert isinstance(result.images[0], AxesImage)
        assert isinstance(result.clip_paths[0], PathPatch)
        assert result.images[0].get_zorder() == 2
        assert result.images[0].get_array().shape == (24, 32)

        plt.close(fig)

    def test_gradient_fill_between_is_relative_to_curves(self):
        fig, ax = plt.subplots(figsize=(4, 3), dpi=100)
        x = np.array([0.0, 1.0, 2.0])
        y1 = np.array([0.0, 10.0, 20.0])
        y2 = y1 + 10.0

        result = gradient_fill_between(
            ax,
            x,
            y1,
            y2,
            resolution=(3, 31),
            interpolation="nearest",
        )
        values = np.asarray(result.images[0].get_array())

        assert values[5, 0] == pytest.approx(0.5)
        assert values[15, 1] == pytest.approx(0.5)
        assert values[25, 2] == pytest.approx(0.5)

        plt.close(fig)

    def test_gradient_fill_between_datetime_x(self):
        fig, ax = plt.subplots(figsize=(4, 3), dpi=100)
        x = np.array(["2000-01-01", "2001-01-01", "2002-01-01"], dtype="datetime64[D]")
        y1 = np.array([0.0, 1.0, 0.0])
        y2 = np.array([2.0, 3.0, 2.0])

        result = gradient_fill_between(ax, x, y1, y2, resolution=16)

        xmin, xmax, ymin, ymax = result.images[0].get_extent()
        assert xmax > xmin
        assert ymin == pytest.approx(0.0)
        assert ymax == pytest.approx(3.0)

        plt.close(fig)

    def test_gradient_fill_between_splits_nan_runs(self):
        fig, ax = plt.subplots(figsize=(4, 3), dpi=100)
        x = np.arange(6.0)
        y1 = np.array([0.0, 0.2, np.nan, 0.5, 0.6, 0.8])
        y2 = y1 + 2.0

        result = gradient_fill_between(ax, x, y1, y2, resolution=12)

        assert len(result.images) == 2
        assert len(result.clip_paths) == 2

        plt.close(fig)

    def test_gradient_fill_between_auto_resolution(self):
        fig, ax = plt.subplots(figsize=(2, 1.5), dpi=80)
        x = np.linspace(0, 1, 5)
        result = gradient_fill_between(ax, x, x, x + 1)

        ny, nx = result.images[0].get_array().shape
        assert nx >= 128
        assert ny >= 128

        plt.close(fig)

    def test_gradient_fill_between_remove(self):
        fig, ax = plt.subplots(figsize=(4, 3), dpi=100)
        x = np.linspace(0, 1, 5)
        result = gradient_fill_between(ax, x, x, x + 1, resolution=8)

        result.remove()

        assert result.images[0] not in ax.images
        assert result.clip_paths[0] not in ax.patches

        plt.close(fig)

    def test_gradient_fill_between_remove_ignores_already_removed_artists(self):
        fig, ax = plt.subplots(figsize=(4, 3))
        result = gradient_fill_between(ax, np.linspace(0, 1, 5), np.linspace(0, 1, 5), np.linspace(1, 2, 5))

        class AlreadyRemoved:
            def remove(self):
                raise ValueError("artist is already removed")

        result.images = [AlreadyRemoved()]
        result.clip_paths = []
        result.remove()
        plt.close(fig)

    def test_gradient_fill_between_validation(self):
        fig, ax = plt.subplots()

        with pytest.raises(TypeError, match="Axes"):
            gradient_fill_between(object(), [0, 1], [0, 1])
        with pytest.raises(ValueError, match="x and y1"):
            gradient_fill_between(ax, [0, 1], [0, 1, 2])
        with pytest.raises(ValueError, match="edge_mode"):
            gradient_fill_between(ax, [0, 1], [0, 1], [1, 2], edge_mode="bad")
        with pytest.raises(ValueError, match="at least two finite"):
            gradient_fill_between(ax, [0, 1], [np.nan, 1], [1, 2])
        with pytest.raises(ValueError, match="resolution"):
            gradient_fill_between(ax, [0, 1], [0, 1], [1, 2], resolution=1)
        with pytest.raises(ValueError, match="resolution"):
            gradient_fill_between(ax, [0, 1], [0, 1], [1, 2], resolution=(1,))
        with pytest.raises(ValueError, match="at least 2"):
            gradient_fill_between(ax, [0, 1], [0, 1], [1, 2], resolution=(1, 2))
        with pytest.raises(ValueError, match="non-zero"):
            gradient_fill_between(ax, [1, 1], [0, 1], [1, 2], resolution=8)
        plt.close(fig)

    def test_gradient_fill_between_empty_valid_runs(self):
        valid = np.array([False, False])
        assert list(plotting_module._iter_valid_runs(valid)) == []

    def test_gradient_fill_between_defensive_y2_shape_check(self, monkeypatch):
        fig, ax = plt.subplots()

        def wrong_shape_broadcast(array, shape):
            return np.array([0.0])

        monkeypatch.setattr(plotting_module.np, "broadcast_to", wrong_shape_broadcast)
        with pytest.raises(ValueError, match="y2 must be scalar"):
            gradient_fill_between(ax, [0, 1], [0, 1], [1, 2])

        plt.close(fig)

    def test_gradient_fill_between_preserves_limits_inversion_and_existing_plots(self):
        # Multiple NaN-separated runs must preserve full xlim/ylim spanning all runs.
        fig, ax = plt.subplots(figsize=(4, 3))
        x = np.linspace(0.0, 10.0, 21)
        y1 = np.where((x > 3.5) & (x < 6.5), np.nan, 1.0 + 0.1 * x)
        y2 = y1 + 2.0
        result = gradient_fill_between(ax, x, y1, y2, resolution=12)
        assert len(result.images) == 2
        assert ax.get_xlim()[0] <= 0.0 and ax.get_xlim()[1] >= 10.0
        assert ax.get_ylim()[0] <= 1.0 and ax.get_ylim()[1] >= 4.0
        plt.close(fig)

        # Fresh inverted y-axis and x-axis must stay inverted.
        fig, ax = plt.subplots(figsize=(4, 3))
        ax.invert_yaxis()
        ax.invert_xaxis()
        gradient_fill_between(
            ax,
            [0.0, 5.0, 10.0],
            [100.0, 200.0, 300.0],
            [700.0, 800.0, 900.0],
            resolution=10,
        )
        assert ax.yaxis_inverted()
        assert ax.xaxis_inverted()
        assert ax.get_ylim()[0] >= 900.0 and ax.get_ylim()[1] <= 100.0
        plt.close(fig)

        # Manual limits, pre-existing plot range, and equal aspect must be preserved.
        fig, ax = plt.subplots(figsize=(4, 3))
        ax.plot([-5.0, 20.0], [-10.0, 30.0])
        ax.set_aspect("equal")
        gradient_fill_between(ax, [2.0, 5.0], [0.0, 1.0], [3.0, 4.0], resolution=8)
        assert ax.get_xlim()[0] <= -5.0 and ax.get_xlim()[1] >= 20.0
        assert ax.get_ylim()[0] <= -10.0 and ax.get_ylim()[1] >= 30.0
        assert ax.get_aspect() == 1.0
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(4, 3))
        ax.set_xlim(1.0, 9.0)
        ax.set_ylim(1000.0, 100.0)
        gradient_fill_between(ax, [0.0, 10.0], [200.0, 300.0], [700.0, 800.0], resolution=8)
        assert ax.get_xlim() == pytest.approx((1.0, 9.0))
        assert ax.get_ylim() == pytest.approx((1000.0, 100.0))
        assert ax.yaxis_inverted()
        plt.close(fig)

    def test_gradient_fill_between_respects_masked_arrays(self):
        import datetime

        fig, ax = plt.subplots(figsize=(4, 3))
        x = np.arange(5.0)
        y1 = np.ma.array(
            [1.0, 2.0, 1e6, 3.0, 4.0],
            mask=[False, False, True, False, False],
        )
        y2 = np.ma.array(
            [5.0, 6.0, 7.0, 8.0, 9.0],
            mask=[False, False, False, False, False],
        )
        res = gradient_fill_between(ax, x, y1, y2, resolution=10)
        assert len(res.images) == 2
        assert ax.get_ylim()[1] < 20.0
        plt.close(fig)

        # Masked numeric x, datetime64 x, and object-date x with None at masked index.
        fig, ax = plt.subplots(figsize=(4, 3))
        xm = np.ma.array([-1e6, 0.0, 1.0, 2.0], mask=[True, False, False, False])
        res_x = gradient_fill_between(ax, xm, [0.0, 0.0, 1.0, 0.0], [2.0, 2.0, 3.0, 2.0], resolution=8)
        assert len(res_x.images) == 1
        assert ax.get_xlim()[0] > -10.0
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(4, 3))
        x_dt = np.ma.array(
            np.array(
                ["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04", "2020-01-05"],
                dtype="datetime64[D]",
            ),
            mask=[False, False, True, False, False],
        )
        res_dt = gradient_fill_between(ax, x_dt, np.zeros(5), np.ones(5) * 2.0, resolution=8)
        assert len(res_dt.images) == 2
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(4, 3))
        x_obj = np.ma.array(
            np.array(
                [
                    datetime.date(2020, 1, 1),
                    datetime.date(2020, 1, 2),
                    None,
                    datetime.date(2020, 1, 4),
                    datetime.date(2020, 1, 5),
                ],
                dtype=object,
            ),
            mask=[False, False, True, False, False],
        )
        res_obj = gradient_fill_between(ax, x_obj, np.zeros(5), np.ones(5) * 2.0, resolution=8)
        assert len(res_obj.images) == 2
        plt.close(fig)

    def test_gradient_fill_between_skips_argsort_for_monotonic_x_and_handles_unsorted(self, monkeypatch):
        x_asc = np.array([0.0, 1.0, 2.0, 3.0])
        y1 = np.array([0.0, 1.0, 0.5, 1.5])
        y2 = y1 + 2.0

        fig, ax = plt.subplots(figsize=(4, 3))
        orig_argsort = plotting_module.np.argsort

        def forbid_argsort(*args, **kwargs):
            raise AssertionError("argsort should be skipped for monotonic x")

        monkeypatch.setattr(plotting_module.np, "argsort", forbid_argsort)
        res_asc = gradient_fill_between(ax, x_asc, y1, y2, resolution=8)
        res_desc = gradient_fill_between(ax, x_asc[::-1], y1[::-1], y2[::-1], resolution=8)
        np.testing.assert_allclose(
            res_asc.images[0].get_array().filled(np.nan),
            res_desc.images[0].get_array().filled(np.nan),
            equal_nan=True,
        )

        # Unsorted x still sorts properly and matches ascending result.
        monkeypatch.setattr(plotting_module.np, "argsort", orig_argsort)
        perm = np.array([2, 0, 3, 1])
        res_unsorted = gradient_fill_between(ax, x_asc[perm], y1[perm], y2[perm], resolution=8)
        np.testing.assert_allclose(
            res_asc.images[0].get_array().filled(np.nan),
            res_unsorted.images[0].get_array().filled(np.nan),
            equal_nan=True,
        )
        plt.close(fig)

    def test_gradient_fill_between_plot_set_base_parity_and_clipping(self):
        from matplotlib.path import Path
        from skybornplot._core.result import _PlotSetBase
        from skybornplot.plotting import GradientFillBetween

        assert GradientFillBetween([], []).axes is None

        fig, ax = plt.subplots(figsize=(4, 3), dpi=100)
        x = np.linspace(0.0, 10.0, 50)
        y1 = np.zeros_like(x)
        y2 = np.sin(x) + 2.0
        res = gradient_fill_between(ax, x, y1, y2, resolution=64)

        assert isinstance(res, _PlotSetBase)
        assert res.axes is ax
        with pytest.raises(AttributeError):
            res.axes = None  # type: ignore[misc]

        # Standard artist mutators forward to all images
        res.set_clip_on(False)
        assert all(not im.get_clip_on() for im in res.images)
        res.set_clip_on(True)
        assert all(im.get_clip_on() for im in res.images)

        res.set_visible(False)
        assert all(not im.get_visible() for im in res.images)
        res.set_visible(True)
        assert all(im.get_visible() for im in res.images)

        res.set_alpha(0.4)
        assert all(im.get_alpha() == pytest.approx(0.4) for im in res.images)
        res.set_alpha(1.0)
        assert all(im.get_alpha() == pytest.approx(1.0) for im in res.images)

        res.set_zorder(7.5)
        assert all(im.get_zorder() == pytest.approx(7.5) for im in res.images)

        # External clip path clips images while preserving masked fill-between region
        ax.set_xlim(0.0, 10.0)
        ax.set_ylim(-1.0, 4.0)
        clip_path = Path([[2.0, -1.0], [6.0, -1.0], [6.0, 4.0], [2.0, 4.0], [2.0, -1.0]])
        res.set_clip_path(clip_path, transform=ax.transData)
        assert all(im.get_clip_on() for im in res.images)
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())

        def _sample(xv: float, yv: float) -> np.ndarray:
            px, py = ax.transData.transform([xv, yv])
            return buf[int(round(buf.shape[0] - py)), int(round(px))]

        # Outside external clip -> white background
        np.testing.assert_array_equal(_sample(1.0, 1.0), [255, 255, 255, 255])
        # Inside external clip AND inside fill-between -> colored
        assert not np.array_equal(_sample(4.0, 1.0), [255, 255, 255, 255])
        # Inside external clip BUT above y2 -> masked fill-between preserved (white)
        np.testing.assert_array_equal(_sample(4.0, 3.5), [255, 255, 255, 255])

        # Clearing with None restores original clip_paths patches
        res.set_clip_path(None)
        for im, orig_patch in zip(res.images, res.clip_paths):
            assert im.get_clip_path() is not None
            np.testing.assert_allclose(
                im.get_clip_path().get_fully_transformed_path().vertices,
                orig_patch.get_path().transformed(orig_patch.get_transform()).vertices,
            )

        res.remove()
        assert len(ax.images) == 0
        assert len(ax.patches) == 0
        plt.close(fig)

    def test_gradient_fill_between_where_masking_and_validation(self):
        fig, ax = plt.subplots(figsize=(4, 3))
        x = np.arange(7.0)
        y1 = np.array([1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 4.0])
        y2 = np.zeros_like(x)
        where = np.array([True, True, True, False, True, True, False])

        res = gradient_fill_between(ax, x, y1, y2, where=where, resolution=8)
        assert len(res.images) == 2
        assert len(res.clip_paths) == 2
        assert res.images[0].get_extent()[:2] == pytest.approx([0.0, 2.0])
        assert res.images[1].get_extent()[:2] == pytest.approx([4.0, 5.0])

        # Masked entries in where are treated as False.
        where_ma = np.ma.array(
            [True, True, True, True, True, True, True],
            mask=[False, False, True, False, False, False, True],
        )
        res_ma = gradient_fill_between(x, y1, y2, ax=ax, where=where_ma, resolution=8)
        assert len(res_ma.images) == 2
        assert res_ma.images[0].get_extent()[:2] == pytest.approx([0.0, 1.0])
        assert res_ma.images[1].get_extent()[:2] == pytest.approx([3.0, 5.0])

        # Shape mismatch raises ValueError.
        with pytest.raises(ValueError, match="where"):
            gradient_fill_between(ax, x, y1, y2, where=[True, False], resolution=8)
        with pytest.raises(ValueError, match="where"):
            gradient_fill_between(ax, x, y1, y2, where=True, resolution=8)

        plt.close(fig)

    def test_gradient_fill_between_where_all_false_returns_empty(self):
        fig, ax = plt.subplots(figsize=(4, 3))
        ax.plot([10.0, 20.0], [100.0, 200.0])
        xlim_before = ax.get_xlim()
        ylim_before = ax.get_ylim()

        x = np.array([0.0, 1.0, 2.0, 3.0])
        y1 = np.array([1.0, 2.0, 3.0, 4.0])
        y2 = np.zeros_like(x)

        res_empty = gradient_fill_between(ax, x, y1, y2, where=np.zeros_like(x, dtype=bool), resolution=8)
        assert res_empty.images == []
        assert res_empty.clip_paths == []
        assert res_empty.legend_handle is None
        assert res_empty.axes is None
        assert ax.get_xlim() == pytest.approx(xlim_before)
        assert ax.get_ylim() == pytest.approx(ylim_before)

        # Single-point True run with interpolate=False also yields empty result.
        res_single = gradient_fill_between(
            ax, x, y1, y2, where=[False, True, False, False], interpolate=False, resolution=8
        )
        assert res_single.images == []
        assert res_single.clip_paths == []

        # Explicit all-False where with label still registers and cleans up legend handle.
        res_labeled = gradient_fill_between(
            ax, x, y1, y2, where=np.zeros_like(x, dtype=bool), label="Empty Band", resolution=8
        )
        assert res_labeled.images == []
        assert res_labeled.legend_handle is not None
        assert res_labeled.axes is ax
        _, labels = ax.get_legend_handles_labels()
        assert labels == ["Empty Band"]
        res_labeled.remove()
        assert len(ax.patches) == 0

        plt.close(fig)

    def test_gradient_fill_between_interpolate_crossings(self):
        fig, ax = plt.subplots(figsize=(4, 3))

        # Single-point True run flanked by crossings: x=0.5 and x=1.5 at y=0.0.
        x = np.array([0.0, 1.0, 2.0])
        y1 = np.array([-1.0, 1.0, -1.0])
        y2 = np.array([0.0, 0.0, 0.0])
        res = gradient_fill_between(ax, x, y1, y2, where=y1 > y2, interpolate=True, resolution=8)
        assert len(res.images) == 1
        assert res.images[0].get_extent() == pytest.approx([0.5, 1.5, 0.0, 1.0])
        verts = res.clip_paths[0].get_path().vertices
        np.testing.assert_allclose(verts[0], [0.5, 0.0])
        np.testing.assert_allclose(verts[1], [1.0, 1.0])
        np.testing.assert_allclose(verts[2], [1.5, 0.0])

        # Multi-point run with non-zero crossing y value.
        x2 = np.array([0.0, 1.0, 2.0, 3.0])
        a = np.array([0.0, 2.0, 2.0, 0.0])
        b = np.array([1.0, 1.0, 1.0, 1.0])
        res2 = gradient_fill_between(ax, x2, a, b, where=a > b, interpolate=True, resolution=8)
        assert len(res2.images) == 1
        assert res2.images[0].get_extent() == pytest.approx([0.5, 2.5, 1.0, 2.0])

        # Touching zero at adjacent False point (d_out == 0).
        y1_touch = np.array([0.0, 1.0, 0.0])
        res_touch = gradient_fill_between(
            ax, x, y1_touch, y2, where=y1_touch > y2, interpolate=True, resolution=8
        )
        assert len(res_touch.images) == 1
        assert res_touch.images[0].get_extent() == pytest.approx([0.0, 2.0, 0.0, 1.0])

        # Adjacent non-finite point, parallel curves (d0 == d1), and same-sign non-crossing skip insertion.
        x_nan = np.array([0.0, 1.0, 2.0, 3.0])
        y1_nan = np.array([np.nan, 1.0, 2.0, np.nan])
        y2_nan = np.array([0.0, 0.0, 0.0, 0.0])
        res_nan = gradient_fill_between(
            ax, x_nan, y1_nan, y2_nan, where=[False, True, True, False], interpolate=True, resolution=8
        )
        assert len(res_nan.images) == 1
        assert res_nan.images[0].get_extent()[:2] == pytest.approx([1.0, 2.0])

        y1_par = np.array([1.0, 1.0, 1.0, 1.0])
        y2_par = np.array([0.0, 0.0, 0.0, 0.0])
        res_par = gradient_fill_between(
            ax, x_nan, y1_par, y2_par, where=[False, True, True, False], interpolate=True, resolution=8
        )
        assert len(res_par.images) == 1
        assert res_par.images[0].get_extent()[:2] == pytest.approx([1.0, 2.0])

        y1_same = np.array([1.0, 2.0, 3.0, 4.0])
        res_same = gradient_fill_between(
            ax, x_nan, y1_same, y2_par, where=[False, True, True, False], interpolate=True, resolution=8
        )
        assert len(res_same.images) == 1
        assert res_same.images[0].get_extent()[:2] == pytest.approx([1.0, 2.0])

        plt.close(fig)

    def test_gradient_fill_between_label_legend_alpha_and_remove(self):
        import matplotlib as mpl

        fig, ax = plt.subplots(figsize=(4, 3))
        x = np.linspace(0.0, 4.0, 10)
        y1 = np.ones_like(x)
        y2 = y1 + 2.0

        # None, empty, and underscore-prefixed labels do not add a proxy patch.
        for hidden_label in (None, "", "_nolegend_", "_private"):
            res_hidden = gradient_fill_between(ax, x, y1, y2, resolution=8, label=hidden_label)
            assert res_hidden.legend_handle is None
            assert len(ax.patches) == len(res_hidden.clip_paths)
            handles, labels = ax.get_legend_handles_labels()
            assert handles == []
            assert labels == []
            res_hidden.remove()
            assert len(ax.images) == 0
            assert len(ax.patches) == 0

        # Valid label creates a proxy patch colored with cmap(0.5) and alpha, registers in legend, and syncs alpha.
        cmap = mpl.colormaps.get_cmap("viridis")
        res = gradient_fill_between(
            ax, x, y1, y2, cmap="viridis", alpha=0.65, resolution=8, label="Gradient Band"
        )
        assert res.legend_handle is not None
        assert isinstance(res.legend_handle, PathPatch)
        assert res.legend_handle in ax.patches
        assert len(ax.patches) == len(res.clip_paths) + 1
        assert res.legend_handle.get_alpha() == pytest.approx(0.65)
        expected_rgba = (*cmap(0.5)[:3], 0.65)
        np.testing.assert_allclose(res.legend_handle.get_facecolor(), expected_rgba, atol=1e-6)

        handles, labels = ax.get_legend_handles_labels()
        assert handles == [res.legend_handle]
        assert labels == ["Gradient Band"]
        legend = ax.legend()
        assert [t.get_text() for t in legend.get_texts()] == ["Gradient Band"]

        # set_alpha forwards to images and legend_handle.
        res.set_alpha(0.3)
        assert all(im.get_alpha() == pytest.approx(0.3) for im in res.images)
        assert res.legend_handle.get_alpha() == pytest.approx(0.3)

        # remove cleans up images, clip_paths, and legend_handle.
        res.remove()
        assert len(ax.images) == 0
        assert len(ax.patches) == 0
        plt.close(fig)


class TestPlottingIntegration:
    """Integration tests for plotting module."""

    @pytest.mark.mpl_image_compare(remove_text=True, tolerance=20)
    def test_plotting_with_climate_data(self, sample_2d_field):
        """Test plotting functions with realistic climate data."""
        fig, ax = plt.subplots(figsize=(10, 6))

        # Create a temperature map
        temp = sample_2d_field
        lat = temp.lat
        lon = temp.lon

        # Plot temperature field
        im = ax.contourf(lon, lat, temp, levels=20, cmap="RdYlBu_r")
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        ax.set_title("Surface Temperature")

        # Add colorbar using add_equal_axes
        cax = add_equal_axes(ax, loc="right", pad=0.02, width=0.03)
        fig.colorbar(im, cax=cax, label="Temperature (K)")

        # Add marginal plots
        ax_top = add_equal_axes(ax, loc="top", pad=0.02, width=0.08)
        ax_right = add_equal_axes(ax, loc="right", pad=0.15, width=0.08)  # Further right

        # Zonal mean (average over longitude)
        zonal_mean = temp.mean(dim="lon")
        ax_right.plot(zonal_mean, lat, "k-", linewidth=2)
        ax_right.set_xlabel("Zonal mean (K)")
        ax_right.set_ylim(ax.get_ylim())
        ax_right.grid(True, alpha=0.3)

        # Meridional mean (average over latitude)
        meridional_mean = temp.mean(dim="lat")
        ax_top.plot(lon, meridional_mean, "k-", linewidth=2)
        ax_top.set_ylabel("Meridional mean (K)")
        ax_top.set_xlim(ax.get_xlim())
        ax_top.grid(True, alpha=0.3)

        return fig

    def test_plotting_error_handling(self):
        """Test error handling in plotting functions."""
        fig, ax = plt.subplots()

        # Test with invalid parameters
        with pytest.raises(ValueError):
            add_equal_axes(ax, loc="nowhere", pad=0.05, width=0.1)

        plt.close(fig)

    @pytest.mark.mpl_image_compare(remove_text=True, tolerance=20)
    def test_complex_layout(self, sample_climate_data):
        """Test complex multi-panel layout using add_equal_axes."""
        temp = sample_climate_data["temperature"]
        precip = sample_climate_data["precipitation"]

        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle("Climate Data Analysis")

        # Temperature maps for different months
        temp_jan = temp.isel(time=0)  # January
        temp_jul = temp.isel(time=6)  # July

        im1 = axes[0, 0].contourf(temp.lon, temp.lat, temp_jan, levels=20, cmap="RdYlBu_r")
        axes[0, 0].set_title("Temperature - January")
        axes[0, 0].set_xlabel("Longitude")
        axes[0, 0].set_ylabel("Latitude")

        im2 = axes[0, 1].contourf(temp.lon, temp.lat, temp_jul, levels=20, cmap="RdYlBu_r")
        axes[0, 1].set_title("Temperature - July")
        axes[0, 1].set_xlabel("Longitude")

        # Precipitation maps
        precip_jan = precip.isel(time=0)
        precip_jul = precip.isel(time=6)

        im3 = axes[1, 0].contourf(precip.lon, precip.lat, precip_jan, levels=20, cmap="Blues")
        axes[1, 0].set_title("Precipitation - January")
        axes[1, 0].set_xlabel("Longitude")
        axes[1, 0].set_ylabel("Latitude")

        im4 = axes[1, 1].contourf(precip.lon, precip.lat, precip_jul, levels=20, cmap="Blues")
        axes[1, 1].set_title("Precipitation - July")
        axes[1, 1].set_xlabel("Longitude")

        # Add colorbars using add_equal_axes
        for i, (ax, im, label) in enumerate(
            [
                (axes[0, 0], im1, "Temperature (K)"),
                (axes[0, 1], im2, "Temperature (K)"),
                (axes[1, 0], im3, "Precipitation (mm/day)"),
                (axes[1, 1], im4, "Precipitation (mm/day)"),
            ]
        ):
            cax = add_equal_axes(ax, loc="right", pad=0.02, width=0.02)
            fig.colorbar(im, cax=cax, label=label if i % 2 == 0 else "")

        plt.tight_layout()
        return fig


if __name__ == "__main__":
    # Quick test runner
    pytest.main([__file__, "-v"])
