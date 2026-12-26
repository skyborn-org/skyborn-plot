"""Split vertical profile layout and plotting integration tests."""

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.axes import Axes
from matplotlib.colors import Normalize

import skybornplot as splt
from skybornplot.plotting import SplitVerticalAxes, split_vertical_axes


@pytest.fixture
def field():
    x = np.linspace(-90, 90, 15)
    y = np.geomspace(10, 1000, 24)
    xx, yy = np.meshgrid(x, y)
    z = np.sin(xx / 90) + np.log10(yy)
    return x, y, z


def test_default_layout_and_public_export():
    split = splt.split_vertical_axes(upper_scale="log")
    assert isinstance(split, SplitVerticalAxes)
    assert splt.SplitVerticalAxes is SplitVerticalAxes
    assert splt.split_vertical_axes is split_vertical_axes
    assert split.axes == (split.upper, split.lower)
    assert split.upper.get_ylim() == (100, 10)
    assert split.lower.get_ylim() == (1000, 100)
    assert split.upper.get_yscale() == "log"
    assert split.lower.get_yscale() == "linear"
    assert not split.upper.get_autoscaley_on()
    assert not split.lower.get_autoscaley_on()
    top, bottom = (ax.get_position() for ax in split.axes)
    assert top.y0 == pytest.approx(bottom.y1)
    assert bottom.height / (top.height + bottom.height) == pytest.approx(0.65)
    split.lower.set_xlim(-90, 90)
    assert split.upper.get_xlim() == (-90, 90)
    assert not any(tick.get_visible() for tick in split.upper.get_xticklabels())
    assert any(tick.get_visible() for tick in split.lower.get_xticklabels())


@pytest.mark.parametrize("kind", ["figure", "subfigure", "gridspec", "slot"])
def test_embedded_stack_and_colorbar(kind, field):
    fig = plt.figure(figsize=(10, 6))
    if kind == "figure":
        parent = fig
        owner = fig
    elif kind == "subfigure":
        parent, _ = fig.subfigures(1, 2)
        owner = parent
    elif kind == "gridspec":
        parent = fig.add_gridspec(1, 1)
        owner = fig
    else:
        grid = fig.add_gridspec(1, 2, width_ratios=[3, 1])
        other = fig.add_subplot(grid[0, 1])
        parent = grid[0, 0]
        owner = fig

    split = split_vertical_axes(parent)
    top, bottom = (ax.get_position() for ax in split.axes)
    assert top.y0 == pytest.approx(bottom.y1)
    assert split.upper.get_figure() is owner
    if kind == "slot":
        assert top.x1 < other.get_position().x0
    split.contourf(*field)
    bar = split.colorbar(pad=0.01, width=0.015)
    pos = bar.ax.get_position()
    assert pos.y0 == pytest.approx(bottom.y0)
    assert pos.y1 == pytest.approx(top.y1)
    assert pos.width == pytest.approx(0.015)
    assert bar.ax.get_figure() is owner


def test_ocean_depth_and_multi_segment_layout():
    split = split_vertical_axes(
        split_level=200,
        upper_lim=(0, 200),
        lower_lim=(200, 5000),
    )
    assert split.upper.get_ylim() == (200, 0)
    assert split.lower.get_ylim() == (5000, 200)
    multi = split_vertical_axes(
        levels=(1000, 200, 100, 10),
        height_ratios=(5, 2, 3),
        scales=("linear", "linear", "log"),
    )
    assert [ax.get_ylim() for ax in multi.axes] == [(100, 10), (200, 100), (1000, 200)]
    assert [ax.get_yscale() for ax in multi.axes] == ["log", "linear", "linear"]
    heights = np.array([ax.get_position().height for ax in multi.axes])
    np.testing.assert_allclose(heights / heights.sum(), [0.3, 0.2, 0.5])
    for upper, lower in zip(multi.axes, multi.axes[1:]):
        assert upper.get_position().y0 == pytest.approx(lower.get_position().y1)


def test_noninverted_and_unshared():
    split = split_vertical_axes(
        split_level=200,
        lower_lim=(0, 200),
        upper_lim=(200, 5000),
        invert_y=False,
        share_x=False,
    )
    assert split.lower.get_ylim() == (0, 200)
    assert split.upper.get_ylim() == (200, 5000)
    split.lower.set_xlim(0, 5)
    assert split.upper.get_xlim() != (0, 5)
    assert any(tick.get_visible() for tick in split.upper.get_xticklabels())


@pytest.mark.parametrize("scale", ["linear", "log"])
def test_seam_tick_deduplication_and_style(scale):
    split = split_vertical_axes(upper_scale=scale, seam_style={"color": "red", "linewidth": 2})
    split.upper.set_yticks([10, 100])
    split.lower.set_yticks([100, 500, 1000])
    split.lower.figure.canvas.draw()
    assert split.upper.get_yticklabels()[-1].get_text() == ""
    assert split.lower.get_yticklabels()[0].get_text() != ""
    assert not split.upper.spines["bottom"].get_visible()
    assert not split.lower.spines["top"].get_visible()
    seam = split.lower.lines[0]
    assert seam.get_color() == "red"
    assert seam.get_linewidth() == 2
    assert seam.get_linestyle() == "--"
    np.testing.assert_allclose(seam.get_ydata(), [100, 100])
    # If the neighboring locator does not include the seam, retain its label.
    split.lower.set_yticks([200, 500, 1000])
    split.lower.figure.canvas.draw()
    assert split.upper.get_yticklabels()[-1].get_text() != ""


@pytest.mark.parametrize(
    "kwargs",
    [
        {"split_level": 50},
        {"levels": (1000, 100, 200)},
        {"levels": (1000, 100)},
        {"levels": (1000, 100, float("nan"))},
        {"height_ratios": (1, 0)},
        {"height_ratios": (1, 2, 3)},
        {"upper_scale": "log", "upper_lim": (100, 0)},
        {"scales": ("linear",)},
        {"lower_scale": "symlog"},
    ],
)
def test_invalid_options_fail_before_creating_figure(kwargs):
    before = plt.get_fignums()
    with pytest.raises(ValueError):
        split_vertical_axes(**kwargs)
    assert plt.get_fignums() == before


@pytest.mark.parametrize("method", ["contourf", "contour", "arrow_contour"])
def test_contours_share_levels_norm_and_colorbar(method, field):
    split = split_vertical_axes(upper_scale="log")
    norm = Normalize(vmin=-1, vmax=4)
    results = getattr(split, method)(*field, levels=7, cmap="plasma", norm=norm)
    np.testing.assert_array_equal(results[0].levels, results[1].levels)
    for ax, artist in zip(split.axes, results):
        assert artist.axes is ax
        assert artist.norm is norm
        assert artist.cmap.name == "plasma"
        assert artist.get_clim() == (-1, 4)
    assert split.colorbar().mappable is results[0]
    split.lower.figure.canvas.draw()


@pytest.mark.parametrize("method", ["streamline", "curly_vector"])
def test_vector_helpers_share_color_mapping(method, field):
    split = split_vertical_axes(upper_scale="log")
    x, y, z = field
    u = np.ones_like(z)
    v = np.full_like(z, 0.2)
    results = getattr(split, method)(
        x,
        y,
        u,
        v,
        color=z,
        cmap="viridis",
        vmin=-1,
        vmax=4,
        density=0.5,
    )
    split.lower.figure.canvas.draw()
    assert results[0].lines.norm is results[1].lines.norm
    for ax, result in zip(split.axes, results):
        assert result.lines.axes is ax
        assert len(result.lines.get_segments()) > 0
        assert result.lines.get_clim() == (-1, 4)
    assert split.colorbar(results[1]).mappable is results[1].lines


def test_scatter_and_generic_plotting(field):
    split = split_vertical_axes()
    x, y, z = field
    results = split.scatter(x, y, c=z, density=0.5, vmin=-1, vmax=4)
    assert results[0].norm is results[1].norm
    assert results[0].get_clim() == (-1, 4)
    assert results[1].get_clim() == (-1, 4)
    assert split.colorbar().mappable is results[0]
    fills = split.fill_between(x, 20, 500, color="gray")
    assert tuple(artist.axes for artist in fills) == split.axes
    lines = split.plot_both(Axes.plot, x, np.linspace(20, 500, len(x)))
    assert tuple(line[0].axes for line in lines) == split.axes
    split.lower.figure.canvas.draw()


def test_auto_normalization_and_horizontal_colorbar(field):
    split = split_vertical_axes()
    results = split.contourf(*field, cmap="viridis")
    assert results[0].norm is results[1].norm
    assert results[0].get_clim() == results[1].get_clim()
    bar = split.colorbar(loc="bottom")
    assert bar.orientation == "horizontal"
    assert bar.ax.get_position().x0 == pytest.approx(split.lower.get_position().x0)
    assert bar.ax.get_position().x1 == pytest.approx(split.lower.get_position().x1)


def test_missing_mappable():
    split = split_vertical_axes()
    with pytest.raises(ValueError, match="No scalar mappable"):
        split.colorbar()


def test_auto_color_range_across_different_panel_samples():
    split = split_vertical_axes()

    def sample(ax):
        values = [10, 20] if ax is split.upper else [0, 100]
        return ax.scatter([0, 1], [50, 80], c=values)

    upper, lower = split.plot_both(sample)
    assert upper.norm is lower.norm
    assert upper.get_clim() == (0, 100)
    assert lower.get_clim() == (0, 100)


def test_seam_labels_for_multiple_segments():
    split = split_vertical_axes(levels=(1000, 500, 100, 10))
    split.upper.set_yticks([10, 100])
    split.axes[1].set_yticks([100, 500])
    split.lower.set_yticks([500, 1000])
    split.lower.figure.canvas.draw()
    assert split.upper.get_yticklabels()[1].get_text() == ""
    assert split.axes[1].get_yticklabels()[0].get_text() != ""
    assert split.axes[1].get_yticklabels()[1].get_text() == ""
    assert split.lower.get_yticklabels()[0].get_text() != ""
