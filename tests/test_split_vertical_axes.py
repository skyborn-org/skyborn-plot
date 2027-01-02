"""Split vertical profile layout and plotting integration tests."""

import subprocess
import sys

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colors import BoundaryNorm, Normalize, TwoSlopeNorm
from matplotlib.ticker import FixedFormatter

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


def test_lic_plot_shared_norm_reblends_and_grayscale_preserves_colorbar(field):
    x, y, z = field
    u = np.ones_like(z)
    v = np.full_like(z, 0.15)
    # Upper panel (y <= 100) has narrow scalar range [0, 1]; lower spans [0, 10].
    scalar = np.where(y[:, None] <= 100.0, 0.5 + 0.5 * np.sin(x / 90.0), 10.0)

    # First verify standalone panel-0 image with narrow range differs from split.
    fig_ref, ax_ref = plt.subplots()
    ax_ref.set_yscale("log")
    ax_ref.set_xlim(float(x.min()), float(x.max()))
    ax_ref.set_ylim(100.0, 10.0)
    ref_lic = splt.lic_plot(
        ax_ref, x, y, u, v, scalar=scalar, cmap="viridis", resolution=(48, 32), dynamic=False
    )
    ref_rgba = np.array(ref_lic.image.get_array(), copy=True)
    plt.close(fig_ref)

    split = split_vertical_axes(upper_scale="log")
    lic_upper, lic_lower = split.lic_plot(
        x, y, u, v, scalar=scalar, cmap="viridis", resolution=(48, 32), dynamic=False
    )
    assert split.upper.get_xlim() == pytest.approx((float(x.min()), float(x.max())))
    assert split.lower.get_xlim() == pytest.approx((float(x.min()), float(x.max())))
    assert lic_upper.norm is lic_lower.norm
    assert lic_upper.get_clim() == lic_lower.get_clim()
    assert lic_upper.get_clim()[1] == pytest.approx(10.0)
    assert not np.array_equal(lic_upper.image.get_array(), ref_rgba)
    bar = split.colorbar()
    assert bar.mappable is lic_upper._mappable

    # Grayscale LIC overlay must not clobber underlying contourf colorbar mappable.
    split2 = split_vertical_axes(upper_scale="log")
    cf_upper, _ = split2.contourf(x, y, z, levels=7, cmap="plasma")
    g_upper, g_lower = split2.lic_plot(x, y, u, v, scalar=False, resolution=(32, 24), dynamic=False)
    assert g_upper.grayscale and g_lower.grayscale
    assert split2.colorbar().mappable is cf_upper


def test_fixed_and_boundary_norms_are_preserved(field):
    x, y, z = field
    bounds = [-2.0, -0.5, 0.5, 1.5, 3.0, 4.5]
    bnorm = BoundaryNorm(bounds, ncolors=256)
    split = split_vertical_axes(upper_scale="log")
    res_b = split.contourf(x, y, z, levels=bounds, cmap="coolwarm", norm=bnorm)
    assert res_b[0].norm is bnorm
    assert res_b[1].norm is bnorm
    np.testing.assert_array_equal(res_b[0].norm.boundaries, bounds)

    tsnorm = TwoSlopeNorm(vcenter=0.5, vmin=-2.0, vmax=5.0)
    res_t = split.contourf(x, y, z, levels=9, cmap="RdBu_r", norm=tsnorm)
    assert res_t[0].norm is tsnorm
    assert res_t[1].norm is tsnorm
    assert (tsnorm.vmin, tsnorm.vcenter, tsnorm.vmax) == (-2.0, 0.5, 5.0)


def test_zero_seam_helpers_and_hidden_seam_style():
    split = split_vertical_axes(
        levels=(-500.0, 0.0, 500.0),
        invert_y=False,
        seam_style={"visible": False},
    )
    assert split.figure is split.lower.get_figure()
    assert split.seam_levels == (0.0,)
    assert len(split.seam_lines) == 1
    assert not split.seam_lines[0].get_visible()

    split.set_xlim(-20.0, 20.0)
    split.set_xlabel("Distance (km)")
    split.set_title("Altitude profile")
    assert split.upper.get_xlim() == (-20.0, 20.0)
    assert split.lower.get_xlabel() == "Distance (km)"
    assert split.upper.get_title() == "Altitude profile"

    split.upper.set_yticks([0.0, 250.0, 500.0])
    split.lower.set_yticks([-500.0, -250.0, 0.0])
    split.upper.yaxis.set_major_formatter(FixedFormatter(["0", "250", "500"]))
    split.deduplicate_seam_ticks()
    # Second call must be idempotent (no double-wrapping).
    fmt_once = split.upper.yaxis.get_major_formatter()
    split.deduplicate_seam_ticks()
    assert split.upper.yaxis.get_major_formatter() is fmt_once

    split.figure.canvas.draw()
    assert split.upper.get_yticklabels()[0].get_text() == ""
    assert split.lower.get_yticklabels()[-1].get_text() != ""


@pytest.mark.parametrize(
    "kwargs",
    [
        {"split_level": True},
        {"height_ratios": (True, 1.0)},
        {"levels": (1000.0, True, 10.0)},
        {"lower_lim": (1000.0, 100.0, 50.0)},
        {"upper_lim": "100"},
        {"scales": "linear"},
        {"scales": (123, "log")},
    ],
)
def test_bool_and_malformed_options_fail_before_creating_figure(kwargs):
    before = plt.get_fignums()
    with pytest.raises(ValueError):
        split_vertical_axes(**kwargs)
    assert plt.get_fignums() == before


def test_invalid_seam_style_and_colorbar_bools():
    before = plt.get_fignums()
    with pytest.raises(TypeError, match="seam_style"):
        split_vertical_axes(seam_style="invalid")  # type: ignore[arg-type]
    assert plt.get_fignums() == before

    x = np.linspace(-10, 10, 5)
    y = np.linspace(10, 1000, 10)
    z = np.add.outer(y, x)
    split = split_vertical_axes()
    split.contourf(x, y, z)
    with pytest.raises(ValueError, match="not bool"):
        split.colorbar(pad=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="not bool"):
        split.colorbar(width=True)  # type: ignore[arg-type]


def test_unfixed_caller_norm_widens_across_all_panels():
    split = split_vertical_axes()
    caller_norm = Normalize()

    def sample(ax, norm=None):
        values = [10, 20] if ax is split.upper else [0, 100]
        return ax.scatter([0, 1], [50, 80], c=values, norm=norm)

    upper, lower = split.plot_both(sample, norm=caller_norm)
    assert upper.norm is caller_norm
    assert lower.norm is caller_norm
    assert upper.get_clim() == (0, 100)
    assert lower.get_clim() == (0, 100)


def test_explicit_arrayless_mappable_and_seam_style_cleanup():
    split = split_vertical_axes(
        levels=np.array([1000.0, 200.0, 10.0]),
        height_ratios=np.array([0.6, 0.4]),
    )
    sm = ScalarMappable(norm=Normalize(0.0, 10.0), cmap="viridis")
    bar = split.colorbar(sm)
    assert bar.mappable is sm

    before = plt.get_fignums()
    with pytest.raises(AttributeError):
        split_vertical_axes(seam_style={"not_a_real_kwarg": 1})
    assert plt.get_fignums() == before

    with pytest.raises(ValueError):
        split_vertical_axes(levels=bytearray(b"abc"))  # type: ignore[arg-type]
    assert plt.get_fignums() == before


def test_lic_plot_cyclic_wrap_extent_and_unshared():
    lon = np.linspace(0.0, 355.0, 72)
    y = np.array([1000.0, 500.0, 200.0, 100.0, 50.0, 10.0])
    u = np.ones((y.size, lon.size))
    v = np.zeros_like(u)

    for share_x in (True, False):
        sv = split_vertical_axes(share_x=share_x)
        sv.lic_plot(lon, y, u, v, cyclic=True, resolution=(48, 32), dynamic=False)
        assert sv.upper.get_xlim() == pytest.approx((0.0, 360.0))
        assert sv.lower.get_xlim() == pytest.approx((0.0, 360.0))
        plt.close(sv.figure)


def test_split_vertical_axes_colorbar_tracks_resize(field):
    split = split_vertical_axes(upper_scale="log")
    split.contourf(*field, cmap="viridis")
    bar = split.colorbar(loc="right", pad=0.02, width=0.03)

    for size, adj in (
        ((8, 6), {"left": 0.12, "right": 0.84, "bottom": 0.12, "top": 0.88}),
        ((10, 4), {"left": 0.15, "right": 0.78, "bottom": 0.18, "top": 0.85}),
        ((5, 9), {"left": 0.18, "right": 0.80, "bottom": 0.10, "top": 0.92}),
    ):
        split.figure.set_size_inches(*size)
        split.figure.subplots_adjust(**adj)
        split.figure.canvas.draw()

        upper_pos = split.upper.get_position(original=False)
        lower_pos = split.lower.get_position(original=False)
        cbar_pos = bar.ax.get_position(original=False)

        assert cbar_pos.x0 == pytest.approx(max(upper_pos.x1, lower_pos.x1) + 0.02, abs=1e-6)
        assert cbar_pos.width == pytest.approx(0.03, abs=1e-6)
        assert cbar_pos.y0 == pytest.approx(min(upper_pos.y0, lower_pos.y0), abs=1e-6)
        assert cbar_pos.y1 == pytest.approx(max(upper_pos.y1, lower_pos.y1), abs=1e-6)

    plt.close(split.figure)


def test_split_vertical_axes_arrow_contour_unfixed_norm_updates_proxy_colors(field):
    from matplotlib.collections import LineCollection, PolyCollection
    from skybornplot.contour import arrow_contour

    x, y, z = field
    panel_data = iter([z, z * 3.0 - 2.0])

    def _plot_panel(ax):
        return arrow_contour(
            ax,
            x,
            y,
            next(panel_data),
            levels=np.linspace(-4.0, 8.0, 7),
            cmap="plasma",
            norm=Normalize(),
            arrowstyle="filled",
        )

    split = split_vertical_axes(upper_scale="log")
    results = split.plot_both(_plot_panel, share_norm=True)
    shared_norm = results[0].norm
    assert results[1].norm is shared_norm
    assert shared_norm.vmin is not None and shared_norm.vmax is not None

    for result in results:
        assert not result.get_visible()
        assert len(result._skyborn_arrow_contour_artists) > 0
        for artist in result._skyborn_arrow_contour_artists:
            expected = np.asarray(result.to_rgba(artist._skyborn_contour_level), dtype=float)
            if isinstance(artist, LineCollection):
                np.testing.assert_allclose(artist.get_colors()[0], expected, atol=1e-6)
            elif isinstance(artist, PolyCollection):
                np.testing.assert_allclose(artist.get_facecolors()[0], expected, atol=1e-6)
                np.testing.assert_allclose(artist.get_edgecolors()[0], expected, atol=1e-6)

    split.figure.canvas.draw()
    plt.close(split.figure)


def test_split_vertical_axes_shadow_contourf_unfixed_norm_updates_proxy_colors(field):
    from skybornplot.contour import shadow_contourf

    x, y, z = field
    panel_data = iter([z, z * 3.0 - 2.0])

    def _plot_panel(ax):
        return shadow_contourf(
            ax,
            x,
            y,
            next(panel_data),
            levels=np.linspace(-4.0, 8.0, 7),
            cmap="viridis",
            norm=Normalize(),
            shadow_color="black",
            shadow_alpha=0.3,
            shadow_blur=0.0,
        )

    split = split_vertical_axes(upper_scale="log")
    results = split.plot_both(_plot_panel, share_norm=True)
    shared_norm = results[0].norm
    assert results[1].norm is shared_norm

    for result in results:
        assert not result.get_visible()
        expected_facecolors = list(result.get_facecolors())
        fill_artists = [
            a for a in result._skyborn_shadow_artists if getattr(a, "_skyborn_shadow_role", None) == "fill"
        ]
        shadow_artists = [
            a for a in result._skyborn_shadow_artists if getattr(a, "_skyborn_shadow_role", None) == "shadow"
        ]
        assert len(fill_artists) > 0
        for artist in fill_artists:
            idx = artist._skyborn_shadow_layer_index
            expected = np.asarray(expected_facecolors[idx % len(expected_facecolors)], dtype=float)
            np.testing.assert_allclose(artist.get_facecolors()[0], expected, atol=1e-6)
            np.testing.assert_allclose(artist.get_edgecolors()[0], expected, atol=1e-6)
        for artist in shadow_artists:
            np.testing.assert_allclose(artist.get_facecolors()[0][:3], [0.0, 0.0, 0.0], atol=1e-6)

    split.figure.canvas.draw()
    plt.close(split.figure)


def test_colorbar_accepts_helper_result_tuples_and_earlier_layer(field):
    x, y, z = field
    u = np.ones_like(z)
    v = np.full_like(z, 0.2)

    split = split_vertical_axes(upper_scale="log")
    cf_results = split.contourf(x, y, z, levels=7, cmap="plasma")
    assert split.colorbar(cf_results).mappable is cf_results[0]

    # Overlaying another scalar layer updates self._mappable, but passing the
    # earlier contourf tuple still attaches the colorbar to the contourf layer.
    cv_results = split.curly_vector(x, y, u, v, color=z, cmap="viridis", density=0.5)
    assert split.colorbar().mappable is cv_results[0].lines
    assert split.colorbar(cv_results).mappable is cv_results[0].lines
    assert split.colorbar(cf_results).mappable is cf_results[0]

    st_results = split.streamline(x, y, u, v, color=z, cmap="cividis", density=0.5)
    assert split.colorbar(st_results).mappable is st_results[0].lines

    lic_results = split.lic_plot(x, y, u, v, scalar=z, cmap="magma", resolution=(32, 24), dynamic=False)
    assert split.colorbar(lic_results).mappable is lic_results[0]._mappable

    # Prefer a populated scalar mappable over an arrayless one in a sequence,
    # while still accepting a sequence of arrayless ScalarMappable objects.
    empty_sm = ScalarMappable(norm=Normalize(0.0, 1.0), cmap="viridis")
    populated_sm = ScalarMappable(norm=Normalize(0.0, 10.0), cmap="plasma")
    populated_sm.set_array(np.array([1.0, 5.0]))
    assert split.colorbar((empty_sm, populated_sm)).mappable is populated_sm
    assert split.colorbar((empty_sm,)).mappable is empty_sm

    plt.close(split.figure)


def test_colorbar_rejects_empty_grayscale_and_non_mappable_sequences(field):
    x, y, z = field
    u = np.ones_like(z)
    v = np.full_like(z, 0.2)

    split = split_vertical_axes(upper_scale="log")
    gray_lic = split.lic_plot(x, y, u, v, scalar=False, resolution=(32, 24), dynamic=False)
    line_results = split.plot_both(Axes.plot, x, np.linspace(20, 500, len(x)))

    for invalid in ((), [], gray_lic, line_results, (object(), None), "viridis", b"abc", bytearray(b"abc")):
        with pytest.raises(ValueError, match="No scalar mappable"):
            split.colorbar(invalid)

    plt.close(split.figure)


def test_cold_import_remains_lazy():
    code = (
        "import sys, skybornplot; "
        "assert 'split_vertical_axes' in skybornplot.__all__; "
        "assert 'SplitVerticalAxes' in skybornplot.__all__; "
        "heavy = ('matplotlib', 'numpy', 'scipy', 'cartopy', 'xarray'); "
        "loaded = [m for m in heavy if m in sys.modules]; "
        "assert not loaded, f'Unexpected heavy imports: {loaded}'"
    )
    subprocess.run([sys.executable, "-B", "-c", code], check=True)
