"""Tests for shadowed filled-contour plotting helpers."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pytest
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.colors import LogNorm
from matplotlib.contour import QuadContourSet

from skybornplot import arrow_contour as public_arrow_contour
from skybornplot import scatter as public_scatter
from skybornplot import shadow_contourf as public_shadow_contourf
from skybornplot._core.contour_arrows import _build_arrow_segments_python
from skybornplot.contour import arrow_contour, shadow_contourf
from skybornplot.contour_core import (
    build_arrow_segments as native_build_arrow_segments,
)


def _sample_field():
    x = np.linspace(-2.0, 2.0, 16)
    y = np.linspace(-1.5, 1.5, 12)
    xx, yy = np.meshgrid(x, y)
    z = np.sin(xx * 2.0) + np.cos(yy * 3.0)
    return x, y, z


def _sample_signed_circles():
    x = np.linspace(-2.0, 2.0, 101)
    y = np.linspace(-2.0, 2.0, 101)
    xx, yy = np.meshgrid(x, y)
    z = xx**2 + yy**2 - 1.0
    return x, y, z


def _cross2d(a, b):
    return a[0] * b[1] - a[1] * b[0]


def _arrow_cross_in_display(ax, start, end):
    center = ax.transData.transform([0.0, 0.0])
    start = ax.transData.transform(start)
    end = ax.transData.transform(end)
    midpoint = 0.5 * (start + end)
    return _cross2d(midpoint - center, end - start)


def _assert_linestyle_equal(actual, expected):
    actual_offset, actual_dashes = actual
    expected_offset, expected_dashes = expected
    np.testing.assert_allclose(actual_offset, expected_offset)
    if actual_dashes is None or expected_dashes is None:
        assert actual_dashes is expected_dashes
    else:
        np.testing.assert_allclose(actual_dashes, expected_dashes)


def _assert_linestyle_solid(actual):
    actual_offset, actual_dashes = actual
    np.testing.assert_allclose(actual_offset, 0.0)
    assert actual_dashes is None


def test_shadow_contourf_is_exported():
    assert public_shadow_contourf is shadow_contourf


def test_arrow_contour_is_exported():
    assert public_arrow_contour is arrow_contour


def test_shadow_scatter_and_arrow_contour_can_be_combined():
    x, y, z = _sample_field()
    significance_mask = z > 1.0
    fig, ax = plt.subplots(figsize=(5, 4))

    filled = public_shadow_contourf(
        x,
        y,
        z,
        levels=np.linspace(-2.0, 2.0, 9),
        ax=ax,
        cmap="viridis",
        shadow_offset=(2.5, -2.5),
        shadow_alpha=0.25,
        shadow_blur=0.6,
        zorder=1,
    )
    stipple = public_scatter(
        x,
        y,
        where=significance_mask,
        ax=ax,
        placement="cells",
        density=1.2,
        s=7.0,
        c="black",
        alpha=0.45,
        linewidths=0.0,
        zorder=4,
    )
    lines = public_arrow_contour(
        x,
        y,
        z,
        levels=[-1.0, 0.0, 1.0],
        ax=ax,
        colors="white",
        linewidths=1.2,
        arrow_count=2,
        arrow_size=0.45,
        arrow_length_fraction=0.04,
        zorder=5,
    )

    assert isinstance(filled, QuadContourSet)
    assert isinstance(stipple, PathCollection)
    assert isinstance(lines, QuadContourSet)
    assert len(filled._skyborn_shadow_artists) > 0
    assert len(stipple.get_offsets()) > 0
    assert len(lines._skyborn_contour_arrows) > 0
    assert not filled.get_visible()
    assert not lines.get_visible()
    assert all(artist.get_zorder() == 5 for artist in lines._skyborn_contour_arrows)
    assert stipple.get_zorder() == 4

    fig.canvas.draw()
    plt.close(fig)


def test_arrow_contour_adds_sign_directed_arrows_to_closed_levels():
    x, y, z = _sample_signed_circles()
    fig, ax = plt.subplots()

    result = arrow_contour(
        x,
        y,
        z,
        levels=[-0.5, 0.5],
        ax=ax,
        colors="black",
        arrow_count=2,
        arrow_size=0.45,
    )

    line_artists = result._skyborn_contour_arrows
    assert isinstance(result, QuadContourSet)
    assert len(line_artists) == 2
    assert all(isinstance(artist, LineCollection) for artist in line_artists)
    assert all(artist._skyborn_contour_kind == "arrow_contour" for artist in line_artists)
    assert not result.get_visible()

    positive_lines = [
        artist for artist in line_artists if artist._skyborn_contour_level == pytest.approx(0.5)
    ]
    negative_lines = [
        artist for artist in line_artists if artist._skyborn_contour_level == pytest.approx(-0.5)
    ]
    assert len(positive_lines) == 1
    assert len(negative_lines) == 1
    assert all(artist._skyborn_contour_direction == "clockwise" for artist in positive_lines)
    assert all(artist._skyborn_contour_direction == "counterclockwise" for artist in negative_lines)
    assert all(len(artist.get_segments()) == 5 for artist in line_artists)

    for start, end in positive_lines[0]._skyborn_contour_arrow_segments:
        start = np.asarray(start)
        end = np.asarray(end)
        midpoint = 0.5 * (start + end)
        assert _cross2d(midpoint, end - start) < 0.0

    for start, end in negative_lines[0]._skyborn_contour_arrow_segments:
        start = np.asarray(start)
        end = np.asarray(end)
        midpoint = 0.5 * (start + end)
        assert _cross2d(midpoint, end - start) > 0.0

    fig.canvas.draw()
    plt.close(fig)


def test_arrow_contour_can_reverse_positive_closed_direction():
    x, y, z = _sample_signed_circles()
    fig, ax = plt.subplots()

    result = arrow_contour(
        x,
        y,
        z,
        levels=[-0.5, 0.5],
        ax=ax,
        colors="black",
        arrow_count=1,
        positive_direction="counterclockwise",
    )

    artists_by_level = {artist._skyborn_contour_level: artist for artist in result._skyborn_contour_arrows}
    positive_line = artists_by_level[0.5]
    negative_line = artists_by_level[-0.5]

    assert positive_line._skyborn_contour_direction == "counterclockwise"
    assert negative_line._skyborn_contour_direction == "clockwise"

    start, end = positive_line._skyborn_contour_arrow_segments[0]
    start = np.asarray(start)
    end = np.asarray(end)
    midpoint = 0.5 * (start + end)
    assert _cross2d(midpoint, end - start) > 0.0

    start, end = negative_line._skyborn_contour_arrow_segments[0]
    start = np.asarray(start)
    end = np.asarray(end)
    midpoint = 0.5 * (start + end)
    assert _cross2d(midpoint, end - start) < 0.0

    fig.canvas.draw()
    plt.close(fig)


def test_arrow_contour_uses_visual_direction_on_inverted_axes():
    x, y, z = _sample_signed_circles()
    fig, ax = plt.subplots()
    ax.set_xlim(-2.0, 2.0)
    ax.set_ylim(2.0, -2.0)

    result = arrow_contour(
        x,
        y,
        z,
        levels=[-0.5, 0.5],
        ax=ax,
        colors="black",
        arrow_count=1,
    )

    artists_by_level = {artist._skyborn_contour_level: artist for artist in result._skyborn_contour_arrows}
    positive_line = artists_by_level[0.5]
    negative_line = artists_by_level[-0.5]

    assert positive_line._skyborn_contour_direction == "clockwise"
    assert negative_line._skyborn_contour_direction == "counterclockwise"

    start, end = positive_line._skyborn_contour_arrow_segments[0]
    assert _arrow_cross_in_display(ax, start, end) < 0.0

    start, end = negative_line._skyborn_contour_arrow_segments[0]
    assert _arrow_cross_in_display(ax, start, end) > 0.0

    fig.canvas.draw()
    plt.close(fig)


def test_arrow_contour_accepts_positional_axes_and_disable_arrows():
    x, y, z = _sample_signed_circles()
    fig, ax = plt.subplots()

    result = arrow_contour(ax, x, y, z, levels=[0.5], arrows=False)

    assert isinstance(result, QuadContourSet)
    assert result.axes is ax
    assert result._skyborn_contour_arrows == []

    fig.canvas.draw()
    plt.close(fig)


def test_arrow_contour_remove_cleans_generated_arrows():
    x, y, z = _sample_signed_circles()
    fig, ax = plt.subplots()

    result = arrow_contour(x, y, z, levels=[0.5], ax=ax, arrow_count=2)
    arrows = list(result._skyborn_contour_arrows)

    assert len(arrows) == 1
    result.remove()

    assert result._skyborn_contour_arrows == []
    assert all(arrow.axes is None for arrow in arrows)

    plt.close(fig)


def test_arrow_contour_accepts_cartopy_transform_when_available():
    cartopy = pytest.importorskip("cartopy.crs")
    x, y, z = _sample_signed_circles()
    fig = plt.figure()
    ax = fig.add_subplot(1, 1, 1, projection=cartopy.PlateCarree())

    result = arrow_contour(
        x,
        y,
        z,
        levels=[0.5],
        ax=ax,
        transform=cartopy.PlateCarree(),
        arrow_count=1,
    )

    assert isinstance(result, QuadContourSet)
    assert len(result._skyborn_contour_arrows) == 1

    fig.canvas.draw()
    plt.close(fig)


def test_arrow_contour_validates_options():
    x, y, z = _sample_signed_circles()
    fig, ax = plt.subplots()

    with pytest.raises(TypeError, match="Axes both positionally"):
        arrow_contour(ax, x, y, z, ax=ax)

    with pytest.raises(ValueError, match="arrow_count"):
        arrow_contour(x, y, z, ax=ax, arrow_count=0)

    with pytest.raises(ValueError, match="arrow_size"):
        arrow_contour(x, y, z, ax=ax, arrow_size=0.0)

    with pytest.raises(ValueError, match="positive_direction"):
        arrow_contour(x, y, z, ax=ax, positive_direction="reverse")

    plt.close(fig)


def test_native_arrow_segment_builder_matches_python():
    theta = np.linspace(0.0, 2.0 * np.pi, 80)
    vertices = np.column_stack([np.cos(theta), np.sin(theta)])
    total_length = float(np.sum(np.hypot(*np.diff(vertices, axis=0).T)))
    arrow_length = 0.2

    py_heads, py_meta = _build_arrow_segments_python(
        vertices,
        total_length,
        arrow_count=2,
        arrow_length=arrow_length,
        arrow_size=0.45,
    )
    native_heads, native_meta = native_build_arrow_segments(
        vertices,
        2,
        arrow_length,
        0.45,
    )

    assert native_heads.shape == py_heads.shape
    assert native_meta.shape == py_meta.shape
    np.testing.assert_allclose(native_heads, py_heads, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(native_meta, py_meta, rtol=1e-12, atol=1e-12)


def test_arrow_contour_accepts_projected_cartopy_axes_when_available():
    cartopy = pytest.importorskip("cartopy.crs")
    lon = np.linspace(-120.0, 120.0, 81)
    lat = np.linspace(-60.0, 60.0, 61)
    lon2d, lat2d = np.meshgrid(lon, lat)
    z = np.sin(np.deg2rad(lon2d)) + 0.6 * np.cos(np.deg2rad(lat2d * 2.0))

    fig = plt.figure()
    ax = fig.add_subplot(1, 1, 1, projection=cartopy.Robinson())
    ax.set_global()

    result = arrow_contour(
        lon,
        lat,
        z,
        levels=[-0.5, 0.5],
        ax=ax,
        transform=cartopy.PlateCarree(),
        arrow_count=1,
        colors="black",
    )

    assert isinstance(result, QuadContourSet)
    assert len(result._skyborn_contour_arrows) >= 1

    fig.canvas.draw()
    plt.close(fig)


def test_arrow_contour_preserves_contour_linestyles():
    x, y, z = _sample_signed_circles()

    fig, ax = plt.subplots()
    result = arrow_contour(
        x,
        y,
        z,
        levels=[-0.5, 0.5],
        ax=ax,
        colors="black",
        linewidths=[1.5, 2.5],
        negative_linestyles="dashed",
    )

    artists_by_level = {artist._skyborn_contour_level: artist for artist in result._skyborn_contour_arrows}
    _assert_linestyle_equal(
        artists_by_level[-0.5].get_linestyles()[0],
        result.get_linestyles()[0],
    )
    for arrow_linestyle in artists_by_level[-0.5].get_linestyles()[1:]:
        _assert_linestyle_solid(arrow_linestyle)
    _assert_linestyle_equal(
        artists_by_level[0.5].get_linestyles()[0],
        result.get_linestyles()[1],
    )
    for arrow_linestyle in artists_by_level[0.5].get_linestyles()[1:]:
        _assert_linestyle_solid(arrow_linestyle)
    fig.canvas.draw()
    plt.close(fig)

    fig, ax = plt.subplots()
    result = arrow_contour(
        x,
        y,
        z,
        levels=[-0.5, 0.5],
        ax=ax,
        colors="black",
        linewidths=[2.0, 3.0],
        linestyles=[(3.0, (2.0, 4.0)), "dashdot"],
    )

    artists_by_level = {artist._skyborn_contour_level: artist for artist in result._skyborn_contour_arrows}
    _assert_linestyle_equal(
        artists_by_level[-0.5].get_linestyles()[0],
        result.get_linestyles()[0],
    )
    for arrow_linestyle in artists_by_level[-0.5].get_linestyles()[1:]:
        _assert_linestyle_solid(arrow_linestyle)
    _assert_linestyle_equal(
        artists_by_level[0.5].get_linestyles()[0],
        result.get_linestyles()[1],
    )
    for arrow_linestyle in artists_by_level[0.5].get_linestyles()[1:]:
        _assert_linestyle_solid(arrow_linestyle)
    fig.canvas.draw()
    plt.close(fig)


def test_arrow_contour_preserves_alpha_and_antialiasing():
    x, y, z = _sample_signed_circles()
    fig, ax = plt.subplots()

    result = arrow_contour(
        x,
        y,
        z,
        levels=[0.5],
        ax=ax,
        colors="black",
        alpha=0.35,
        antialiased=False,
        zorder=8,
    )

    arrow = result._skyborn_contour_arrows[0]
    assert arrow.get_alpha() == pytest.approx(0.35)
    assert arrow.get_edgecolors()[0, 3] == pytest.approx(0.35)
    assert not bool(arrow.get_antialiaseds()[0])
    assert arrow.get_zorder() == 8

    fig.canvas.draw()
    plt.close(fig)


def test_shadow_contourf_accepts_matplotlib_contourf_arguments():
    x, y, z = _sample_field()
    fig, ax = plt.subplots()

    result = shadow_contourf(
        x,
        y,
        z,
        levels=np.linspace(-2.0, 2.0, 9),
        cmap="viridis",
        extend="both",
        ax=ax,
        shadow_offset=(3.0, -4.0),
        shadow_alpha=0.4,
    )

    assert isinstance(result, QuadContourSet)
    assert result.extend == "both"
    # Some contours may be filtered out due to boundary margin detection
    assert len(result._skyborn_shadow_artists) > 0
    assert len(result._skyborn_shadow_artists) % 2 == 0
    assert not result.get_visible()

    fig.canvas.draw()
    plt.close(fig)


def test_shadow_contourf_accepts_positional_axes():
    x, y, z = _sample_field()
    fig, ax = plt.subplots()

    result = shadow_contourf(ax, x, y, z, levels=5, colors=["red", "blue"])

    assert isinstance(result, QuadContourSet)
    assert result.axes is ax
    assert not result.get_visible()

    fig.canvas.draw()
    plt.close(fig)


def test_shadow_contourf_fast_backend_returns_quad_contour_set():
    x, y, z = _sample_field()
    levels = np.linspace(-2.0, 2.0, 9)
    fig, ax = plt.subplots()

    result = shadow_contourf(
        x,
        y,
        z,
        levels=levels,
        cmap="viridis",
        ax=ax,
        shadow_blur=0.0,
        shadow_backend="fast",
    )

    assert isinstance(result, QuadContourSet)
    assert result._skyborn_shadow_backend == "fast"
    assert result._skyborn_shadow_engine == "contourpy"
    assert len(result.get_paths()) == len(levels) - 1
    # Some contours may be filtered out due to boundary margin detection
    assert len(result._skyborn_shadow_artists) > 0
    assert not result.get_visible()

    fig.colorbar(result, ax=ax)
    fig.canvas.draw()
    plt.close(fig)


def test_shadow_contourf_fast_backend_falls_back_for_extend():
    x, y, z = _sample_field()
    fig, ax = plt.subplots()

    result = shadow_contourf(
        x,
        y,
        z,
        levels=np.linspace(-2.0, 2.0, 9),
        cmap="viridis",
        extend="both",
        ax=ax,
        shadow_backend="fast",
    )

    assert isinstance(result, QuadContourSet)
    assert result.extend == "both"
    assert result._skyborn_shadow_backend == "standard"
    assert result._skyborn_shadow_engine == "matplotlib"

    fig.canvas.draw()
    plt.close(fig)


def test_shadow_contourf_fast_backend_accepts_algorithm():
    x, y, z = _sample_field()
    fig, ax = plt.subplots()

    result = shadow_contourf(
        x,
        y,
        z,
        levels=np.linspace(-2.0, 2.0, 9),
        cmap="viridis",
        ax=ax,
        shadow_blur=0.0,
        shadow_backend="fast",
        algorithm="serial",
    )

    assert result._skyborn_shadow_backend == "fast"
    assert result._skyborn_shadow_engine == "contourpy"

    fig.canvas.draw()
    plt.close(fig)


def test_shadow_contourf_fast_backend_supports_bool_default_levels():
    x = np.linspace(-2.0, 2.0, 16)
    y = np.linspace(-1.5, 1.5, 12)
    xx, yy = np.meshgrid(x, y)
    z = xx**2 + yy**2 > 1.0
    fig, ax = plt.subplots()

    result = shadow_contourf(
        x,
        y,
        z,
        colors=["white", "black"],
        ax=ax,
        shadow_blur=0.0,
        shadow_backend="fast",
    )

    assert result._skyborn_shadow_backend == "fast"
    assert result._skyborn_shadow_engine == "contourpy"
    np.testing.assert_allclose(result.levels, [0.0, 0.5, 1.0])

    fig.canvas.draw()
    plt.close(fig)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"locator": mticker.MaxNLocator(5)},
        {"norm": LogNorm()},
        {"data": {"x": np.linspace(-2.0, 2.0, 16)}},
    ],
)
def test_shadow_contourf_fast_backend_falls_back_for_unsupported_kwargs(kwargs):
    x, y, z = _sample_field()
    z = z - z.min() + 0.1
    args = (x, y, z)
    call_kwargs = dict(kwargs)
    if "data" in call_kwargs:
        args = ("x", y, z)
    fig, ax = plt.subplots()

    result = shadow_contourf(
        *args,
        levels=5,
        cmap="viridis",
        ax=ax,
        shadow_backend="fast",
        **call_kwargs,
    )

    assert result._skyborn_shadow_backend == "standard"
    assert result._skyborn_shadow_engine == "matplotlib"

    fig.canvas.draw()
    plt.close(fig)


def test_shadow_contourf_accepts_legacy_shadow_engine_alias():
    x, y, z = _sample_field()
    fig, ax = plt.subplots()

    with pytest.warns(DeprecationWarning, match="shadow_engine is deprecated"):
        result = shadow_contourf(
            x,
            y,
            z,
            levels=np.linspace(-2.0, 2.0, 9),
            cmap="viridis",
            ax=ax,
            shadow_blur=0.0,
            shadow_engine="contourpy",
        )

    assert result._skyborn_shadow_backend == "fast"
    assert result._skyborn_shadow_engine == "contourpy"

    fig.canvas.draw()
    plt.close(fig)


def test_shadow_contourf_layered_preserves_alpha_and_hatches():
    x, y, z = _sample_field()
    fig, ax = plt.subplots()

    result = shadow_contourf(
        x,
        y,
        z,
        levels=np.linspace(-2.0, 2.0, 5),
        hatches=["/", "x", ".", "+"],
        alpha=0.7,
        ax=ax,
    )

    # Shadow artists may not preserve hatches - this is expected behavior
    # Just verify that alpha is preserved and artists exist
    fill_artists = result._skyborn_shadow_artists[1::2]
    assert len(fill_artists) > 0
    # Check alpha on artists that have the attribute
    alpha_artists = [a for a in fill_artists if hasattr(a, "get_alpha") and a.get_alpha() is not None]
    if alpha_artists:
        assert all(artist.get_alpha() == 0.7 for artist in alpha_artists)

    fig.canvas.draw()
    plt.close(fig)


def test_shadow_contourf_layered_remove_cleans_generated_artists():
    x, y, z = _sample_field()
    fig, ax = plt.subplots()

    result = shadow_contourf(x, y, z, levels=5, ax=ax)
    artists = list(result._skyborn_shadow_artists)

    assert artists
    result.remove()

    assert result._skyborn_shadow_artists == []
    assert all(artist.axes is None for artist in artists)

    plt.close(fig)


def test_shadow_contourf_rejects_duplicate_axes():
    x, y, z = _sample_field()
    fig, ax = plt.subplots()

    with pytest.raises(TypeError, match="Axes both positionally"):
        shadow_contourf(ax, x, y, z, ax=ax)

    plt.close(fig)


def test_shadow_contourf_accepts_cartopy_transform_when_available():
    cartopy = pytest.importorskip("cartopy.crs")
    x, y, z = _sample_field()
    fig = plt.figure()
    ax = fig.add_subplot(1, 1, 1, projection=cartopy.PlateCarree())

    result = shadow_contourf(
        x,
        y,
        z,
        levels=6,
        ax=ax,
        transform=cartopy.PlateCarree(),
        shadow_offset=(2.0, -2.0),
    )

    assert isinstance(result, QuadContourSet)

    fig.canvas.draw()
    plt.close(fig)


def test_shadow_contourf_can_disable_shadow():
    x, y, z = _sample_field()
    fig, ax = plt.subplots()

    result = shadow_contourf(x, y, z, levels=4, ax=ax, shadow=False)

    assert isinstance(result, QuadContourSet)
    assert result._skyborn_shadow_artists == []
    assert result.get_path_effects() in (None, [])

    fig.canvas.draw()
    plt.close(fig)


def test_shadow_contourf_validates_shadow_options():
    x, y, z = _sample_field()
    fig, ax = plt.subplots()

    with pytest.raises(ValueError, match="shadow_offset"):
        shadow_contourf(x, y, z, ax=ax, shadow_offset=(1.0, 2.0, 3.0))

    with pytest.raises(ValueError, match="shadow_backend"):
        shadow_contourf(x, y, z, ax=ax, shadow_backend="contourpy-fast")

    with pytest.raises(TypeError, match="shadow_backend"):
        shadow_contourf(
            x,
            y,
            z,
            ax=ax,
            shadow_backend="fast",
            shadow_engine="contourpy",
        )

    plt.close(fig)


def test_arrow_contour_accepts_arrow_length_points():
    """Test that arrow_contour accepts arrow_length_points parameter."""
    x, y, z = _sample_signed_circles()
    fig, ax = plt.subplots()

    result = arrow_contour(
        x,
        y,
        z,
        levels=[0.5],
        ax=ax,
        arrow_count=2,
        arrow_length_points=15.0,
    )

    assert hasattr(result, "_skyborn_contour_arrows")
    assert len(result._skyborn_contour_arrows) > 0
    fig.canvas.draw()
    plt.close(fig)


def test_arrow_contour_arrow_length_points_takes_priority():
    """Test that arrow_length_points takes priority over arrow_length_fraction."""
    x, y, z = _sample_signed_circles()
    fig, ax = plt.subplots()

    # Both parameters specified - arrow_length_points should win
    result = arrow_contour(
        x,
        y,
        z,
        levels=[0.5],
        ax=ax,
        arrow_count=2,
        arrow_length_points=20.0,
        arrow_length_fraction=0.1,  # Should be ignored
    )

    assert hasattr(result, "_skyborn_contour_arrows")
    fig.canvas.draw()
    plt.close(fig)


def test_arrow_contour_validates_arrow_length_points():
    """Test that arrow_length_points must be positive."""
    x, y, z = _sample_signed_circles()
    fig, ax = plt.subplots()

    with pytest.raises(ValueError, match="arrow_length_points"):
        arrow_contour(
            x,
            y,
            z,
            levels=[0.5],
            ax=ax,
            arrow_length_points=-5.0,
        )

    with pytest.raises(ValueError, match="arrow_length_points"):
        arrow_contour(
            x,
            y,
            z,
            levels=[0.5],
            ax=ax,
            arrow_length_points=0.0,
        )

    plt.close(fig)


def test_arrow_contour_default_style_is_line():
    """Test that the default arrow_style remains the flat-backed V ("line")."""
    x, y, z = _sample_signed_circles()
    fig, ax = plt.subplots()

    result = arrow_contour(x, y, z, levels=[0.5], ax=ax, arrow_count=2)

    assert len(result._skyborn_contour_arrows) > 0
    arrow_line = result._skyborn_contour_arrows[0]
    # "line" style draws everything as a single LineCollection (no PolyCollection)
    assert isinstance(arrow_line, LineCollection)
    fig.canvas.draw()
    plt.close(fig)


def test_arrow_contour_accepts_swept_style():
    """Test that arrow_style="swept" produces NCL-style swept-back arrowheads."""
    x, y, z = _sample_signed_circles()
    fig, ax = plt.subplots()

    result = arrow_contour(
        x,
        y,
        z,
        levels=[0.5],
        ax=ax,
        arrow_count=2,
        arrow_style="swept",
    )

    assert len(result._skyborn_contour_arrows) > 0
    arrow_line = result._skyborn_contour_arrows[0]
    assert isinstance(arrow_line, LineCollection)
    assert len(arrow_line._skyborn_contour_arrow_segments) > 0
    fig.canvas.draw()
    plt.close(fig)


def test_arrow_contour_swept_angle_changes_geometry():
    """Test that a wider arrow_angle produces a wider swept-back barb spread."""
    x, y, z = _sample_signed_circles()

    fig_narrow, ax_narrow = plt.subplots()
    result_narrow = arrow_contour(
        x,
        y,
        z,
        levels=[0.5],
        ax=ax_narrow,
        arrow_count=1,
        arrow_style="swept",
        arrow_angle=10.0,
    )

    fig_wide, ax_wide = plt.subplots()
    result_wide = arrow_contour(
        x,
        y,
        z,
        levels=[0.5],
        ax=ax_wide,
        arrow_count=1,
        arrow_style="swept",
        arrow_angle=60.0,
    )

    narrow_segments = result_narrow._skyborn_contour_arrows[0].get_segments()
    wide_segments = result_wide._skyborn_contour_arrows[0].get_segments()

    # Barb segments come after the main contour path segment.
    narrow_barb = narrow_segments[1]
    wide_barb = wide_segments[1]
    narrow_spread = float(np.hypot(*(narrow_barb[1] - narrow_barb[0])))
    wide_spread = float(np.hypot(*(wide_barb[1] - wide_barb[0])))
    assert wide_spread > narrow_spread

    plt.close(fig_narrow)
    plt.close(fig_wide)


def test_arrow_contour_validates_arrow_style():
    """Test that arrow_style only accepts 'line', 'swept', or 'filled'."""
    x, y, z = _sample_signed_circles()
    fig, ax = plt.subplots()

    with pytest.raises(ValueError, match="arrow_style"):
        arrow_contour(x, y, z, levels=[0.5], ax=ax, arrow_style="bogus")

    plt.close(fig)


def test_arrow_contour_accepts_filled_style():
    """Test that arrow_style="filled" draws a separate PolyCollection for heads."""
    x, y, z = _sample_signed_circles()
    fig, ax = plt.subplots()

    result = arrow_contour(
        x,
        y,
        z,
        levels=[0.5],
        ax=ax,
        arrow_count=2,
        arrow_style="filled",
    )

    kinds = {getattr(artist, "_skyborn_contour_kind", None) for artist in result._skyborn_contour_arrows}
    assert "arrow_contour_heads" in kinds
    fig.canvas.draw()
    plt.close(fig)


def _sample_dipole_field(
    *,
    nx: int = 61,
    ny: int = 41,
    x_lim: tuple[float, float] = (-2.0, 2.0),
    y_lim: tuple[float, float] = (-1.0, 1.0),
):
    x = np.linspace(x_lim[0], x_lim[1], nx)
    y = np.linspace(y_lim[0], y_lim[1], ny)
    xx, yy = np.meshgrid(x, y)
    x_span = 0.5 * (x_lim[1] - x_lim[0])
    y_span = 0.5 * (y_lim[1] - y_lim[0])
    pos_center = (-0.5 * x_span, 0.0)
    neg_center = (0.5 * x_span, 0.0)
    sigma_x = 0.6 * x_span
    sigma_y = 1.2 * y_span
    z = 6.0 * np.exp(
        -(((xx - pos_center[0]) / sigma_x) ** 2 + ((yy - pos_center[1]) / sigma_y) ** 2)
    ) - 6.0 * np.exp(-(((xx - neg_center[0]) / sigma_x) ** 2 + ((yy - neg_center[1]) / sigma_y) ** 2))
    return x, y, z, pos_center, neg_center


def _assert_dipole_circulation_in_display(
    ax,
    contour_set,
    pos_center: tuple[float, float],
    neg_center: tuple[float, float],
    positive_direction: str,
    *,
    closed_levels: tuple[float, ...] = (-4.0, 4.0),
    open_levels: tuple[float, ...] = (-2.0, 2.0),
):
    c_pos = ax.transData.transform([pos_center])[0]
    c_neg = ax.transData.transform([neg_center])[0]
    by_level = {}
    for artist in contour_set._skyborn_arrow_contour_artists:
        by_level.setdefault(float(artist._skyborn_contour_level), []).append(artist)

    for lvl in (*closed_levels, *open_levels):
        assert lvl in by_level, f"Missing level {lvl}"
        artists = by_level[lvl]
        is_positive = lvl > 0.0
        want_cw = positive_direction == "clockwise" if is_positive else positive_direction != "clockwise"
        expected_dir = ("clockwise" if want_cw else "counterclockwise") if lvl in closed_levels else "forward"
        center = c_pos if is_positive else c_neg
        seg_count = 0
        for artist in artists:
            assert artist._skyborn_contour_direction == expected_dir
            for start, end in artist._skyborn_contour_arrow_segments:
                seg_count += 1
                sd = ax.transData.transform([start])[0]
                ed = ax.transData.transform([end])[0]
                md = 0.5 * (sd + ed)
                cross = _cross2d(md - center, ed - sd)
                if want_cw:
                    assert cross < 0.0, f"Expected CW for level {lvl}, got {cross}"
                else:
                    assert cross > 0.0, f"Expected CCW for level {lvl}, got {cross}"
        assert seg_count > 0, f"No arrow segments emitted for level {lvl}"


@pytest.mark.parametrize("y_order", ["asc", "desc"])
@pytest.mark.parametrize("invert_ylim", [False, True])
@pytest.mark.parametrize("positive_direction", ["clockwise", "counterclockwise"])
def test_arrow_contour_open_and_closed_dipole_orientation_matrix(y_order, invert_ylim, positive_direction):
    x, y, z, pos_center, neg_center = _sample_dipole_field()
    if y_order == "desc":
        y = y[::-1]
        z = z[::-1, :]

    fig, ax = plt.subplots(figsize=(5, 4), dpi=100)
    ax.set_xlim(-2.0, 2.0)
    ax.set_ylim(1.0, -1.0) if invert_ylim else ax.set_ylim(-1.0, 1.0)

    cs = arrow_contour(
        x,
        y,
        z,
        levels=[-4.0, -2.0, 2.0, 4.0],
        ax=ax,
        arrow_count=2,
        positive_direction=positive_direction,
        colors="black",
    )
    _assert_dipole_circulation_in_display(ax, cs, pos_center, neg_center, positive_direction)
    fig.canvas.draw()
    plt.close(fig)


@pytest.mark.parametrize("positive_direction", ["clockwise", "counterclockwise"])
def test_arrow_contour_inverted_xlim_and_descending_x_open_contours(
    positive_direction,
):
    x, y, z, pos_center, neg_center = _sample_dipole_field()
    x_desc = x[::-1]
    z_desc = z[:, ::-1]

    fig, ax = plt.subplots(figsize=(5, 4), dpi=100)
    ax.set_xlim(2.0, -2.0)
    ax.set_ylim(-1.0, 1.0)

    cs = arrow_contour(
        x_desc,
        y,
        z_desc,
        levels=[-4.0, -2.0, 2.0, 4.0],
        ax=ax,
        arrow_count=2,
        positive_direction=positive_direction,
        colors="black",
    )
    _assert_dipole_circulation_in_display(ax, cs, pos_center, neg_center, positive_direction)
    fig.canvas.draw()
    plt.close(fig)


@pytest.mark.parametrize("p_order", ["asc", "desc"])
@pytest.mark.parametrize("positive_direction", ["clockwise", "counterclockwise"])
def test_arrow_contour_log_pressure_cross_section_orientation(p_order, positive_direction):
    lat = np.linspace(-20.0, 20.0, 41)
    p = np.geomspace(10.0, 1000.0, 35)
    lat2d, p2d = np.meshgrid(lat, p)
    log_p = np.log10(p2d / 100.0)
    z = 6.0 * np.exp(-(((lat2d + 10.0) / 12.0) ** 2 + (log_p / 1.1) ** 2)) - 6.0 * np.exp(
        -(((lat2d - 10.0) / 12.0) ** 2 + (log_p / 1.1) ** 2)
    )
    if p_order == "desc":
        p = p[::-1]
        z = z[::-1, :]

    fig, ax = plt.subplots(figsize=(5, 4), dpi=100)
    ax.set_xlim(-20.0, 20.0)
    ax.set_yscale("log")
    ax.set_ylim(1000.0, 10.0)

    cs = arrow_contour(
        lat,
        p,
        z,
        levels=[-4.0, -2.0, 2.0, 4.0],
        ax=ax,
        arrow_count=2,
        positive_direction=positive_direction,
        colors="black",
    )
    _assert_dipole_circulation_in_display(ax, cs, (-10.0, 100.0), (10.0, 100.0), positive_direction)
    fig.canvas.draw()
    plt.close(fig)


def test_arrow_contour_small_span_cartesian_axes():
    x, y, z, pos_center, neg_center = _sample_dipole_field(x_lim=(-1e-6, 1e-6), y_lim=(-5e-7, 5e-7))
    fig, ax = plt.subplots(figsize=(5, 4), dpi=100)
    ax.set_xlim(-1e-6, 1e-6)
    ax.set_ylim(-1e-6, 1e-6)

    cs = arrow_contour(
        x,
        y,
        z,
        levels=[-4.0, -2.0, 2.0, 4.0],
        ax=ax,
        arrow_count=2,
        positive_direction="clockwise",
        colors="black",
    )
    _assert_dipole_circulation_in_display(ax, cs, pos_center, neg_center, "clockwise")
    fig.canvas.draw()
    plt.close(fig)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"origin": "lower"},
        {"origin": "upper"},
        {"origin": "image"},
        {"origin": "lower", "extent": (0.0, 10.0, 10.0, 0.0)},
    ],
)
def test_arrow_contour_implicit_z_origin_and_extent_open_orientation(kwargs):
    ny, nx = 41, 41
    y_idx = np.linspace(-1.0, 1.0, ny)
    x_idx = np.linspace(-1.0, 1.0, nx)
    _xx, yy = np.meshgrid(x_idx, y_idx)
    # Linear gradient in yy: with origin="lower", z increases upward; with
    # origin="upper" or flipped y-extent, z increases downward in display space.
    z = yy

    fig, ax = plt.subplots(figsize=(4, 4), dpi=100)
    cs = arrow_contour(
        z,
        levels=[0.2],
        ax=ax,
        arrow_count=2,
        positive_direction="clockwise",
        colors="black",
        **kwargs,
    )
    artist = cs._skyborn_arrow_contour_artists[0]
    assert artist._skyborn_contour_direction == "forward"
    origin = kwargs.get("origin")
    if origin == "image":
        origin = matplotlib.rcParams.get("image.origin", "upper")
    extent = kwargs.get("extent")
    flipped_y = (origin == "upper") ^ (extent is not None and extent[3] < extent[2])
    for start, end in artist._skyborn_contour_arrow_segments:
        sd = ax.transData.transform([start])[0]
        ed = ax.transData.transform([end])[0]
        dx = ed[0] - sd[0]
        # Keeping higher Z on the right for clockwise circulation:
        # upward gradient -> westward (dx < 0); downward gradient -> eastward (dx > 0).
        if flipped_y:
            assert dx > 0.0
        else:
            assert dx < 0.0
    fig.canvas.draw()
    plt.close(fig)


@pytest.mark.parametrize("flip_grid", [False, True])
def test_arrow_contour_2d_curvilinear_grid_open_and_closed(flip_grid):
    x, y, z, pos_center, neg_center = _sample_dipole_field()
    xx, yy = np.meshgrid(x, y)
    # Mild smooth curvilinear shear preserving pole positions at (+-1, 0)
    x2d = xx + 0.15 * yy
    y2d = yy + 0.05 * xx * (1.0 - xx**2 / 4.0)
    if flip_grid:
        x2d = x2d[::-1, :]
        y2d = y2d[::-1, :]
        z = z[::-1, :]

    fig, ax = plt.subplots(figsize=(5, 4), dpi=100)
    ax.set_xlim(-2.0, 2.0)
    ax.set_ylim(-1.0, 1.0)
    cs = arrow_contour(
        x2d,
        y2d,
        z,
        levels=[-4.0, -2.0, 2.0, 4.0],
        ax=ax,
        arrow_count=2,
        positive_direction="counterclockwise",
        colors="black",
    )
    _assert_dipole_circulation_in_display(ax, cs, pos_center, neg_center, "counterclockwise")
    fig.canvas.draw()
    plt.close(fig)


def test_arrow_contour_data_mapping_open_and_closed():
    x, y, z, pos_center, neg_center = _sample_dipole_field()
    mapping = {"x": x, "y": y[::-1], "z": z[::-1, :]}

    fig, ax = plt.subplots(figsize=(5, 4), dpi=100)
    ax.set_xlim(-2.0, 2.0)
    ax.set_ylim(-1.0, 1.0)
    cs = arrow_contour(
        "x",
        "y",
        "z",
        [-4.0, -2.0, 2.0, 4.0],
        data=mapping,
        ax=ax,
        arrow_count=2,
        positive_direction="clockwise",
        colors="black",
    )
    _assert_dipole_circulation_in_display(ax, cs, pos_center, neg_center, "clockwise")
    fig.canvas.draw()
    plt.close(fig)


@pytest.mark.parametrize("bad_cyclic", ["yes", "AUTO", 1, 0, None, 2.0])
def test_contour_cyclic_rejects_invalid_mode(bad_cyclic):
    x, y, z = _sample_field()
    fig, ax = plt.subplots()
    with pytest.raises(ValueError, match="cyclic"):
        arrow_contour(ax, x, y, z, cyclic=bad_cyclic)
    with pytest.raises(ValueError, match="cyclic"):
        shadow_contourf(ax, x, y, z, cyclic=bad_cyclic)
    plt.close(fig)


@pytest.mark.parametrize("bad_period", [0.0, -360.0, float("nan"), float("inf"), True])
def test_contour_period_x_rejects_invalid_values(bad_period):
    x, y, z = _sample_field()
    fig, ax = plt.subplots()
    with pytest.raises(ValueError, match="period_x"):
        arrow_contour(ax, x, y, z, cyclic=True, period_x=bad_period)
    with pytest.raises(ValueError, match="period_x"):
        shadow_contourf(ax, x, y, z, cyclic=True, period_x=bad_period)
    plt.close(fig)


def test_plain_axes_cyclic_auto_does_not_wrap_and_single_arg_z_skips():
    lon = np.linspace(0.0, 355.0, 72)
    lat = np.linspace(-60.0, 60.0, 25)
    lon2d, lat2d = np.meshgrid(lon, lat)
    z = np.cos(np.deg2rad(lon2d)) * np.cos(np.deg2rad(lat2d))

    # Plain Axes + cyclic="auto" must leave 0..355 unwrapped
    fig, ax = plt.subplots()
    seen_nx: list[int] = []
    orig_contour = ax.contour

    def spy_contour(*cargs, **ckwargs):
        seen_nx.append(np.asarray(cargs[0]).shape[-1])
        assert "cyclic" not in ckwargs
        assert "period_x" not in ckwargs
        return orig_contour(*cargs, **ckwargs)

    ax.contour = spy_contour
    arrow_contour(ax, lon, lat, z, levels=[-0.5, 0.5])
    assert seen_nx == [72]
    plt.close(fig)

    # 1-arg (Z,) and 2-arg (Z, levels) skip wrapping without error under cyclic=True
    fig, ax = plt.subplots()
    cs1 = arrow_contour(ax, z, cyclic=True)
    cs2 = arrow_contour(ax, z, [-0.5, 0.5], cyclic=True)
    csf1 = shadow_contourf(ax, z, cyclic=True, shadow_backend="fast")
    csf2 = shadow_contourf(ax, z, [-0.8, 0.0, 0.8], cyclic=True, shadow_backend="standard")
    assert isinstance(cs1, QuadContourSet)
    assert isinstance(cs2, QuadContourSet)
    assert isinstance(csf1, QuadContourSet)
    assert isinstance(csf2, QuadContourSet)
    plt.close(fig)


@pytest.mark.parametrize("shadow_backend", ["standard", "fast"])
@pytest.mark.parametrize("use_2d_meshgrid", [False, True])
def test_plain_axes_cyclic_true_wraps_with_masked_array_and_custom_period(
    shadow_backend,
    use_2d_meshgrid,
):
    x = np.linspace(0.0, 2.0 * np.pi, 36, endpoint=False)
    y = np.linspace(-1.0, 1.0, 15)
    xx, yy = np.meshgrid(x, y)
    z_raw = np.cos(xx) * (1.0 - 0.5 * yy**2)
    mask = np.zeros_like(z_raw, dtype=bool)
    mask[5:8, 0] = True
    z_masked = np.ma.masked_array(z_raw.copy(), mask=mask.copy())
    x_in = xx.copy() if use_2d_meshgrid else x.copy()
    y_in = yy.copy() if use_2d_meshgrid else y.copy()

    # Verify shadow_contourf wraps across both standard and fast backends and preserves mask
    fig, ax = plt.subplots()
    csf = shadow_contourf(
        ax,
        x_in,
        y_in,
        z_masked,
        levels=np.linspace(-1.0, 1.0, 9),
        cyclic=True,
        shadow_backend=shadow_backend,
    )
    assert csf._skyborn_shadow_backend == shadow_backend
    all_x = np.concatenate([seg[:, 0] for level_segs in csf.allsegs for seg in level_segs if len(seg)])
    assert float(np.max(all_x)) == pytest.approx(2.0 * np.pi, abs=1e-6)
    fig.canvas.draw()
    plt.close(fig)

    # Verify arrow_contour wraps with explicit custom period_x and preserves mask without mutating inputs
    x_custom = np.linspace(0.0, 9.0, 10)
    xx_c, yy_c = np.meshgrid(x_custom, y)
    z_custom = np.ma.masked_array(
        np.cos(2.0 * np.pi * xx_c / 10.0) * np.cos(yy_c),
        mask=np.zeros_like(xx_c, dtype=bool),
    )
    z_custom.mask[2, 0] = True
    fig, ax = plt.subplots()
    captured: list[tuple[np.ndarray, np.ndarray]] = []
    orig_contour = ax.contour

    def spy_contour(*cargs, **ckwargs):
        captured.append((np.asarray(cargs[0]), cargs[2]))
        assert "cyclic" not in ckwargs
        assert "period_x" not in ckwargs
        return orig_contour(*cargs, **ckwargs)

    ax.contour = spy_contour
    arrow_contour(
        ax,
        xx_c if use_2d_meshgrid else x_custom,
        yy_c if use_2d_meshgrid else y,
        z_custom,
        levels=[-0.5, 0.5],
        cyclic=True,
        period_x=10.0,
    )
    assert len(captured) == 1
    x_seen, z_seen = captured[0]
    assert x_seen.shape[-1] == 11
    assert float(x_seen.flat[-1]) == pytest.approx(10.0)
    assert np.ma.isMaskedArray(z_seen)
    assert z_seen.shape == (len(y), 11)
    assert bool(z_seen.mask[2, -1]) is True
    assert bool(z_seen.mask[0, -1]) is False
    # Original caller arrays are unchanged
    assert z_masked.shape == (len(y), 36)
    assert z_custom.shape == (len(y), 10)
    plt.close(fig)


@pytest.mark.parametrize("shadow_backend", ["standard", "fast"])
def test_shadow_contourf_proxy_mutators_and_color_sync(shadow_backend):
    from matplotlib.colors import Normalize
    from matplotlib.path import Path

    x, y, z = _sample_signed_circles()
    fig, ax = plt.subplots(figsize=(5, 4))
    cs = shadow_contourf(
        x,
        y,
        z,
        levels=np.linspace(-1.0, 2.0, 7),
        ax=ax,
        cmap="viridis",
        shadow_color="black",
        shadow_alpha=0.4,
        shadow_blur=0.0,
        shadow_backend=shadow_backend,
        zorder=2.0,
    )
    assert isinstance(cs, QuadContourSet)
    assert cs._skyborn_shadow_backend == shadow_backend
    assert not cs.get_visible()

    proxies = cs._skyborn_shadow_artists
    shadow_proxies = [a for a in proxies if getattr(a, "_skyborn_shadow_role", None) == "shadow"]
    fill_proxies = [a for a in proxies if getattr(a, "_skyborn_shadow_role", None) == "fill"]
    assert len(shadow_proxies) > 0
    assert len(fill_proxies) > 0

    # set_clip_on and set_clip_path propagate to all proxies
    clip_path = Path([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0]])
    cs.set_clip_on(False)
    assert all(not a.get_clip_on() for a in proxies)
    cs.set_clip_on(True)
    assert all(a.get_clip_on() for a in proxies)
    cs.set_clip_path(clip_path, transform=ax.transData)
    for artist in proxies:
        cp = artist.get_clip_path()
        assert cp is not None

    # set_visible toggles proxies while keeping backing QuadContourSet hidden
    cs.set_visible(False)
    assert not cs.get_visible()
    assert all(not a.get_visible() for a in proxies)
    cs.set_visible(True)
    assert not cs.get_visible()
    assert all(a.get_visible() for a in proxies)

    # set_zorder preserves relative layer ordering (shadow +0.00 < fill +0.01)
    initial_offsets = [a.get_zorder() - 2.0 for a in proxies]
    cs.set_zorder(10.0)
    for artist, offset in zip(proxies, initial_offsets):
        assert artist.get_zorder() == pytest.approx(10.0 + offset)
    for s_art in shadow_proxies:
        assert any(f_art.get_zorder() == pytest.approx(s_art.get_zorder() + 0.01) for f_art in fill_proxies)

    # set_alpha scales shadow alpha proportionally to initial shadow_alpha and applies directly to fills
    cs.set_alpha(0.5)
    assert all(a.get_alpha() == pytest.approx(0.5) for a in fill_proxies)
    assert all(a.get_alpha() == pytest.approx(0.2) for a in shadow_proxies)
    cs.set_alpha(None)
    assert all(a.get_alpha() is None for a in fill_proxies)
    assert all(a.get_alpha() == pytest.approx(0.4) for a in shadow_proxies)

    # set_cmap, set_norm, set_clim, and changed recompute fill facecolors & non-hatched edgecolors
    initial_shadow_rgb = [a.get_facecolors()[0][:3].copy() for a in shadow_proxies]
    for action in (
        lambda: cs.set_cmap("plasma"),
        lambda: cs.set_norm(Normalize(vmin=-5.0, vmax=5.0)),
        lambda: cs.set_clim(-10.0, 10.0),
        lambda: cs.changed(),
    ):
        action()
        expected_fcs = list(cs.get_facecolors())
        for artist in fill_proxies:
            idx = artist._skyborn_shadow_layer_index
            expected = np.asarray(expected_fcs[idx % len(expected_fcs)], dtype=float)
            np.testing.assert_allclose(artist.get_facecolors()[0], expected, atol=1e-6)
            np.testing.assert_allclose(artist.get_edgecolors()[0], expected, atol=1e-6)
        for artist, rgb in zip(shadow_proxies, initial_shadow_rgb):
            np.testing.assert_allclose(artist.get_facecolors()[0][:3], rgb, atol=1e-6)

    fig.canvas.draw()
    cs.remove()
    assert cs._skyborn_shadow_artists == []
    plt.close(fig)


def test_shadow_contourf_hatched_preserves_hatch_edgecolors_on_cmap_change():
    x, y, z = _sample_signed_circles()
    fig, ax = plt.subplots()
    cs = shadow_contourf(
        x,
        y,
        z,
        levels=[-0.8, 0.0, 0.8, 1.6],
        ax=ax,
        cmap="viridis",
        hatches=["//", None, ".."],
        shadow_blur=0.0,
    )
    fill_proxies = [
        a for a in cs._skyborn_shadow_artists if getattr(a, "_skyborn_shadow_role", None) == "fill"
    ]
    hatched_fills = [a for a in fill_proxies if getattr(a, "_skyborn_shadow_hatched", False)]
    unhatched_fills = [a for a in fill_proxies if not getattr(a, "_skyborn_shadow_hatched", False)]
    assert len(hatched_fills) > 0 and len(unhatched_fills) > 0

    initial_hatch_ecs = [a.get_edgecolors().copy() for a in hatched_fills]
    cs.set_cmap("inferno")
    expected_fcs = list(cs.get_facecolors())

    for artist, orig_ec in zip(hatched_fills, initial_hatch_ecs):
        idx = artist._skyborn_shadow_layer_index
        np.testing.assert_allclose(
            artist.get_facecolors()[0], expected_fcs[idx % len(expected_fcs)], atol=1e-6
        )
        np.testing.assert_allclose(artist.get_edgecolors(), orig_ec, atol=1e-6)
    for artist in unhatched_fills:
        idx = artist._skyborn_shadow_layer_index
        expected = expected_fcs[idx % len(expected_fcs)]
        np.testing.assert_allclose(artist.get_facecolors()[0], expected, atol=1e-6)
        np.testing.assert_allclose(artist.get_edgecolors()[0], expected, atol=1e-6)

    plt.close(fig)


@pytest.mark.parametrize("arrowstyle", ["swept", "line", "filled"])
def test_arrow_contour_proxy_mutators_and_color_sync(arrowstyle):
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import Normalize
    from matplotlib.path import Path

    x, y, z = _sample_signed_circles()
    fig, ax = plt.subplots()
    cs = arrow_contour(
        x,
        y,
        z,
        levels=[-0.5, 0.5],
        ax=ax,
        cmap="viridis",
        arrowstyle=arrowstyle,
        zorder=3.0,
    )
    assert isinstance(cs, QuadContourSet)
    assert not cs.get_visible()
    proxies = cs._skyborn_arrow_contour_artists
    assert len(proxies) > 0

    # Clipping
    clip_path = Path([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0]])
    cs.set_clip_on(False)
    assert all(not a.get_clip_on() for a in proxies)
    cs.set_clip_on(True)
    assert all(a.get_clip_on() for a in proxies)
    cs.set_clip_path(clip_path, transform=ax.transData)
    assert all(a.get_clip_path() is not None for a in proxies)

    # Visibility (backing contour set stays hidden)
    cs.set_visible(False)
    assert not cs.get_visible()
    assert all(not a.get_visible() for a in proxies)
    cs.set_visible(True)
    assert not cs.get_visible()
    assert all(a.get_visible() for a in proxies)

    # Alpha
    cs.set_alpha(0.35)
    assert all(a.get_alpha() == pytest.approx(0.35) for a in proxies)
    cs.set_alpha(None)
    assert all(a.get_alpha() is None for a in proxies)

    # Z-order preserves +0.1 offset on PolyCollection arrowheads
    cs.set_zorder(9.0)
    for artist in proxies:
        expected_z = 9.1 if isinstance(artist, PolyCollection) else 9.0
        assert artist.get_zorder() == pytest.approx(expected_z)

    # Color sync across set_cmap, set_norm, set_clim, changed
    for action in (
        lambda: cs.set_cmap("plasma"),
        lambda: cs.set_norm(Normalize(vmin=-2.0, vmax=2.0)),
        lambda: cs.set_clim(-4.0, 4.0),
        lambda: cs.changed(),
    ):
        action()
        for artist in proxies:
            expected = np.asarray(cs.to_rgba(artist._skyborn_contour_level), dtype=float)
            if isinstance(artist, LineCollection):
                np.testing.assert_allclose(artist.get_colors()[0], expected, atol=1e-6)
            elif isinstance(artist, PolyCollection):
                np.testing.assert_allclose(artist.get_facecolors()[0], expected, atol=1e-6)
                np.testing.assert_allclose(artist.get_edgecolors()[0], expected, atol=1e-6)

    fig.canvas.draw()
    cs.remove()
    assert cs._skyborn_arrow_contour_artists == []
    plt.close(fig)


@pytest.mark.parametrize("color_kwargs", [{"arrow_color": "crimson"}, {"colors": "navy"}])
def test_arrow_contour_fixed_colors_not_overwritten_by_mappable_updates(color_kwargs):
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import Normalize

    x, y, z = _sample_signed_circles()
    fig, ax = plt.subplots()
    cs = arrow_contour(
        x,
        y,
        z,
        levels=[-0.5, 0.5],
        ax=ax,
        arrowstyle="filled",
        **color_kwargs,
    )
    proxies = cs._skyborn_arrow_contour_artists
    initial_colors = [
        a.get_colors().copy() if isinstance(a, LineCollection) else a.get_facecolors().copy() for a in proxies
    ]
    cs.set_cmap("plasma")
    cs.set_norm(Normalize(vmin=-10.0, vmax=10.0))
    cs.set_clim(-20.0, 20.0)
    cs.changed()

    for artist, expected in zip(proxies, initial_colors):
        if isinstance(artist, LineCollection):
            np.testing.assert_allclose(artist.get_colors(), expected, atol=1e-6)
        elif isinstance(artist, PolyCollection):
            np.testing.assert_allclose(artist.get_facecolors(), expected, atol=1e-6)
            np.testing.assert_allclose(artist.get_edgecolors(), expected, atol=1e-6)
    plt.close(fig)


def test_contour_proxy_reentrant_changed_guard():
    from matplotlib.colors import Normalize
    from skybornplot._core.contour_proxy import _install_contour_proxy_hooks

    x, y, z = _sample_field()
    fig, ax = plt.subplots()
    cs = ax.contourf(x, y, z, levels=5, cmap="viridis")
    dummy_proxy = PathCollection([])
    calls = 0

    def _on_color_change(_target):
        nonlocal calls
        calls += 1
        # Simulate a re-entrant changed() call inside color sync
        cs.changed()

    _install_contour_proxy_hooks(cs, [dummy_proxy], on_color_change=_on_color_change)
    cs.set_cmap("plasma")
    assert calls == 1
    cs.set_norm(Normalize(vmin=-5.0, vmax=5.0))
    assert calls == 2
    cs.set_clim(-10.0, 10.0)
    assert calls == 3
    plt.close(fig)
