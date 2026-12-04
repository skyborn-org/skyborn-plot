"""Measure glyph geometry in final display coordinates."""

import pickle

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg

from skybornplot import curly_vector, curly_vector_key


def _shaft_length_px(lines):
    vertices = lines.get_transform().transform(lines.get_segments()[0])
    return np.linalg.norm(np.diff(vertices, axis=0), axis=1).sum()


@pytest.mark.parametrize("projection", ["rectilinear", "PlateCarree"])
@pytest.mark.parametrize("vertical", [False, True])
def test_reference_length_survives_layout_and_resize(projection, vertical):
    crs = (
        pytest.importorskip("cartopy.crs").PlateCarree()
        if projection == "PlateCarree"
        else None
    )
    fig, ax = plt.subplots(
        figsize=(8, 4),
        dpi=100,
        constrained_layout=True,
        subplot_kw={"projection": crs},
    )
    try:
        FigureCanvasAgg(fig)
        ax.set(xlim=(0, 10), ylim=(0, 10), aspect="equal")
        xy = np.arange(11.0)
        wind = np.full((11, 11), 10.0)
        plot = curly_vector(
            ax,
            xy,
            xy,
            wind * (not vertical),
            wind * vertical,
            transform=crs,
            color="blue",
            start_points=[[5.0, 5.0]],
            ref_length_px=50,
            ref_magnitude=10,
        )
        key = curly_vector_key(ax, plot, U=10)
        key.set_zorder(0)  # The key can draw before the glyph collection.

        for size in [(8, 4), (8, 6)]:
            fig.set_size_inches(*size)
            fig.canvas.draw()
            assert _shaft_length_px(plot.lines) == pytest.approx(50)
            # Check the frame just rendered, including the first draw.
            rgb = np.asarray(fig.canvas.buffer_rgba())
            rows, columns = np.nonzero((rgb[:, :, 2] == 255) & (rgb[:, :, 0] < 100))
            painted_length = np.ptp(rows if vertical else columns) + 1
            assert painted_length == pytest.approx(50, abs=2)
            key_ends = key.arrow.get_transform().transform(key.arrow.get_xydata())
            assert np.linalg.norm(key_ends[1] - key_ends[0]) == pytest.approx(50)
    finally:
        plt.close(fig)


def test_filled_heads_appear_after_zoom_and_pickle_roundtrip():
    fig, ax = plt.subplots(figsize=(8, 4), dpi=100)
    try:
        ax.set(xlim=(0, 1e5), ylim=(0, 1e5))
        xy = np.arange(11.0)
        plot = curly_vector(
            ax,
            xy,
            xy,
            np.full((11, 11), 10.0),
            np.zeros((11, 11)),
            start_points=[[5.0, 5.0]],
            arrowstyle="-|>",
            color="red",
            edgecolor=" FACE ",
            ref_length_px=50,
            ref_magnitude=10,
        )
        assert not plot.arrows[0].get_paths()

        restored = pickle.loads(pickle.dumps(fig))
        try:
            new_ax = restored.axes[0]
            new_ax.set(xlim=(0, 10), ylim=(0, 10))
            restored.set_size_inches(6, 5)
            restored.canvas.draw()
            lines, heads = new_ax.collections
            assert _shaft_length_px(lines) == pytest.approx(50)
            tip = heads.get_transform().transform(heads.get_paths()[0].vertices[0])
            shaft_tip = lines.get_transform().transform(lines.get_segments()[0][-1])
            np.testing.assert_allclose(tip, shaft_tip)
            np.testing.assert_allclose(heads.get_facecolor()[0], (1, 0, 0, 1))
            np.testing.assert_allclose(heads.get_edgecolor(), heads.get_facecolor())
        finally:
            plt.close(restored)
    finally:
        plt.close(fig)
