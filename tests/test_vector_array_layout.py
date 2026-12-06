"""Array storage order must not change the physical vector field."""

import matplotlib.pyplot as plt
import numpy as np
import pytest
import xarray as xr

from skybornplot import curly_vector
from skybornplot.nclcurly_core import sample_display_grid, sample_grid_field


@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.int16])
def test_sample_grid_field_fortran_order(dtype):
    field = np.array([[1, 2, 3], [4, 5, 6]], order="F", dtype=dtype)
    assert sample_grid_field(field, 0, 0, 1, 1, 1, 0) == 2


@pytest.mark.parametrize("dtype", [np.bool_, np.uint8])
def test_sample_display_grid_fortran_order_mask(dtype):
    display = np.stack(np.meshgrid(np.arange(4), np.arange(3)), axis=-1).astype(float)
    mask = np.array([[0, 1, 0], [0, 0, 0]], order="F", dtype=dtype)
    points = [[1.25, 0.25], [2.25, 0.25]]

    _, _, valid = sample_display_grid(display, mask, 0, 0, 1, 1, points)
    np.testing.assert_array_equal(valid, [True, False])


def test_curly_vector_preserves_geometry_across_dataset_dimension_orders():
    x = np.linspace(0, 1, 21)
    y = np.linspace(0, 1, 11)
    v = np.broadcast_to(x, (len(y), len(x)))
    u = np.ones_like(v)
    fig, ax = plt.subplots()
    try:
        ax.set(xlim=(0, 1), ylim=(0, 1))
        fig.canvas.draw()
        curves = []
        for dims, u_data, v_data in [(("y", "x"), u, v), (("x", "y"), u.T, v.T)]:
            ds = xr.Dataset(
                {
                    "u": (dims, u_data.copy(order="C")),
                    "v": (dims, v_data.copy(order="C")),
                },
                coords={"x": x, "y": y},
            )
            plot = curly_vector(
                ds,
                "x",
                "y",
                "u",
                "v",
                ax=ax,
                start_points=[[0.2, 0.8]],
                integration_direction="forward",
                ref_magnitude=1,
                ref_length_px=25,
            )
            curves.append(plot.lines.get_segments()[0])

        np.testing.assert_allclose(curves[0][0], [0.2, 0.8])
        dx, dy = curves[0][1] - curves[0][0]
        assert dy / dx == pytest.approx(0.2, abs=0.02)
        np.testing.assert_allclose(curves[0], curves[1])
    finally:
        plt.close(fig)
