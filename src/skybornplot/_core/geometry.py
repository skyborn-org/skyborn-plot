"""Display-space geometry helpers extracted from ``vector_plot.py``."""

from __future__ import annotations

import numpy as np


def _display_points_to_data(
    transform,
    display_points,
    inverse_transform=None,
    *,
    allow_partial: bool = False,
):
    display_points = np.asarray(display_points, dtype=float)
    if display_points.ndim == 1:
        display_points = display_points[np.newaxis, :]
    if display_points.ndim != 2 or display_points.shape[1] != 2:
        return None
    if not allow_partial and not np.all(np.isfinite(display_points)):
        return None

    try:
        inverse = (
            transform.inverted() if inverse_transform is None else inverse_transform
        )
        data_points = inverse.transform(display_points)
    except Exception:
        return None
    data_points = np.asarray(data_points, dtype=float)
    if not allow_partial and not np.all(np.isfinite(data_points)):
        return None
    return data_points


def _finite_difference_step(value, lower, upper, base_step):
    base_step = abs(float(base_step))
    if base_step <= 1e-12:
        return 0.0
    if value + base_step <= upper:
        return base_step
    if value - base_step >= lower:
        return -base_step
    span = upper - lower
    return span / 4.0 if span > 0 else 0.0


def _local_display_jacobian(transform, point, grid):
    point = np.asarray(point, dtype=float)
    try:
        origin_display = transform.transform(np.asarray([point]))[0]
    except Exception:
        return None

    x_step = _finite_difference_step(
        point[0], grid.x_origin, grid.x_origin + grid.width, grid.dx / 2.0
    )
    y_step = _finite_difference_step(
        point[1], grid.y_origin, grid.y_origin + grid.height, grid.dy / 2.0
    )
    if abs(x_step) <= 1e-12 or abs(y_step) <= 1e-12:
        return None

    try:
        x_display = transform.transform(np.asarray([[point[0] + x_step, point[1]]]))[0]
        y_display = transform.transform(np.asarray([[point[0], point[1] + y_step]]))[0]
    except Exception:
        return None

    if not (np.all(np.isfinite(x_display)) and np.all(np.isfinite(y_display))):
        return None

    return np.column_stack(
        (
            (x_display - origin_display) / x_step,
            (y_display - origin_display) / y_step,
        )
    )
