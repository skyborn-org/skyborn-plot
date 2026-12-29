"""Pure-Python/NumPy parity oracles used only by Rust parity tests."""

from __future__ import annotations

import numpy as np

from skybornplot._core.contour_arrows import (
    _INCOMING_TANGENT_PROBE_FRACTION,
    _incoming_arrow_tangent,
    _point_at_distance,
    _select_arrow_end_distances,
)

_DEFAULT_MAX_STEP_TURN_DEG = 36.0
_DEFAULT_MAX_TOTAL_TURN_DEG = 95.0
_DEFAULT_MAX_INFLECTION_TOTAL_TURN_DEG = 45.0
_DEFAULT_MAX_INFLECTION_MINOR_TURN_DEG = 10.0
_INFLECTION_MINOR_EPSILON_DEG = 2.0
_DEFAULT_MAX_TORTUOSITY = 1.18


def _evaluate_ncl_display_curve(
    curve,
    transform,
    viewport=None,
    *,
    max_step_turn=_DEFAULT_MAX_STEP_TURN_DEG,
    max_total_turn=_DEFAULT_MAX_TOTAL_TURN_DEG,
    max_inflection_total_turn=_DEFAULT_MAX_INFLECTION_TOTAL_TURN_DEG,
    max_inflection_minor_turn=_DEFAULT_MAX_INFLECTION_MINOR_TURN_DEG,
    max_tortuosity=_DEFAULT_MAX_TORTUOSITY,
):
    """Pure-Python/NumPy parity oracle for the Rust ``validate_display_curve`` kernel."""
    max_step_turn = float(max_step_turn)
    max_total_turn = float(max_total_turn)
    max_inflection_total_turn = float(max_inflection_total_turn)
    max_inflection_minor_turn = float(max_inflection_minor_turn)
    max_tortuosity = float(max_tortuosity)
    for value, lo, inclusive_lo, hi, msg in (
        (max_step_turn, 0.0, False, 180.0, "max_step_turn must be finite and in (0, 180]"),
        (max_total_turn, 0.0, False, np.inf, "max_total_turn must be finite and positive"),
        (
            max_inflection_total_turn,
            0.0,
            False,
            np.inf,
            "max_inflection_total_turn must be finite and positive",
        ),
        (
            max_inflection_minor_turn,
            0.0,
            True,
            np.inf,
            "max_inflection_minor_turn must be finite and non-negative",
        ),
        (max_tortuosity, 1.0, True, np.inf, "max_tortuosity must be finite and >= 1.0"),
    ):
        lo_ok = value >= lo if inclusive_lo else value > lo
        if not (np.isfinite(value) and lo_ok and value <= hi):
            raise ValueError(msg)

    try:
        display_curve = transform.transform(np.asarray(curve, dtype=float))
    except Exception:
        return None, True

    if not np.all(np.isfinite(display_curve)) or len(display_curve) < 2:
        return None, False

    segments = np.diff(display_curve, axis=0)
    seg_lengths = np.hypot(segments[:, 0], segments[:, 1])
    valid = seg_lengths > 1e-6
    if np.count_nonzero(valid) < 1:
        return None, False

    if viewport is not None:
        viewport_diag = float(np.hypot(viewport.width, viewport.height))
        if np.isfinite(viewport_diag) and viewport_diag > 0.0:
            jump_limit = max(viewport_diag * 0.35, 1e-6)
            if np.any(seg_lengths > jump_limit):
                return None, False

    segments = segments[valid]
    seg_lengths = seg_lengths[valid]
    arc_length = float(np.sum(seg_lengths))
    chord_length = float(np.hypot(*(display_curve[-1] - display_curve[0])))
    if arc_length <= 1e-6 or chord_length <= 1e-6:
        return None, False

    tortuosity = arc_length / chord_length
    if tortuosity > max_tortuosity:
        return None, False

    directions = segments / seg_lengths[:, None]
    if len(directions) < 2:
        return display_curve, False

    turn_cos = np.clip(np.sum(directions[:-1] * directions[1:], axis=1), -1.0, 1.0)
    turn_angles = np.degrees(np.arccos(turn_cos))
    max_turn = float(np.max(turn_angles, initial=0.0))
    total_turn = float(np.sum(turn_angles))
    if max_turn > max_step_turn:
        return None, False
    if total_turn > max_total_turn:
        return None, False

    cross = (
        directions[:-1, 0] * directions[1:, 1] - directions[:-1, 1] * directions[1:, 0]
    )
    pos_turn = float(np.sum(turn_angles[cross > 1e-6]))
    neg_turn = float(np.sum(turn_angles[cross < -1e-6]))
    minor_turn = min(pos_turn, neg_turn)
    turn_sign = np.sign(cross[np.abs(cross) > 1e-6])
    sign_changes = (
        int(np.count_nonzero(turn_sign[1:] * turn_sign[:-1] < 0))
        if len(turn_sign) > 1
        else 0
    )

    if minor_turn > max_inflection_minor_turn:
        return None, False
    if (
        sign_changes > 0
        and minor_turn > _INFLECTION_MINOR_EPSILON_DEG
        and total_turn > max_inflection_total_turn
    ):
        return None, False
    return display_curve, False


def _build_arrow_segments_swept_python(
    display_vertices: np.ndarray,
    total_length: float,
    arrow_count: int,
    arrow_length: float,
    arrow_size: float,
    arrow_angle: float = 22.5,
    min_spacing_override: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build NCL-style swept-back arrowhead line segments.

    Pure-Python/NumPy parity oracle for the Rust ``build_swept_arrow_segments``
    kernel. Mirrors the geometry in NCAR Graphics' ``drwvec.f``: each barb
    starts at the arrow tip and sweeps back at ``arrow_angle`` degrees from the
    reversed shaft direction, rather than fanning out perpendicular to the
    shaft from its base.
    """
    theta = np.radians(arrow_angle)
    cos_t = float(np.cos(theta))
    sin_t = float(np.sin(theta))

    head_segments = []
    head_metadata = []
    for end_distance in _select_arrow_end_distances(
        display_vertices,
        total_length,
        arrow_count,
        arrow_length,
        min_spacing_override,
    ):
        start = _point_at_distance(
            display_vertices,
            max(0.0, float(end_distance) - arrow_length),
        )
        end = _point_at_distance(display_vertices, float(end_distance))
        if start is None or end is None or np.allclose(start, end):
            continue

        vector = end - start
        vector_length = float(np.hypot(vector[0], vector[1]))
        if not np.isfinite(vector_length) or vector_length <= 0.0:
            continue
        tangent = _incoming_arrow_tangent(
            display_vertices,
            float(end_distance),
            end,
            arrow_length * _INCOMING_TANGENT_PROBE_FRACTION,
        )
        if tangent is None:
            tangent = vector / vector_length
        normal = np.array([-tangent[1], tangent[0]])
        barb_length = vector_length * arrow_size

        barb_left = end - barb_length * (cos_t * tangent + sin_t * normal)
        barb_right = end - barb_length * (cos_t * tangent - sin_t * normal)
        head_segments.extend(
            [
                [end, barb_left],
                [end, barb_right],
            ]
        )
        head_metadata.append([start, end])

    return np.asarray(head_segments, dtype=float), np.asarray(
        head_metadata, dtype=float
    )
