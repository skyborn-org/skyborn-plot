"""Low-level vector artist sizing helpers for Skyborn plots."""

from __future__ import annotations

import numpy as np


def _pack_display_curves(display_curves):
    """Pack variable-length display curves into one flat point array plus offsets."""

    count = len(display_curves)
    offsets = np.zeros(count + 1, dtype=np.intp)
    normalized_curves = []
    total_points = 0
    for idx, display_curve in enumerate(display_curves):
        curve = np.asarray(display_curve, dtype=float)
        if curve.ndim != 2 or curve.shape[1] != 2:
            curve = np.empty((0, 2), dtype=float)
        normalized_curves.append(curve)
        total_points += len(curve)
        offsets[idx + 1] = total_points

    packed_points = np.empty((total_points, 2), dtype=float)
    cursor = 0
    for curve in normalized_curves:
        next_cursor = cursor + len(curve)
        packed_points[cursor:next_cursor] = curve
        cursor = next_cursor
    return packed_points, offsets


def _build_open_arrow_segments_batch(
    *,
    transform,
    display_curves=None,
    head_lengths_px,
    head_widths_px,
    inverse_transform=None,
    build_open_arrow_segments_batch_fn=None,
    display_points=None,
    curve_offsets=None,
):
    """Build many open-arrow head line segments in one batch.

    The runtime batch implementation is native-only. The Python reference
    implementation lives under ``tests/`` and is used for correctness checks
    rather than as a production fallback path.
    """

    if build_open_arrow_segments_batch_fn is None:
        return np.empty((0, 3, 2), dtype=float), np.empty(0, dtype=int)
    if display_points is not None and curve_offsets is not None:
        packed_points = np.asarray(display_points, dtype=float)
        curve_offsets = np.asarray(curve_offsets, dtype=np.intp)
        if len(curve_offsets) <= 1:
            return np.empty((0, 3, 2), dtype=float), np.empty(0, dtype=int)
    else:
        if display_curves is None:
            return np.empty((0, 3, 2), dtype=float), np.empty(0, dtype=int)
        packed_points, curve_offsets = _pack_display_curves(display_curves)
    native_result = build_open_arrow_segments_batch_fn(
        packed_points,
        curve_offsets,
        np.asarray(head_lengths_px, dtype=float),
        np.asarray(head_widths_px, dtype=float),
    )
    if native_result is None:
        return np.empty((0, 3, 2), dtype=float), np.empty(0, dtype=int)

    display_segments, source_positions = native_result
    display_segments = np.asarray(display_segments, dtype=float)
    if (
        display_segments.ndim != 3
        or display_segments.shape[2] != 2
        or display_segments.shape[1] < 2
    ):
        return np.empty((0, 3, 2), dtype=float), np.empty(0, dtype=int)
    if len(display_segments) == 0:
        return np.empty((0, 3, 2), dtype=float), np.empty(0, dtype=int)
    n_verts = display_segments.shape[1]
    try:
        inverse = (
            transform.inverted() if inverse_transform is None else inverse_transform
        )
        data_points = inverse.transform(display_segments.reshape(-1, 2))
    except Exception:
        return np.empty((0, 3, 2), dtype=float), np.empty(0, dtype=int)

    data_segments = np.asarray(data_points, dtype=float).reshape(-1, n_verts, 2)
    finite_valid = np.isfinite(data_segments).all(axis=(1, 2))
    if not np.any(finite_valid):
        return np.empty((0, 3, 2), dtype=float), np.empty(0, dtype=int)
    return (
        data_segments[finite_valid],
        np.asarray(source_positions, dtype=int)[finite_valid],
    )


def _assemble_open_head_streamlines(
    *,
    shafts,
    shaft_colors,
    shaft_linewidths,
    head_segments,
    source_positions,
    use_multicolor_lines,
    use_linewidth_field,
):
    """Merge shaft curves and batched open-head polylines into line-collection inputs.

    Parameters
    ----------
    shafts : sequence of ndarray
        Data-space shaft polylines, one per glyph.
    shaft_colors : sequence
        Per-glyph shaft colors aligned with ``shafts``.
    shaft_linewidths : sequence of float
        Per-glyph shaft linewidths aligned with ``shafts``.
    head_segments : ndarray
        Batched open-arrow head V-polylines with shape ``(N, 3, 2)`` in data
        coordinates.
    source_positions : array-like of int
        Source glyph index for each polyline.
    use_multicolor_lines : bool
        Whether a per-segment color array should be emitted.
    use_linewidth_field : bool
        Whether a per-segment linewidth array should be emitted.

    Returns
    -------
    tuple
        ``(streamlines, line_colors, line_widths)`` where ``streamlines`` is a
        list of line segments/polyline arrays ready for ``LineCollection`` and
        the style arrays are either lists or ``None`` depending on the flags.
    """

    shaft_count = len(shafts)
    head_segments = np.asarray(head_segments, dtype=float)
    source_positions = np.asarray(source_positions, dtype=int)

    if source_positions.shape != (len(head_segments),):
        raise ValueError("source_positions must match head_segments")

    if len(source_positions) > 1 and np.any(
        source_positions[1:] < source_positions[:-1]
    ):
        order = np.argsort(source_positions, kind="stable")
        source_positions = source_positions[order]
        head_segments = head_segments[order]

    if len(source_positions) == 0:
        counts = np.zeros(shaft_count, dtype=np.intp)
    else:
        counts = np.bincount(source_positions, minlength=shaft_count)
    repeat_counts = counts + 1

    total_streamlines = shaft_count + len(head_segments)
    colors_is_ndarray = use_multicolor_lines and isinstance(shaft_colors, np.ndarray)
    widths_is_ndarray = use_linewidth_field and isinstance(shaft_linewidths, np.ndarray)

    if len(head_segments) == 0:
        streamlines = list(shafts)
        if not use_multicolor_lines:
            line_colors = None
        elif colors_is_ndarray:
            line_colors = shaft_colors
        else:
            line_colors = list(shaft_colors)
        if not use_linewidth_field:
            line_widths = None
        elif widths_is_ndarray:
            line_widths = shaft_linewidths
        else:
            line_widths = list(shaft_linewidths)
        return streamlines, line_colors, line_widths

    if (
        len(head_segments) == shaft_count
        and np.array_equal(source_positions, np.arange(shaft_count, dtype=source_positions.dtype))
    ):
        streamlines = [None] * total_streamlines
        streamlines[0::2] = shafts
        streamlines[1::2] = list(head_segments)
        if not use_multicolor_lines:
            line_colors = None
        elif colors_is_ndarray:
            line_colors = np.repeat(shaft_colors, 2, axis=0)
        else:
            line_colors = [None] * total_streamlines
            line_colors[0::2] = shaft_colors
            line_colors[1::2] = shaft_colors
        if not use_linewidth_field:
            line_widths = None
        elif widths_is_ndarray:
            line_widths = np.repeat(shaft_linewidths, 2, axis=0)
        else:
            line_widths = [None] * total_streamlines
            line_widths[0::2] = shaft_linewidths
            line_widths[1::2] = shaft_linewidths
        return streamlines, line_colors, line_widths

    offsets = np.zeros(shaft_count + 1, dtype=np.intp)
    np.cumsum(counts, out=offsets[1:])

    streamlines = [None] * total_streamlines
    if not use_multicolor_lines:
        line_colors = None
    elif colors_is_ndarray:
        line_colors = np.repeat(shaft_colors, repeat_counts, axis=0)
    else:
        line_colors = [None] * total_streamlines

    if not use_linewidth_field:
        line_widths = None
    elif widths_is_ndarray:
        line_widths = np.repeat(shaft_linewidths, repeat_counts, axis=0)
    else:
        line_widths = [None] * total_streamlines

    offsets_list = offsets.tolist()
    cursor = 0
    for idx in range(shaft_count):
        seg_start = offsets_list[idx]
        seg_end = offsets_list[idx + 1]
        seg_count = seg_end - seg_start

        streamlines[cursor] = shafts[idx]
        if seg_count == 1:
            streamlines[cursor + 1] = head_segments[seg_start]
        elif seg_count > 1:
            streamlines[cursor + 1 : cursor + 1 + seg_count] = list(
                head_segments[seg_start:seg_end]
            )

        style_span = 1 + seg_count
        if line_colors is not None and not colors_is_ndarray:
            line_colors[cursor : cursor + style_span] = [shaft_colors[idx]] * style_span
        if line_widths is not None and not widths_is_ndarray:
            line_widths[cursor : cursor + style_span] = [
                shaft_linewidths[idx]
            ] * style_span

        cursor += style_span

    return streamlines, line_colors, line_widths


def _build_filled_arrow_polygons_batch(
    *,
    transform,
    display_curves=None,
    head_lengths_px,
    head_widths_px,
    inverse_transform=None,
    build_filled_arrow_polygons_batch_fn=None,
    display_points_to_data_fn=None,
    display_points=None,
    curve_offsets=None,
):
    """Build many filled-arrow polygons in one batch.

    The runtime batch implementation is native-only. The Python reference
    implementation lives under ``tests/`` and is used for correctness checks
    rather than as a production fallback path.
    """

    use_packed = display_points is not None and curve_offsets is not None
    if use_packed:
        curve_offsets = np.asarray(curve_offsets, dtype=np.intp)
        count = max(len(curve_offsets) - 1, 0)
    else:
        if display_curves is None:
            return np.empty((0, 3, 2), dtype=float), np.empty(0, dtype=int)
        count = len(display_curves)
    head_lengths_px = np.asarray(head_lengths_px, dtype=float)
    head_widths_px = np.asarray(head_widths_px, dtype=float)
    if head_lengths_px.shape != (count,) or head_widths_px.shape != (count,):
        raise ValueError("head_lengths_px and head_widths_px must match display_curves")
    if count == 0:
        return np.empty((0, 3, 2), dtype=float), np.empty(0, dtype=int)

    if build_filled_arrow_polygons_batch_fn is None:
        return np.empty((0, 3, 2), dtype=float), np.empty(0, dtype=int)
    if use_packed:
        packed_points = np.asarray(display_points, dtype=float)
    else:
        packed_points, curve_offsets = _pack_display_curves(display_curves)
    native_result = build_filled_arrow_polygons_batch_fn(
        packed_points,
        curve_offsets,
        head_lengths_px,
        head_widths_px,
    )
    if native_result is None:
        return np.empty((0, 3, 2), dtype=float), np.empty(0, dtype=int)

    display_polygons, source_positions = native_result
    data_points = display_points_to_data_fn(
        transform,
        np.asarray(display_polygons, dtype=float).reshape(-1, 2),
        inverse_transform=inverse_transform,
    )
    if data_points is None:
        return np.empty((0, 3, 2), dtype=float), np.empty(0, dtype=int)

    data_polygons = np.asarray(data_points, dtype=float).reshape(-1, 3, 2)
    finite_valid = np.isfinite(data_polygons).all(axis=(1, 2))
    if not np.any(finite_valid):
        return np.empty((0, 3, 2), dtype=float), np.empty(0, dtype=int)
    return (
        data_polygons[finite_valid],
        np.asarray(source_positions, dtype=int)[finite_valid],
    )


def _is_per_item_color_list(value, count):
    if not isinstance(value, list) or len(value) != count:
        return False
    return not (
        count in (3, 4)
        and all(
            isinstance(item, (int, float, np.number)) and not isinstance(item, bool)
            for item in value
        )
    )


def _is_per_item_color_ndarray(value, count):
    if not isinstance(value, np.ndarray) or value.ndim == 0 or value.shape[0] != count:
        return False
    if value.ndim == 2:
        return True
    return value.ndim == 1 and not np.issubdtype(value.dtype, np.number)


def _assemble_filled_head_artists(
    *,
    shafts,
    shaft_colors,
    shaft_linewidths,
    filled_polygons,
    polygon_sources,
    facecolors,
    edgecolors,
    use_multicolor_lines,
    use_linewidth_field,
):
    """Build shaft and polygon style payloads for filled-arrow batch rendering.

    Parameters
    ----------
    shafts : sequence of ndarray
        Data-space shaft polylines, one per glyph.
    shaft_colors : sequence
        Per-glyph shaft colors aligned with ``shafts``.
    shaft_linewidths : sequence of float
        Per-glyph shaft linewidths aligned with ``shafts``.
    filled_polygons : ndarray
        Batched filled head polygons with shape ``(N, 3, 2)``.
    polygon_sources : array-like of int
        Source glyph index for each polygon.
    facecolors, edgecolors : sequence
        Per-glyph head colors aligned with ``shafts``.
    use_multicolor_lines : bool
        Whether a per-shaft line color list should be emitted.
    use_linewidth_field : bool
        Whether a per-shaft line width list should be emitted.

    Returns
    -------
    tuple
        ``(streamlines, line_colors, line_widths, polygon_facecolors,
        polygon_edgecolors, polygon_linewidths)``.
    """

    streamlines = list(shafts)
    if not use_multicolor_lines:
        line_colors = None
    elif isinstance(shaft_colors, np.ndarray):
        line_colors = shaft_colors
    else:
        line_colors = list(shaft_colors)

    if not use_linewidth_field:
        line_widths = None
    elif isinstance(shaft_linewidths, np.ndarray):
        line_widths = shaft_linewidths
    else:
        line_widths = list(shaft_linewidths)

    polygon_sources = np.asarray(polygon_sources, dtype=np.intp)
    if polygon_sources.shape != (len(filled_polygons),):
        raise ValueError("polygon_sources must match filled_polygons")
    if len(polygon_sources) == 0:
        return streamlines, line_colors, line_widths, [], [], []

    if _is_per_item_color_ndarray(facecolors, len(shafts)):
        polygon_facecolors = facecolors[polygon_sources]
    elif _is_per_item_color_list(facecolors, len(shafts)):
        polygon_facecolors = [
            facecolors[int(source_idx)] for source_idx in polygon_sources
        ]
    else:
        polygon_facecolors = facecolors

    if _is_per_item_color_ndarray(edgecolors, len(shafts)):
        polygon_edgecolors = edgecolors[polygon_sources]
    elif _is_per_item_color_list(edgecolors, len(shafts)):
        polygon_edgecolors = [
            edgecolors[int(source_idx)] for source_idx in polygon_sources
        ]
    else:
        polygon_edgecolors = edgecolors

    if isinstance(shaft_linewidths, np.ndarray):
        polygon_linewidths = np.maximum(
            shaft_linewidths[polygon_sources] * 0.5, 0.5
        )
    elif np.isscalar(shaft_linewidths):
        polygon_linewidths = max(float(shaft_linewidths) * 0.5, 0.5)
    else:
        polygon_linewidths = [
            max(float(shaft_linewidths[int(source_idx)]) * 0.5, 0.5)
            for source_idx in polygon_sources
        ]
    return (
        streamlines,
        line_colors,
        line_widths,
        polygon_facecolors,
        polygon_edgecolors,
        polygon_linewidths,
    )
