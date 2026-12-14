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


def _expand_curves_to_colored_segments(
    *,
    shaft_points,
    curve_offsets,
    vertex_scalars,
    color_default,
    glyph_linewidths=None,
):
    """Expand packed curve polylines into contiguous 2-point segments with scalars.

    Parameters
    ----------
    shaft_points : ndarray of shape (P, 2)
        Packed artist-space shaft vertices across all glyphs.
    curve_offsets : ndarray of shape (G + 1,)
        Curve start/end offsets into ``shaft_points``.
    vertex_scalars : ndarray of shape (P,)
        Sampled scalar values at each vertex in data space (may contain non-finite
        entries).
    color_default : float
        Fallback scalar used when neither endpoint of a segment (or no vertex of a
        glyph) has a finite value.
    glyph_linewidths : ndarray of shape (G,), optional
        Per-glyph linewidths when a 2D linewidth field is provided.

    Returns
    -------
    tuple
        ``(shaft_segments, seg_scalars, tip_scalars, seg_linewidths)`` with
        contiguous shapes ``(M, 2, 2)``, ``(M,)``, ``(G,)``, and either ``(M,)``
        or ``None``.
    """
    points = np.asarray(shaft_points, dtype=float)
    offsets = np.asarray(curve_offsets, dtype=np.intp)
    scalars = np.asarray(vertex_scalars, dtype=float)
    fallback = float(color_default)

    n_curves = max(len(offsets) - 1, 0)
    has_linewidths = isinstance(glyph_linewidths, np.ndarray)
    if n_curves == 0 or len(points) == 0:
        return (
            np.empty((0, 2, 2), dtype=float),
            np.empty(0, dtype=float),
            np.full(n_curves, fallback, dtype=float),
            np.empty(0, dtype=float) if has_linewidths else None,
        )

    lengths = np.diff(offsets)
    non_empty = lengths > 0
    total_pts = int(offsets[-1])
    scalars = scalars[:total_pts]

    is_curve_end = np.zeros(total_pts, dtype=bool)
    if np.any(non_empty):
        is_curve_end[offsets[1:][non_empty] - 1] = True
    seg_starts = np.flatnonzero(~is_curve_end)

    n_segments = len(seg_starts)
    shaft_segments = np.empty((n_segments, 2, 2), dtype=float)
    if n_segments > 0:
        shaft_segments[:, 0, :] = points[seg_starts]
        shaft_segments[:, 1, :] = points[seg_starts + 1]

        s0 = scalars[seg_starts]
        s1 = scalars[seg_starts + 1]
        f0 = np.isfinite(s0)
        f1 = np.isfinite(s1)
        seg_scalars = np.full(n_segments, fallback, dtype=float)
        both_finite = f0 & f1
        only_first = f0 & ~f1
        only_second = ~f0 & f1
        seg_scalars[both_finite] = 0.5 * (s0[both_finite] + s1[both_finite])
        seg_scalars[only_first] = s0[only_first]
        seg_scalars[only_second] = s1[only_second]
    else:
        seg_scalars = np.empty(0, dtype=float)

    tip_scalars = np.full(n_curves, fallback, dtype=float)
    if np.any(non_empty):
        non_empty_starts = offsets[:-1][non_empty]
        non_empty_ends = offsets[1:][non_empty]
        raw_tips = scalars[non_empty_ends - 1]
        tip_finite = np.isfinite(raw_tips)
        if np.all(tip_finite):
            tip_scalars[non_empty] = raw_tips
        else:
            finite_pos = np.where(
                np.isfinite(scalars),
                np.arange(total_pts, dtype=np.intp),
                -1,
            )
            last_finite_idx = np.maximum.reduceat(finite_pos, non_empty_starts)
            has_finite = last_finite_idx >= 0
            resolved_tips = np.full(len(non_empty_starts), fallback, dtype=float)
            resolved_tips[has_finite] = scalars[last_finite_idx[has_finite]]
            tip_scalars[non_empty] = resolved_tips

    if has_linewidths:
        seg_counts = np.maximum(lengths - 1, 0)
        seg_linewidths = np.repeat(
            np.asarray(glyph_linewidths, dtype=float), seg_counts
        )
    else:
        seg_linewidths = None

    return shaft_segments, seg_scalars, tip_scalars, seg_linewidths


def _assemble_colored_open_head_segments(
    *,
    shaft_segments,
    seg_scalars,
    seg_linewidths,
    tip_scalars,
    glyph_linewidths,
    head_segments,
    source_positions,
    use_linewidth_field,
):
    """Combine per-segment colored shafts with tip-colored 3-vertex open arrowheads."""
    head_segments = np.asarray(head_segments, dtype=float)
    source_positions = np.asarray(source_positions, dtype=np.intp)
    if source_positions.shape != (len(head_segments),):
        raise ValueError("source_positions must match head_segments")

    if len(head_segments) == 0:
        line_widths = seg_linewidths if use_linewidth_field else None
        return list(shaft_segments), seg_scalars, line_widths

    streamlines = list(shaft_segments) + list(head_segments)
    line_scalars = np.concatenate([seg_scalars, tip_scalars[source_positions]])
    if use_linewidth_field:
        gw = np.asarray(glyph_linewidths, dtype=float)[source_positions]
        line_widths = np.concatenate([seg_linewidths, gw])
    else:
        line_widths = None
    return streamlines, line_scalars, line_widths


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
    head_source_count=None,
    head_linewidths=None,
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
    head_source_count : int, optional
        Number of source glyphs indexed by ``polygon_sources``. Defaults to
        ``len(shafts)``.
    head_linewidths : sequence or scalar, optional
        Per-glyph linewidths indexed by ``polygon_sources``. Defaults to
        ``shaft_linewidths``.

    Returns
    -------
    tuple
        ``(streamlines, line_colors, line_widths, polygon_facecolors,
        polygon_edgecolors, polygon_linewidths)``.
    """

    streamlines = (
        shafts if isinstance(shafts, np.ndarray) and shafts.ndim == 3 else list(shafts)
    )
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

    source_count = len(shafts) if head_source_count is None else int(head_source_count)
    lw_source = shaft_linewidths if head_linewidths is None else head_linewidths

    if _is_per_item_color_ndarray(facecolors, source_count):
        polygon_facecolors = facecolors[polygon_sources]
    elif _is_per_item_color_list(facecolors, source_count):
        polygon_facecolors = [
            facecolors[int(source_idx)] for source_idx in polygon_sources
        ]
    else:
        polygon_facecolors = facecolors

    if _is_per_item_color_ndarray(edgecolors, source_count):
        polygon_edgecolors = edgecolors[polygon_sources]
    elif _is_per_item_color_list(edgecolors, source_count):
        polygon_edgecolors = [
            edgecolors[int(source_idx)] for source_idx in polygon_sources
        ]
    else:
        polygon_edgecolors = edgecolors

    if isinstance(lw_source, np.ndarray):
        polygon_linewidths = np.maximum(
            lw_source[polygon_sources] * 0.5, 0.5
        )
    elif np.isscalar(lw_source):
        polygon_linewidths = max(float(lw_source) * 0.5, 0.5)
    else:
        polygon_linewidths = [
            max(float(lw_source[int(source_idx)]) * 0.5, 0.5)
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
