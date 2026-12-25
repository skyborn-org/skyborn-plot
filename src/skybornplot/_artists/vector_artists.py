"""Low-level vector artist sizing helpers for Skyborn plots."""

from __future__ import annotations

from contextlib import suppress

import matplotlib as mpl
import matplotlib.collections as mcollections
import matplotlib.colors as mcolors
import numpy as np
from matplotlib.artist import allow_rasterization

from .._shared.coords import _coerce_matching_plot_field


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
    head_linewidths=None,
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
    head_linewidths : array-like of float, optional
        Optional per-head linewidths aligned with ``head_segments``. Defaults
        to reusing ``shaft_linewidths`` indexed by ``source_positions``.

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

    head_lw_arr = (
        np.asarray(head_linewidths, dtype=float)
        if head_linewidths is not None
        else None
    )
    if head_lw_arr is not None and head_lw_arr.shape != (len(head_segments),):
        raise ValueError("head_linewidths must match head_segments")

    if len(source_positions) > 1 and np.any(
        source_positions[1:] < source_positions[:-1]
    ):
        order = np.argsort(source_positions, kind="stable")
        source_positions = source_positions[order]
        head_segments = head_segments[order]
        if head_lw_arr is not None:
            head_lw_arr = head_lw_arr[order]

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
        elif head_lw_arr is not None:
            line_widths = np.empty(total_streamlines, dtype=float)
            line_widths[0::2] = shaft_linewidths
            line_widths[1::2] = head_lw_arr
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
    elif head_lw_arr is not None:
        line_widths = np.empty(total_streamlines, dtype=float)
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
        if line_widths is not None:
            if head_lw_arr is not None:
                line_widths[cursor] = shaft_linewidths[idx]
                if seg_count > 0:
                    line_widths[cursor + 1 : cursor + 1 + seg_count] = head_lw_arr[
                        seg_start:seg_end
                    ]
            elif not widths_is_ndarray:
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
    flat_polygons = np.asarray(display_polygons, dtype=float).reshape(-1, 2)
    try:
        data_points = display_points_to_data_fn(
            transform,
            flat_polygons,
            inverse_transform=inverse_transform,
            allow_partial=True,
        )
    except TypeError as err:
        if "allow_partial" not in str(err):
            raise
        data_points = display_points_to_data_fn(
            transform,
            flat_polygons,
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


class _DynamicGeometry:
    """Rebuild existing artists when a draw changes their display transform or size."""

    def __init__(self, result, transform, rebuild) -> None:
        self.result = result
        self.transform = transform
        self.rebuild = rebuild
        self.view = self._view()

    def _view(self):
        axes = self.result.axes
        dpi = (
            float(axes.figure.dpi)
            if getattr(axes, "figure", None) is not None
            else 0.0
        )
        return (
            tuple(axes.bbox.bounds),
            tuple(axes.viewLim.bounds),
            tuple(self.transform.get_affine().get_matrix().flat),
            axes.get_xscale(),
            axes.get_yscale(),
            dpi,
        )

    def refresh(self) -> None:
        view = self._view()
        if view != self.view:
            self.view = view
            self.rebuild(existing_result=self.result)


class _DynamicGeometryOnDraw:
    geometry = None

    @allow_rasterization
    def draw(self, renderer) -> None:
        if self.geometry is not None:
            self.geometry.refresh()
        super().draw(renderer)


class _DynamicLineCollection(_DynamicGeometryOnDraw, mcollections.LineCollection):
    pass


class _DynamicPolyCollection(_DynamicGeometryOnDraw, mcollections.PolyCollection):
    pass


def _resolve_cmap(cmap, *, allow_none=False):
    if cmap is None:
        return None if allow_none else mpl.colormaps.get_cmap(None)
    if isinstance(cmap, mcolors.Colormap):
        return cmap
    return mpl.colormaps.get_cmap(cmap)


def _finite_plot_field_values(field, field_name):
    """Return finite values from a style field or fail fast with a clear error."""
    finite_values = np.asarray(field, dtype=float)
    finite_values = finite_values[np.isfinite(finite_values)]
    if finite_values.size == 0:
        raise ValueError(
            f"{field_name} field must contain at least one finite value after masking"
        )
    return finite_values


def _coerce_style_fields(
    color,
    linewidth,
    grid_shape,
    *,
    existing_result=None,
    cmap=None,
    norm=None,
    vmin=None,
    vmax=None,
):
    """Validate and resolve 2D color/linewidth fields plus colormap/norm defaults."""
    color_field, color_is_field = _coerce_matching_plot_field(color, grid_shape)
    if color_field is None and color_is_field:
        raise ValueError(
            "If 'color' is given, it must match the shape of the (x, y) grid"
        )
    line_width_field, linewidth_is_field = _coerce_matching_plot_field(
        linewidth, grid_shape
    )
    if line_width_field is None and linewidth_is_field:
        raise ValueError(
            "If 'linewidth' is given, it must match the shape of the (x, y) grid"
        )

    use_multicolor_lines = color_field is not None
    color_default = None
    line_width_default = linewidth
    if use_multicolor_lines:
        finite_color_values = _finite_plot_field_values(color_field, "color")
        color_default = float(np.mean(finite_color_values))
        if existing_result is not None:
            norm = existing_result.lines.norm
            cmap = existing_result.lines.cmap
        else:
            if norm is None:
                norm = mcolors.Normalize(
                    float(np.min(finite_color_values))
                    if vmin is None
                    else float(vmin),
                    float(np.max(finite_color_values))
                    if vmax is None
                    else float(vmax),
                )
            cmap = _resolve_cmap(cmap)
    if line_width_field is not None:
        finite_line_width_values = _finite_plot_field_values(
            line_width_field, "linewidth"
        )
        line_width_default = float(np.mean(finite_line_width_values))

    return (
        color_field,
        line_width_field,
        use_multicolor_lines,
        color_default,
        line_width_default,
        cmap,
        norm,
    )


def _min_positive_finite(values) -> float | None:
    """Return the smallest strictly positive finite coordinate value, or ``None``."""
    arr = np.asarray(values, dtype=float)
    pos = arr[np.isfinite(arr) & (arr > 0.0)]
    if pos.size == 0:
        return None
    return float(np.min(pos))


def _update_axes_datalim_for_grid(
    axes,
    x_min,
    y_min,
    x_max,
    y_max,
    transform,
    *,
    existing_result=None,
    x_minpos=None,
    y_minpos=None,
):
    """Update axes data limits on initial creation and apply aspect ratio."""
    if existing_result is None and transform is axes.transData:
        pts = [[float(x_min), float(y_min)], [float(x_max), float(y_max)]]
        if x_minpos is not None or y_minpos is not None:
            px = float(x_minpos) if x_minpos is not None else float(x_max)
            py = float(y_minpos) if y_minpos is not None else float(y_max)
            if np.isfinite(px) and np.isfinite(py):
                pts.append([px, py])
        axes.update_datalim(np.asarray(pts, dtype=float))
        axes.autoscale_view()
    if existing_result is None:
        axes.apply_aspect()


def _sync_zero_field_text(axes, existing_text, label_text, *, has_vectors, zorder):
    """Create, update, or remove the centered zero-field axes label artist."""
    if has_vectors or label_text is None:
        if existing_text is not None:
            if hasattr(existing_text, "set_visible"):
                existing_text.set_visible(False)
            if hasattr(existing_text, "remove"):
                try:
                    existing_text.remove()
                except (ValueError, NotImplementedError):
                    pass
        return None

    if existing_text is not None:
        existing_text.set_text(label_text)
        existing_text.set_visible(True)
        return existing_text

    return axes.text(
        0.5,
        0.5,
        label_text,
        transform=axes.transAxes,
        ha="center",
        va="center",
        zorder=zorder,
    )


def _should_use_empty_colormapping(
    color,
    grid_shape,
    *,
    cmap=None,
    norm=None,
    vmin=None,
    vmax=None,
    color_is_magnitude: bool = False,
) -> bool:
    """Return whether an empty/all-NaN plot should still configure colormapping."""
    if color_is_magnitude or cmap is not None or norm is not None:
        return True
    if vmin is not None or vmax is not None:
        return True
    return _coerce_matching_plot_field(color, grid_shape)[0] is not None


def _handle_empty_magnitude_result(
    axes,
    *,
    existing_result,
    artist_transform,
    zorder,
    alpha,
    rasterized,
    resolved_zero_label,
    build_result_fn,
    cmap=None,
    norm=None,
    vmin=None,
    vmax=None,
    use_colormapping=False,
):
    """Update or construct an empty artist container when no finite vectors exist."""
    if existing_result is not None:
        existing_result.lines.set_segments([])
        if existing_result.lines.get_array() is not None:
            existing_result.lines.set_array(np.empty(0, dtype=float))
        if existing_result.arrows:
            existing_result.arrows[0].set_verts([])
            existing_result.arrows[0]._skyborn_head_scalars = np.empty(0, dtype=float)
        existing_result.zero_field_text = _sync_zero_field_text(
            axes,
            getattr(existing_result, "zero_field_text", None),
            resolved_zero_label,
            has_vectors=False,
            zorder=zorder,
        )
        return existing_result

    lc_kwargs = {
        "transform": artist_transform,
        "zorder": zorder,
        "alpha": alpha,
        "capstyle": "butt",
        "joinstyle": "round",
    }
    if use_colormapping:
        resolved_cmap = _resolve_cmap(cmap)
        resolved_norm = (
            norm if norm is not None else mcolors.Normalize(vmin=vmin, vmax=vmax)
        )
        lc_kwargs["cmap"] = resolved_cmap
        lc_kwargs["norm"] = resolved_norm

    lc = _DynamicLineCollection([], **lc_kwargs)
    if use_colormapping:
        lc.set_array(np.empty(0, dtype=float))
        if vmin is not None or vmax is not None:
            lc.set_clim(vmin, vmax)
    if rasterized is not None:
        lc.set_rasterized(bool(rasterized))
    axes.add_collection(lc, autolim=False)
    zero_field_text = _sync_zero_field_text(
        axes,
        None,
        resolved_zero_label,
        has_vectors=False,
        zorder=zorder,
    )
    return build_result_fn(lc, zero_field_text)


def _bind_filled_head_colormap_sync(
    lines,
    heads,
    *,
    sync_face: bool,
    sync_edge: bool,
) -> None:
    """Keep filled arrowhead RGBA colors synced with LineCollection colormap edits."""
    prev_cid = getattr(lines, "_skyborn_head_sync_cid", None)
    if prev_cid is not None:
        with suppress(AttributeError, KeyError, RuntimeError, TypeError, ValueError):
            lines.callbacks.disconnect(prev_cid)
        lines._skyborn_head_sync_cid = None

    if heads is None or not (sync_face or sync_edge):
        return

    def _on_lines_changed(mappable) -> None:
        scalars = getattr(heads, "_skyborn_head_scalars", None)
        if scalars is None or len(scalars) == 0:
            return
        if mappable.norm is not None and not mappable.norm.scaled():
            arr = mappable.get_array()
            if arr is not None and len(arr) > 0:
                finite = np.asarray(arr, dtype=float)
                finite = finite[np.isfinite(finite)]
                if finite.size > 0:
                    mappable.norm.autoscale_None(finite)
        rgba = np.asarray(mappable.to_rgba(scalars, alpha=None), dtype=float)
        if sync_face:
            heads.set_facecolor(rgba)
        if sync_edge:
            heads.set_edgecolor(rgba)

    lines._skyborn_head_sync_cid = lines.callbacks.connect(
        "changed", _on_lines_changed
    )


def _prepare_filled_head_artists_with_style(
    *,
    shafts,
    shaft_colors,
    shaft_linewidths,
    filled_polygons,
    polygon_sources,
    head_scalars,
    facecolor,
    edgecolor,
    cmap,
    norm,
    use_multicolor_lines,
    use_linewidth_field,
    color,
    head_source_count,
    head_linewidths,
):
    """Resolve filled-head colors/edges and assemble shaft + polygon payloads."""
    if use_multicolor_lines and len(filled_polygons) > 0:
        if norm is not None and not norm.scaled():
            scale_values = []
            if shaft_colors is not None:
                shaft_arr = np.asarray(shaft_colors, dtype=float)
                finite_shaft = shaft_arr[np.isfinite(shaft_arr)]
                if finite_shaft.size > 0:
                    scale_values.append(finite_shaft)
            if head_scalars is not None:
                head_arr = np.asarray(head_scalars, dtype=float)
                finite_head = head_arr[np.isfinite(head_arr)]
                if finite_head.size > 0:
                    scale_values.append(finite_head)
            if scale_values:
                norm.autoscale_None(np.concatenate(scale_values))
        head_rgba = np.asarray(cmap(norm(head_scalars)), dtype=float)
    else:
        head_rgba = None
    if facecolor is None:
        filled_facecolors_arg = head_rgba if use_multicolor_lines else color
    else:
        filled_facecolors_arg = facecolor

    if edgecolor is None:
        filled_edgecolors_arg = head_rgba if use_multicolor_lines else color
    elif isinstance(edgecolor, str) and edgecolor.strip().lower() == "face":
        filled_edgecolors_arg = filled_facecolors_arg
    else:
        filled_edgecolors_arg = edgecolor

    return _assemble_filled_head_artists(
        shafts=shafts,
        shaft_colors=shaft_colors,
        shaft_linewidths=shaft_linewidths,
        filled_polygons=filled_polygons,
        polygon_sources=polygon_sources,
        facecolors=filled_facecolors_arg,
        edgecolors=filled_edgecolors_arg,
        use_multicolor_lines=use_multicolor_lines,
        use_linewidth_field=use_linewidth_field,
        head_source_count=head_source_count,
        head_linewidths=head_linewidths,
    )


def _sync_or_create_stream_artists(
    axes,
    *,
    existing_result,
    streamlines,
    line_scalars,
    line_widths,
    filled_polygons,
    polygon_facecolors,
    polygon_edgecolors,
    polygon_linewidths,
    use_multicolor_lines,
    use_filled_heads,
    use_linewidth_field,
    color,
    linewidth,
    cmap,
    norm,
    alpha,
    facecolor,
    edgecolor,
    zorder,
    rasterized,
    artist_transform,
    resolved_zero_label,
    has_vectors,
    polygon_scalars=None,
):
    """Update existing line/arrow collections or create and register new ones."""
    sync_head_face = bool(use_filled_heads and use_multicolor_lines and facecolor is None)
    sync_head_edge = bool(
        use_filled_heads
        and use_multicolor_lines
        and (edgecolor is None or (edgecolor == "face" and facecolor is None))
    )
    resolved_poly_scalars = (
        np.asarray(polygon_scalars, dtype=float)
        if polygon_scalars is not None
        else (np.empty(0, dtype=float) if use_multicolor_lines else None)
    )

    if existing_result is not None:
        existing_result.lines.set_segments(streamlines)
        if use_multicolor_lines:
            existing_result.lines.set_array(
                np.asarray(line_scalars, dtype=float)
                if line_scalars is not None
                else np.empty(0, dtype=float)
            )
            existing_result.lines.update_scalarmappable()
        if use_linewidth_field:
            existing_result.lines.set_linewidth(
                line_widths if line_widths is not None else np.empty(0, dtype=float)
            )
        if use_filled_heads:
            if existing_result.arrows:
                heads = existing_result.arrows[0]
                heads.set_verts(filled_polygons)
                heads._skyborn_head_scalars = resolved_poly_scalars
                if len(filled_polygons) > 0:
                    if use_multicolor_lines:
                        if facecolor is None:
                            heads.set_facecolor(polygon_facecolors)
                        if edgecolor is None or (
                            edgecolor == "face" and facecolor is None
                        ):
                            heads.set_edgecolor(polygon_edgecolors)
                    if use_linewidth_field:
                        heads.set_linewidth(polygon_linewidths)
                _bind_filled_head_colormap_sync(
                    existing_result.lines,
                    heads,
                    sync_face=sync_head_face,
                    sync_edge=sync_head_edge,
                )
            elif len(filled_polygons) > 0:
                heads = _DynamicPolyCollection(
                    filled_polygons,
                    closed=True,
                    transform=artist_transform,
                    facecolors=polygon_facecolors,
                    edgecolors=polygon_edgecolors,
                    linewidths=polygon_linewidths,
                    alpha=alpha,
                    zorder=zorder,
                )
                heads._skyborn_head_scalars = resolved_poly_scalars
                if rasterized is not None:
                    heads.set_rasterized(bool(rasterized))
                heads.geometry = getattr(existing_result.lines, "geometry", None)
                axes.add_collection(heads, autolim=False)
                existing_result.arrows = (heads,)
                _bind_filled_head_colormap_sync(
                    existing_result.lines,
                    heads,
                    sync_face=sync_head_face,
                    sync_edge=sync_head_edge,
                )
        existing_result.zero_field_text = _sync_zero_field_text(
            axes,
            getattr(existing_result, "zero_field_text", None),
            resolved_zero_label,
            has_vectors=has_vectors,
            zorder=zorder,
        )
        return None

    arrows = []
    if use_filled_heads:
        # Keep the collection even when the current viewport has no glyphs.
        # A later pan can reveal them without replacing the user's artist.
        if len(filled_polygons) > 0:
            head_face = polygon_facecolors
            head_edge = polygon_edgecolors
            head_widths = polygon_linewidths
        else:
            head_face = (
                facecolor
                if facecolor is not None
                else ([] if use_multicolor_lines else color)
            )
            head_edge = (
                edgecolor
                if edgecolor is not None
                else ([] if use_multicolor_lines else color)
            )
            head_widths = (
                [] if use_linewidth_field else max(float(linewidth) * 0.5, 0.5)
            )
        heads = _DynamicPolyCollection(
            filled_polygons,
            closed=True,
            transform=artist_transform,
            facecolors=head_face,
            edgecolors=head_edge,
            linewidths=head_widths,
            alpha=alpha,
            zorder=zorder,
        )
        heads._skyborn_head_scalars = resolved_poly_scalars
        arrows.append(heads)

    line_kw = {"zorder": zorder, "capstyle": "butt", "joinstyle": "round"}
    if use_multicolor_lines:
        line_kw["cmap"] = cmap
        line_kw["norm"] = norm
    else:
        line_kw["color"] = color

    if use_linewidth_field:
        line_kw["linewidths"] = (
            line_widths if line_widths is not None else np.empty(0, dtype=float)
        )
    else:
        line_kw["linewidth"] = linewidth
    if alpha is not None:
        line_kw["alpha"] = alpha

    lc = _DynamicLineCollection(streamlines, transform=artist_transform, **line_kw)
    if use_multicolor_lines:
        lc.set_array(
            np.asarray(line_scalars, dtype=float)
            if line_scalars is not None
            else np.empty(0, dtype=float)
        )
        lc.update_scalarmappable()
    if rasterized is not None:
        lc.set_rasterized(bool(rasterized))
    axes.add_collection(lc, autolim=False)

    for artist in arrows:
        if rasterized is not None:
            artist.set_rasterized(bool(rasterized))
        axes.add_collection(artist, autolim=False)
    if arrows:
        _bind_filled_head_colormap_sync(
            lc,
            arrows[0],
            sync_face=sync_head_face,
            sync_edge=sync_head_edge,
        )

    zero_field_text = _sync_zero_field_text(
        axes,
        None,
        resolved_zero_label,
        has_vectors=has_vectors,
        zorder=zorder,
    )
    return lc, tuple(arrows), zero_field_text
