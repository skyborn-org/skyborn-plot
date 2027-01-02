"""Public text and label-placement API for Skyborn plots."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt

from ._core import repel_engine as _repel_engine
from ._core.result import RepelLabelSet
from ._shared.axes import _looks_like_axes

__all__ = [
    "RepelLabelSet",
    "repel_labels",
]

_UNSET = object()


def repel_labels(
    *args: Any,
    transform: Any = None,
    padding_pt: float = 2.0,
    point_padding_pt: float = 4.0,
    avoid_points: bool = True,
    avoid_xy: Any = None,
    objects: Any = None,
    only_move: dict[str, str] | None = None,
    arrowprops: dict[str, Any] | None = None,
    ensure_inside_axes: bool = True,
    expand_axes: bool | float | tuple[float, float] | None = None,
    leader_lines: bool = True,
    leader_min_dist_pt: float = 6.0,
    leader_kwargs: dict[str, Any] | None = None,
    max_iter: int = 800,
    force_repel: float = 1.0,
    force_pull: float = 0.02,
    xlim_pad_pt: float = 3.0,
    ylim_pad_pt: float = 3.0,
    seed: int | None = 0,
    text_kwargs: dict[str, Any] | None = None,
    ax: Any = None,
    **solver_kwargs: Any,
) -> RepelLabelSet:
    """Place or adjust Matplotlib text labels with a Pure-Rust force-directed repulsion solver.

    Supports both creating labeled annotations directly on an axes and
    adjusting an existing list of Matplotlib ``Text`` artists in place. Operates
    in display pixel coordinates so regular Cartesian, log-scale, ``PolarAxes``,
    and Cartopy ``GeoAxes`` plots behave consistently across figure resizes and
    axis zoom updates.

    Supported call styles
    ---------------------
    - ``repel_labels(ax, x, y, labels, ...)``
    - ``repel_labels(x, y, labels, ax=ax, ...)``
    - ``repel_labels(ax, texts, ...)``
    - ``repel_labels(texts, ax=ax, ...)``

    Parameters
    ----------
    ax : matplotlib.axes.Axes, optional
        Target axes. When omitted, uses ``texts[0].axes`` in artist mode or
        falls back to ``matplotlib.pyplot.gca()``.
    x, y : array-like
        1D anchor coordinates for labels.
    labels : sequence of str
        Label strings matching ``x`` and ``y``.
    texts : sequence of matplotlib.text.Text
        Existing ``Text`` artists to repel in place.
    transform : optional
        Matplotlib ``Transform`` or Cartopy CRS describing ``x, y`` (and
        ``avoid_xy``) coordinates. On projected Cartopy ``GeoAxes``, pass
        ``transform=ccrs.PlateCarree()`` for geographic lon/lat degrees (or
        ``transform=ax.projection`` / ``transform=ax.transData`` for projected
        coordinates).
    padding_pt : float, default: 2.0
        Padding around each label bounding box in typographic points.
    point_padding_pt : float, default: 4.0
        Clearance buffer around anchor markers and ``avoid_xy`` obstacles in points.
    avoid_points : bool, default: True
        Whether label boxes repel away from the anchor points ``(x, y)``.
    avoid_xy : (M, 2) array-like or (ox, oy), optional
        Additional point obstacles to avoid in display space.
    objects : Artist, PlotSet, Bbox, or sequence thereof, optional
        Skyborn plot sets (``CurlyVectorPlotSet``, ``StreamlinePlotSet``,
        ``RepelLabelSet``, ``ProjectedRasterPlotSet``, ``LicPlotSet``,
        ``GradientFillBetween``), Matplotlib artists (``Line2D``,
        ``LineCollection``, ``PolyCollection``, ``PathCollection``,
        ``ContourSet`` including ``arrow_contour`` and ``shadow_contourf``,
        ``Patch``, ``Legend``, ``Text``, containers), or display-space
        ``Bbox`` instances to repel labels away from.
    only_move : dict[str, str], optional
        Per-force directional constraints matching ``adjustText``: keys may be
        ``"text"``, ``"static"``, ``"explode"``, and ``"pull"``, and values may
        be ``""``, ``"x"``, ``"y"``, ``"xy"``, ``"+x"``, ``"-x"``, ``"+y"``,
        ``"-y"``, or valid combinations.
    arrowprops : dict, optional
        When provided, render ``matplotlib.patches.FancyArrowPatch`` connectors
        from repelled label edges to anchors instead of a straight
        ``LineCollection``. Supports ``arrowstyle``, ``connectionstyle``,
        ``color``, ``lw``, etc.
    ensure_inside_axes : bool, default: True
        Whether repelled label boxes are clamped inside the axes bounds.
    expand_axes : bool, float, or (fx, fy), optional
        Expand axes limits once before layout (e.g. ``(1.15, 1.15)`` or
        ``True`` for ``(1.1, 1.1)``) so crowded edge labels have extra margin.
    leader_lines : bool, default: True
        Draw connector lines (or arrows when ``arrowprops`` is set) from anchors
        to repelled box edges.
    leader_min_dist_pt : float, default: 6.0
        Minimum anchor-to-box-edge distance (in points) required to draw a leader line.
    leader_kwargs : dict, optional
        Keyword arguments passed to Matplotlib ``LineCollection`` for leader lines.
    max_iter : int, default: 800
        Maximum force-directed iterations.
    force_repel : float, default: 1.0
        Repulsion push strength multiplier.
    force_pull : float, default: 0.02
        Anchor-tether spring force applied to non-colliding labels while settling.
    xlim_pad_pt, ylim_pad_pt : float, default: 3.0
        Inner axes-margin padding keeping repelled boxes inside axes bounds.
    seed : int or None, default: 0
        Deterministic solver seed (``None`` picks a fresh random seed).
    text_kwargs : dict, optional
        Extra keyword arguments forwarded to ``ax.text(...)`` when creating labels.
    **solver_kwargs : Any
        Optional fine-tuning overrides for the Rust ``RepelConfig``
        (``init_offset_x_pt``, ``init_offset_y_pt``, ``overlap_push_gain``,
        ``overlap_push_bias_pt``, ``max_step_pt``, ``spring_decay_frac``,
        ``early_stop_min_iter``, ``settle_eps_pt``, ``broadphase_threshold``,
        ``fallback_rings``, ``fallback_angles``, ``fallback_min_radius_pt``,
        ``fallback_max_radius_pt``, ``leader_inset_pt``, ``momentum``,
        ``bias_min_frac``, ``stall_patience``).

    Returns
    -------
    RepelLabelSet
        Container exposing ``.texts``, ``.leaders``, ``.arrows``, ``.overlaps``,
        ``.point_overlaps``, ``.iterations``, ``.positions``, ``.refresh()``,
        ``.set_clip_path()``, ``.set_visible()``, ``.set_zorder()``, and
        ``.remove()``.
    """
    kw = dict(solver_kwargs)
    kw_x = kw.pop("x", _UNSET)
    kw_y = kw.pop("y", _UNSET)
    kw_labels = kw.pop("labels", _UNSET)
    kw_texts = kw.pop("texts", _UNSET)

    axes = ax
    rest = args
    if args and _looks_like_axes(args[0]):
        if axes is not None:
            raise TypeError("repel_labels() received axes both positionally and via ax=")
        axes = args[0]
        rest = args[1:]

    x_val: Any = None
    y_val: Any = None
    labels_val: Any = None
    texts_val: Any = None

    if len(rest) == 3:
        if any(item is not _UNSET for item in (kw_x, kw_y, kw_labels, kw_texts)):
            raise TypeError("Duplicate positional and keyword label arguments")
        x_val, y_val, labels_val = rest
    elif len(rest) == 1:
        if any(item is not _UNSET for item in (kw_x, kw_y, kw_labels, kw_texts)):
            raise TypeError("Duplicate positional and keyword text arguments")
        texts_val = rest[0]
    elif len(rest) == 0:
        if kw_texts is not _UNSET:
            if any(item is not _UNSET for item in (kw_x, kw_y, kw_labels)):
                raise TypeError("Pass either (x, y, labels) or texts, not both")
            texts_val = kw_texts
        elif kw_x is not _UNSET and kw_y is not _UNSET and kw_labels is not _UNSET:
            x_val, y_val, labels_val = kw_x, kw_y, kw_labels
        else:
            raise TypeError(
                "repel_labels() expects (ax, x, y, labels), (x, y, labels), (ax, texts), or (texts)"
            )
    else:
        raise TypeError("repel_labels() expects (ax, x, y, labels), (x, y, labels), (ax, texts), or (texts)")

    if axes is None:
        if texts_val is not None:
            texts_seq = list(texts_val)
            texts_val = texts_seq
            if texts_seq and getattr(texts_seq[0], "axes", None) is not None:
                axes = texts_seq[0].axes
        if axes is None:
            axes = plt.gca()

    return _repel_engine._repel_labels_impl(
        axes,
        x=x_val,
        y=y_val,
        labels=labels_val,
        texts=texts_val,
        transform=transform,
        padding_pt=padding_pt,
        point_padding_pt=point_padding_pt,
        avoid_points=avoid_points,
        avoid_xy=avoid_xy,
        objects=objects,
        only_move=only_move,
        arrowprops=arrowprops,
        ensure_inside_axes=ensure_inside_axes,
        expand_axes=expand_axes,
        leader_lines=leader_lines,
        leader_min_dist_pt=leader_min_dist_pt,
        leader_kwargs=leader_kwargs,
        max_iter=max_iter,
        force_repel=force_repel,
        force_pull=force_pull,
        xlim_pad_pt=xlim_pad_pt,
        ylim_pad_pt=ylim_pad_pt,
        seed=seed,
        text_kwargs=text_kwargs,
        solver_overrides=kw,
    )
