"""Scatter plotting and public API for display-space-thinned stippling.

Author: Qianye Su <suqianye2000@gmail.com>
Copyright (c) 2025-2026 Qianye Su
Created: 2026-04-03
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, overload

import matplotlib.pyplot as plt

from ._core import scatter_engine as _scatter_engine
from ._shared.axes import _is_cartopy_crs_like, _looks_like_axes
from ._shared.coords import (
    _is_xarray_dataarray,
    _resolve_dataarray_2d_coords,
)

if TYPE_CHECKING:  # pragma: no cover
    import xarray as xr  # noqa: TID251  # pragma: no cover
    from matplotlib.axes import Axes  # pragma: no cover
    from matplotlib.collections import PathCollection  # pragma: no cover

__all__ = ["scatter"]


def _array_scatter(
    ax,
    x: Any,
    y: Any,
    s: Any = None,
    c: Any = None,
    **kwargs: Any,
):
    """Compatibility wrapper around the internal scatter rendering engine."""
    return _scatter_engine._scatter_impl(
        ax,
        x,
        y,
        s=s,
        c=c,
        **kwargs,
    )


@overload
def scatter(
    ax: Axes,
    x: Any,
    y: Any,
    s: Any = None,
    c: Any = None,
    /,
    *,
    color: Any = None,
    linewidth: Any = None,
    linewidths: Any = None,
    facecolor: Any = None,
    facecolors: Any = None,
    edgecolor: Any = None,
    edgecolors: Any = None,
    vmin: float | None = None,
    vmax: float | None = None,
    where: Any = None,
    mask: Any = None,
    density: Any = None,
    distance: float | None = None,
    min_distance: float | None = None,
    placement: Literal["auto", "points", "cells", "pattern"] | None = "auto",
    pattern: Literal["hex", "ncl", "poisson", "blue_noise"] | None = None,
    angle: float | None = None,
    thin_method: Literal["greedy", "hexbin", "poisson"] | None = None,
    priority: Any = None,
    seed: int | None = None,
    transform: Any = None,
    zorder: float | None = None,
    **kwargs: Any,
) -> PathCollection: ...


@overload
def scatter(
    x: Any,
    y: Any,
    s: Any = None,
    c: Any = None,
    /,
    *,
    ax: Axes | None = None,
    color: Any = None,
    linewidth: Any = None,
    linewidths: Any = None,
    facecolor: Any = None,
    facecolors: Any = None,
    edgecolor: Any = None,
    edgecolors: Any = None,
    vmin: float | None = None,
    vmax: float | None = None,
    where: Any = None,
    mask: Any = None,
    density: Any = None,
    distance: float | None = None,
    min_distance: float | None = None,
    placement: Literal["auto", "points", "cells", "pattern"] | None = "auto",
    pattern: Literal["hex", "ncl", "poisson", "blue_noise"] | None = None,
    angle: float | None = None,
    thin_method: Literal["greedy", "hexbin", "poisson"] | None = None,
    priority: Any = None,
    seed: int | None = None,
    transform: Any = None,
    zorder: float | None = None,
    **kwargs: Any,
) -> PathCollection: ...


@overload
def scatter(
    ax: Axes,
    mask_da: xr.DataArray,
    /,
    *,
    s: Any = None,
    c: Any = None,
    color: Any = None,
    linewidth: Any = None,
    linewidths: Any = None,
    facecolor: Any = None,
    facecolors: Any = None,
    edgecolor: Any = None,
    edgecolors: Any = None,
    vmin: float | None = None,
    vmax: float | None = None,
    density: Any = None,
    distance: float | None = None,
    min_distance: float | None = None,
    placement: Literal["auto", "points", "cells", "pattern"] | None = "auto",
    pattern: Literal["hex", "ncl", "poisson", "blue_noise"] | None = None,
    angle: float | None = None,
    thin_method: Literal["greedy", "hexbin", "poisson"] | None = None,
    priority: Any = None,
    seed: int | None = None,
    transform: Any = None,
    zorder: float | None = None,
    **kwargs: Any,
) -> PathCollection: ...


@overload
def scatter(
    mask_da: xr.DataArray,
    /,
    *,
    ax: Axes | None = None,
    s: Any = None,
    c: Any = None,
    color: Any = None,
    linewidth: Any = None,
    linewidths: Any = None,
    facecolor: Any = None,
    facecolors: Any = None,
    edgecolor: Any = None,
    edgecolors: Any = None,
    vmin: float | None = None,
    vmax: float | None = None,
    density: Any = None,
    distance: float | None = None,
    min_distance: float | None = None,
    placement: Literal["auto", "points", "cells", "pattern"] | None = "auto",
    pattern: Literal["hex", "ncl", "poisson", "blue_noise"] | None = None,
    angle: float | None = None,
    thin_method: Literal["greedy", "hexbin", "poisson"] | None = None,
    priority: Any = None,
    seed: int | None = None,
    transform: Any = None,
    zorder: float | None = None,
    **kwargs: Any,
) -> PathCollection: ...


@overload
def scatter(
    ax: Axes | None = None,
    /,
    *,
    where: xr.DataArray | None = None,
    mask: xr.DataArray | None = None,
    s: Any = None,
    c: Any = None,
    color: Any = None,
    linewidth: Any = None,
    linewidths: Any = None,
    facecolor: Any = None,
    facecolors: Any = None,
    edgecolor: Any = None,
    edgecolors: Any = None,
    vmin: float | None = None,
    vmax: float | None = None,
    density: Any = None,
    distance: float | None = None,
    min_distance: float | None = None,
    placement: Literal["auto", "points", "cells", "pattern"] | None = "auto",
    pattern: Literal["hex", "ncl", "poisson", "blue_noise"] | None = None,
    angle: float | None = None,
    thin_method: Literal["greedy", "hexbin", "poisson"] | None = None,
    priority: Any = None,
    seed: int | None = None,
    transform: Any = None,
    zorder: float | None = None,
    **kwargs: Any,
) -> PathCollection: ...


def scatter(
    *args: Any,
    ax: Axes | None = None,
    s: Any = None,
    c: Any = None,
    color: Any = None,
    linewidth: Any = None,
    linewidths: Any = None,
    facecolor: Any = None,
    facecolors: Any = None,
    edgecolor: Any = None,
    edgecolors: Any = None,
    vmin: float | None = None,
    vmax: float | None = None,
    where: Any = None,
    mask: Any = None,
    density: Any = None,
    distance: float | None = None,
    min_distance: float | None = None,
    placement: Literal["auto", "points", "cells", "pattern"] | None = "auto",
    pattern: Literal["hex", "ncl", "poisson", "blue_noise"] | None = None,
    angle: float | None = None,
    thin_method: Literal["greedy", "hexbin", "poisson"] | None = None,
    priority: Any = None,
    seed: int | None = None,
    transform: Any = None,
    zorder: float | None = None,
    **kwargs: Any,
) -> PathCollection:
    """Scatter points with optional NCL-style display-space thinning.

    This is the public plotting entry point exposed by ``skyborn.plot``.
    It keeps a Matplotlib-compatible calling convention while adding the
    display-space thinning workflow needed for gridded stippling use cases such
    as significance masks on map projections and vertical cross-sections.

    Unlike a simple ``x[::step], y[::step]`` subsampling strategy, Skyborn
    first transforms candidate points into the current display geometry and then
    thins them there. That means the visible stipple density responds to the
    actual projection, axes aspect ratio, and panel extent seen by the user.

    Supported call styles
    ---------------------
    Matplotlib-style
        ``scatter(ax, x, y, ...)``
        ``scatter(x, y, ..., ax=ax)``
        ``scatter(x, y, ...)``
        ``scatter(x, y, s, c, ...)``
    xarray DataArray mask-style
        ``scatter(ax, where=mask_da, ...)``
        ``scatter(ax, mask=mask_da, ...)``
        ``scatter(where=mask_da, ...)``
        ``scatter(ax, mask_da, ...)``

    Parameters
    ----------
    ax : matplotlib.axes.Axes, optional
        Target axes. If omitted, ``matplotlib.pyplot.gca()`` is used.
    x, y : array-like
        Coordinate specification for the points to draw. Supported forms are:

        - paired 1D point coordinates, where ``x[i]`` and ``y[i]`` already
          describe one point each,
        - 1D rectilinear grid axes, which are expanded internally with
          ``numpy.meshgrid`` when a gridded mask or style field is supplied,
        - or 2D meshgrid-like coordinate arrays.
    s : scalar or array-like, optional
        Marker size passed through to ``matplotlib.axes.Axes.scatter``. If an
        array is supplied, it may be defined on the full grid, on the masked
        candidate set, or on the already flattened point list.
    c : color-like or array-like, optional
        Marker color argument passed through to ``Axes.scatter``. Array-like
        color fields follow the same subsetting rules as ``s``.
    color : color-like or array-like, optional
        Compatibility alias for ``c``. This is useful when matching plotting
        helpers that prefer the ``color=`` spelling while still preserving
        Matplotlib scatter semantics for numeric color fields.
    linewidth : scalar or array-like, optional
        Compatibility alias for ``linewidths``.
    facecolor : color-like or array-like, optional
        Compatibility alias for ``facecolors``.
    edgecolor : color-like or array-like, optional
        Compatibility alias for ``edgecolors``.
    linewidths, facecolors, edgecolors
        Native Matplotlib scatter styling arguments. Array-like values follow
        the same retained-point subsetting rules as ``s`` and ``c``.
    vmin, vmax : float, optional
        Colormap range controls forwarded to ``Axes.scatter``.
    where, mask : array-like, optional
        Candidate-selection mask. Use only one of them. For gridded stippling,
        these are typically 2D boolean or numeric fields aligned with the input
        grid. Numeric masks follow NumPy truthiness, while NaN values are
        treated as invalid rather than truthy.
    density : float, optional
        Relative stipple density. Larger values retain more points. When
        omitted, gridded inputs use the default NCL-style spacing rule and
        paired 1D points keep all points.
    distance : float, optional
        Explicit isotropic display-space thinning distance normalized by
        ``max(axes_width_px, axes_height_px)``. Use this when an exact spacing
        threshold is preferred over the relative ``density`` control.
    min_distance : float, optional
        Backward-compatible alias for ``distance``.
    placement : {"auto", "points", "cells", "pattern"}, optional
        Controls where gridded stipple candidates are generated before
        rendering. ``"points"`` keeps the original node-based behavior using
        isotropic display-space thinning. ``"cells"`` fills selected grid cells
        with interior candidates before thinning (or delegates to global
        pattern clipping when ``pattern=`` is supplied). ``"pattern"`` generates
        a phase-locked isotropic global lattice (or Poisson-disk distribution)
        in display pixels and clips it directly against selected grid-cell
        quads, ensuring seamless density across mixed-resolution masks and map
        projections. The default ``"auto"`` uses ``"pattern"`` when ``pattern=``
        is specified and ``"points"`` otherwise.
    pattern : {"hex", "ncl", "poisson", "blue_noise"}, optional
        Global display-space pattern used when ``placement="pattern"`` (default
        ``"hex"``):

        - ``"hex"``: 60-degree close-packed hexagonal lattice (default), giving
          equidistant 6-neighbor clearance and minimal Moire interference.
        - ``"ncl"``: rotated integer lattice matching ``NCAR/ncl`` ``SFNORM``
          (default ``angle=45.0``).
        - ``"poisson"`` / ``"blue_noise"``: deterministic Bridson Poisson-disk
          distribution with no directional lattice spikes.
    angle : float, optional
        Rotation angle in degrees for ``placement="pattern"``. Defaults to
        ``0.0`` for ``pattern="hex"`` and ``45.0`` for ``pattern="ncl"``.
    thin_method : {"greedy", "hexbin", "poisson"}, optional
        Thinning strategy for ``placement="points"`` or non-pattern
        ``placement="cells"`` (default ``"greedy"``):

        - ``"greedy"``: scan-order (or priority-order) isotropic
          minimum-distance culling.
        - ``"hexbin"``: permutation-invariant isotropic hexagonal-bin center
          selection that strictly preserves original input coordinates.
        - ``"poisson"``: deterministic hash-shuffled maximal Poisson-disk
          thinning.
    priority : array-like, optional
        Optional importance field aligned with the input points or grid (using
        the same shape/subsetting rules as ``s`` and ``c``). Higher finite
        values are retained first whenever candidates compete within the
        minimum isotropic distance threshold; ``NaN`` entries have lowest
        priority.
    seed : int, optional
        Deterministic integer seed in ``[0, 2**64 - 1]`` used by
        ``pattern="poisson"`` and ``thin_method="poisson"``.
    transform : optional
        Source coordinate transform. Standard Matplotlib transforms are passed
        through directly. Cartopy CRS-like objects are converted to the
        matching Matplotlib transform automatically.
    zorder : float, optional
        Matplotlib z-order of the generated scatter collection.
    **kwargs
        Additional keyword arguments forwarded to ``Axes.scatter`` after any
        array-like values have been subset to the retained points.

    Returns
    -------
    matplotlib.collections.PathCollection
        The scatter collection returned by ``Axes.scatter``.
    """

    has_kw_dataarray_mask = _is_xarray_dataarray(where) or _is_xarray_dataarray(mask)
    if not args and not has_kw_dataarray_mask:
        raise TypeError("scatter() expects at least x and y positional arguments")

    call_kwargs = dict(kwargs)
    for opt_name, opt_val in (
        ("color", color),
        ("linewidth", linewidth),
        ("linewidths", linewidths),
        ("facecolor", facecolor),
        ("facecolors", facecolors),
        ("edgecolor", edgecolor),
        ("edgecolors", edgecolors),
        ("vmin", vmin),
        ("vmax", vmax),
    ):
        if opt_val is not None:
            call_kwargs[opt_name] = opt_val

    remaining_args = list(args)

    if remaining_args and _looks_like_axes(remaining_args[0]):
        if ax is not None:
            raise TypeError("scatter() received Axes both positionally and via ax=")
        ax = remaining_args.pop(0)

    if ax is None:
        ax = plt.gca()

    if len(remaining_args) == 0 and has_kw_dataarray_mask:
        if where is not None and mask is not None:
            raise ValueError("Use only one of 'where' or 'mask'")
        selector_key = "where" if where is not None else "mask"
        selector_da = where if where is not None else mask
        x, y, aligned_mask, _, _ = _resolve_dataarray_2d_coords(selector_da, role=selector_key)
        if selector_key == "where":
            where = aligned_mask
        else:
            mask = aligned_mask
    elif len(remaining_args) == 1 and _is_xarray_dataarray(remaining_args[0]):
        if where is not None or mask is not None:
            raise ValueError("Pass the selection mask either positionally or via 'where'/'mask', not both")
        selector_da = remaining_args.pop(0)
        x, y, aligned_mask, _, _ = _resolve_dataarray_2d_coords(selector_da, role="mask")
        where = aligned_mask
    else:
        if len(remaining_args) < 2:
            raise TypeError("scatter() requires x and y arguments")
        if len(remaining_args) > 4:
            raise TypeError("scatter() received too many positional arguments")

        x = remaining_args.pop(0)
        y = remaining_args.pop(0)
        if remaining_args:
            if s is not None:
                raise TypeError("scatter() got multiple values for argument 's'")
            s = remaining_args.pop(0)
        if remaining_args:
            if c is not None:
                raise TypeError("scatter() got multiple values for argument 'c'")
            c = remaining_args.pop(0)

    if _is_cartopy_crs_like(transform):
        # Keep the public API ergonomic for Cartopy users: they can pass a CRS
        # object just like in ordinary Matplotlib/Cartopy plotting code.
        transform = transform._as_mpl_transform(ax)

    return _array_scatter(
        ax,
        x,
        y,
        s=s,
        c=c,
        where=where,
        mask=mask,
        density=density,
        distance=distance,
        min_distance=min_distance,
        placement=placement,
        pattern=pattern,
        angle=angle,
        thin_method=thin_method,
        priority=priority,
        seed=seed,
        transform=transform,
        zorder=zorder,
        **call_kwargs,
    )
