"""Stacked Cartesian axes for vertical profiles with different scales."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any, Literal, TypeVar

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colorbar import Colorbar
from matplotlib.figure import Figure, SubFigure
from matplotlib.gridspec import GridSpecBase, SubplotSpec
from matplotlib.ticker import Formatter

_Scale = Literal["linear", "log"]
_T = TypeVar("_T")


class _SeamFormatter(Formatter):
    """Preserve the original formatter, hiding only a duplicate seam label."""

    def __init__(self, formatter: Formatter, neighbor: Axes, seam: float, *, minor: bool) -> None:
        self._formatter = formatter
        self._neighbor = neighbor
        self._seam = seam
        self._minor = minor

    def set_locs(self, locs):
        super().set_locs(locs)
        self._formatter.set_locs(locs)

    def __call__(self, x, pos=None):
        if math.isclose(x, self._seam, rel_tol=1e-9):
            axis = self._neighbor.yaxis
            for minor in (False, True):
                locs = axis.get_minorticklocs() if minor else axis.get_majorticklocs()
                formatter = axis.get_minor_formatter() if minor else axis.get_major_formatter()
                matches = np.flatnonzero(np.isclose(locs, x, rtol=1e-9, atol=0))
                if matches.size and any(formatter.format_ticks(locs)[i] for i in matches):
                    return ""
            if self._minor:
                locs = self.axis.get_majorticklocs()
                if np.any(np.isclose(locs, x, rtol=1e-9, atol=0)):
                    return ""
        return self._formatter(x, pos)

    def get_offset(self):
        return self._formatter.get_offset()

    def format_data(self, value):
        return self._formatter.format_data(value)

    def format_data_short(self, value):
        return self._formatter.format_data_short(value)


def _as_mappable(result: Any) -> ScalarMappable | None:
    mappable = result if isinstance(result, ScalarMappable) else getattr(result, "lines", None)
    if isinstance(mappable, ScalarMappable) and mappable.get_array() is not None:
        return mappable
    return None


class SplitVerticalAxes:
    """A stack of axes ordered visually from top to bottom.

    Plotting helpers pass the same input data to every segment, with each Axes
    clipping its artists to its own limits. Helpers return a tuple of results
    in the same order as :attr:`axes`.
    """

    def __init__(self, axes: tuple[Axes, ...]) -> None:
        self.axes = axes
        self._mappable: ScalarMappable | None = None

    @property
    def upper(self) -> Axes:
        """Topmost axes."""
        return self.axes[0]

    @property
    def lower(self) -> Axes:
        """Bottommost axes."""
        return self.axes[-1]

    def plot_both(self, fn: Callable[..., _T], *args: Any, **kwargs: Any) -> tuple[_T, ...]:
        """Call ``fn(ax, *args, **kwargs)`` on every panel.

        A function may return a Matplotlib scalar mappable or a Skyborn vector
        result with a mappable ``.lines`` collection. In that case the panels
        share a single normalization and colormap. Explicit bounds are
        preserved, and automatically chosen bounds span the mapped data from
        all panels.
        """
        results = tuple(fn(ax, *args, **kwargs) for ax in self.axes)
        mappables = [m for result in results if (m := _as_mappable(result)) is not None]
        if mappables:
            first = mappables[0]
            norm = first.norm
            # Thinning can retain different scalar samples in different panels.
            # Resolve the union of their independently autoscaled limits before
            # attaching one norm to all the artists. This also preserves a
            # caller-supplied Normalize instance (including non-linear norms).
            limits = [m.get_clim() for m in mappables]
            lower = [lo for lo, _ in limits if lo is not None and math.isfinite(lo)]
            upper = [hi for _, hi in limits if hi is not None and math.isfinite(hi)]
            if lower and upper:
                norm.vmin, norm.vmax = min(lower), max(upper)
            for mappable in mappables[1:]:
                mappable.set_norm(norm)
                mappable.set_cmap(first.cmap)
            self._mappable = first
        return results

    def contourf(self, *args: Any, **kwargs: Any):
        """Draw a filled contour on all panels."""
        return self.plot_both(Axes.contourf, *args, **kwargs)

    def contour(self, *args: Any, **kwargs: Any):
        """Draw contour lines on all panels."""
        return self.plot_both(Axes.contour, *args, **kwargs)

    def arrow_contour(self, *args: Any, **kwargs: Any):
        """Draw a Skyborn arrow contour on all panels."""
        from .contour import arrow_contour

        return self.plot_both(arrow_contour, *args, **kwargs)

    def streamline(self, *args: Any, **kwargs: Any):
        """Draw Skyborn streamlines on all panels."""
        from .streamline import streamline

        return self.plot_both(streamline, *args, **kwargs)

    def curly_vector(self, *args: Any, **kwargs: Any):
        """Draw Skyborn curly vectors on all panels."""
        from .vector import curly_vector

        return self.plot_both(curly_vector, *args, **kwargs)

    def scatter(self, *args: Any, **kwargs: Any):
        """Draw Skyborn scatter/stippling on all panels."""
        from .scatter import scatter

        return self.plot_both(scatter, *args, **kwargs)

    def fill_between(self, *args: Any, **kwargs: Any):
        """Fill between two curves on all panels."""
        return self.plot_both(Axes.fill_between, *args, **kwargs)

    def colorbar(
        self,
        mappable: Any = None,
        *,
        loc: Literal["left", "right", "top", "bottom"] = "right",
        pad: float = 0.02,
        width: float = 0.025,
        **kwargs: Any,
    ) -> Colorbar:
        """Add a colorbar spanning the whole stack using `add_equal_axes`.

        If omitted, `mappable` is the last scalar-mapped result produced by a
        plotting helper. A Skyborn vector result can also be passed explicitly.
        Pad and width are in figure (or subfigure) coordinates.
        """
        from .plotting import add_equal_axes

        if mappable is None:
            mappable = self._mappable
        elif not isinstance(mappable, ScalarMappable):
            mappable = _as_mappable(mappable)
        if mappable is None:
            raise ValueError("No scalar mappable available; pass mappable or plot scalar data first")
        if loc not in {"left", "right", "top", "bottom"}:
            raise ValueError("loc must be 'left', 'right', 'top', or 'bottom'")
        if not math.isfinite(pad) or pad < 0 or not math.isfinite(width) or width <= 0:
            raise ValueError("pad must be non-negative and width must be positive")
        fig = self.lower.get_figure()
        cax = add_equal_axes(self.axes, loc, pad, width)
        kwargs.setdefault("orientation", "vertical" if loc in {"left", "right"} else "horizontal")
        kwargs.setdefault("ticklocation", loc)
        return fig.colorbar(mappable, cax=cax, **kwargs)


def split_vertical_axes(
    fig_or_gs: Figure | SubFigure | GridSpecBase | SubplotSpec | None = None,
    *,
    split_level: float = 100.0,
    lower_lim: tuple[float, float] = (1000.0, 100.0),
    upper_lim: tuple[float, float] = (100.0, 10.0),
    height_ratios: Sequence[float] | None = None,
    upper_scale: _Scale = "linear",
    lower_scale: _Scale = "linear",
    invert_y: bool = True,
    seam_style: dict[str, Any] | None = None,
    share_x: bool = True,
    levels: Sequence[float] | None = None,
    scales: Sequence[_Scale] | None = None,
) -> SplitVerticalAxes:
    """Create a zero-gap stack for split-scale vertical profiles.

    Limits, height ratios, and scales are specified in **bottom-to-top** order;
    the returned `axes` tuple is in **top-to-bottom** order. For two segments,
    `lower_lim` and `upper_lim` are the outer limits of each segment, meeting
    at `split_level`. The default heights are 65% lower and 35% upper.

    For more than two segments, supply `levels` (outer and split boundaries),
    optional `height_ratios` (one per segment, equal by default) and `scales`
    (one per segment, linear by default). Boundaries must be strictly
    decreasing with `invert_y=True` (pressure or depth) or increasing
    otherwise. Logarithmic segments require positive limits.

    Pass a Figure, SubFigure, GridSpec or SubplotSpec to embed the panels;
    when omitted a new figure is created. The shared x-axis labels are
    displayed on the bottom panel only. Use `seam_style` to customize the
    dashed line between segments. Matplotlib layout engines that reserve
    padding between subplots (such as constrained layout) may add spacing
    beyond the requested GridSpec `hspace=0`.
    """
    if levels is None:
        lower = sorted(lower_lim, reverse=invert_y)
        upper = sorted(upper_lim, reverse=invert_y)
        if len(lower) != 2 or len(upper) != 2 or lower[1] != split_level or upper[0] != split_level:
            raise ValueError("lower_lim and upper_lim must meet at split_level in bottom-to-top order")
        boundaries = (lower[0], split_level, upper[1])
    else:
        boundaries = tuple(levels)
    if len(boundaries) < 3 or not all(math.isfinite(value) for value in boundaries):
        raise ValueError("levels must contain at least three finite boundaries")
    pairs = tuple(zip(boundaries[:-1], boundaries[1:]))
    if not all((a > b if invert_y else a < b) for a, b in pairs):
        raise ValueError("levels must be strictly monotonic in the selected y-axis direction")

    count = len(pairs)
    ratios = (
        tuple(height_ratios)
        if height_ratios is not None
        else ((0.65, 0.35) if count == 2 else (1.0,) * count)
    )
    if len(ratios) != count or not all(math.isfinite(ratio) and ratio > 0 for ratio in ratios):
        raise ValueError("height_ratios must contain one positive finite value per segment")
    segment_scales = (
        tuple(scales)
        if scales is not None
        else ((lower_scale, upper_scale) if count == 2 else ("linear",) * count)
    )
    if len(segment_scales) != count or any(scale not in {"linear", "log"} for scale in segment_scales):
        raise ValueError("scales must contain one 'linear' or 'log' value per segment")
    if any(scale == "log" and min(pair) <= 0 for pair, scale in zip(pairs, segment_scales)):
        raise ValueError("logarithmic segments require positive limits")

    grid_kwargs = dict(nrows=count, ncols=1, height_ratios=ratios[::-1], hspace=0)
    if fig_or_gs is None:
        fig_or_gs = plt.figure()
    if isinstance(fig_or_gs, (Figure, SubFigure)):
        fig = fig_or_gs
        grid = fig.add_gridspec(**grid_kwargs)
    elif isinstance(fig_or_gs, (GridSpecBase, SubplotSpec)):
        slot = fig_or_gs if isinstance(fig_or_gs, SubplotSpec) else fig_or_gs[:, :]
        fig = slot.get_gridspec().figure
        if fig is None:
            fig = plt.gcf()
        grid = slot.subgridspec(**grid_kwargs)
    else:
        raise TypeError("fig_or_gs must be a Figure, SubFigure, GridSpec or SubplotSpec")

    axes: list[Axes] = []
    for row, (pair, scale) in enumerate(zip(reversed(pairs), reversed(segment_scales))):
        ax = fig.add_subplot(grid[row, 0], sharex=axes[0] if share_x and axes else None)
        ax.set_yscale(scale)
        ax.set_ylim(*pair)
        if share_x and row < count - 1:
            ax.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
        axes.append(ax)

    style = {"color": "0.4", "linestyle": "--", "linewidth": 0.8, "clip_on": False, "zorder": 3}
    if seam_style is not None:
        style.update(seam_style)
    for upper_ax, lower_ax, seam in zip(axes[:-1], axes[1:], reversed(boundaries[1:-1])):
        upper_ax.spines["bottom"].set_visible(False)
        lower_ax.spines["top"].set_visible(False)
        # Draw on the lower panel, which is rendered after the upper one.
        lower_ax.axhline(seam, **style)
        axis = upper_ax.yaxis
        axis.set_major_formatter(_SeamFormatter(axis.get_major_formatter(), lower_ax, seam, minor=False))
        axis.set_minor_formatter(_SeamFormatter(axis.get_minor_formatter(), lower_ax, seam, minor=True))
    return SplitVerticalAxes(tuple(axes))
