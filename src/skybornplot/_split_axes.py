"""Stacked Cartesian axes for vertical profiles with different scales."""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal, TypeVar

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axis import Axis
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colorbar import Colorbar
from matplotlib.colors import BoundaryNorm, Normalize
from matplotlib.figure import Figure, SubFigure
from matplotlib.gridspec import GridSpecBase, SubplotSpec
from matplotlib.ticker import Formatter

from ._shared.style import _finite_float

_Scale = Literal["linear", "log"]
_T = TypeVar("_T")


def _as_sequence(value: Any, name: str) -> tuple[Any, ...]:
    """Validate that *value* is a 1D non-string sequence and return a tuple."""
    if isinstance(value, (str, bytes, bytearray)):
        raise ValueError(f"{name} must be a sequence of numbers")
    if isinstance(value, np.ndarray):
        if value.ndim != 1:
            raise ValueError(f"{name} must be a 1D sequence of numbers")
        return tuple(value.tolist())
    if not isinstance(value, Sequence):
        raise ValueError(f"{name} must be a sequence of numbers")
    return tuple(value)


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
        if math.isclose(x, self._seam, rel_tol=1e-9, abs_tol=1e-12):
            axis = self._neighbor.yaxis
            for minor in (False, True):
                locs = axis.get_minorticklocs() if minor else axis.get_majorticklocs()
                formatter = axis.get_minor_formatter() if minor else axis.get_major_formatter()
                matches = np.flatnonzero(np.isclose(locs, x, rtol=1e-9, atol=1e-12))
                if matches.size:
                    labels = formatter.format_ticks(list(locs))
                    if any(labels[i] for i in matches):
                        return ""
            if self._minor and isinstance(self.axis, Axis):
                locs = self.axis.get_majorticklocs()
                if np.any(np.isclose(locs, x, rtol=1e-9, atol=1e-12)):
                    return ""
        return self._formatter(x, pos)

    def get_offset(self):
        return self._formatter.get_offset()

    def format_data(self, value):
        return self._formatter.format_data(value)

    def format_data_short(self, value):
        return self._formatter.format_data_short(value)


def _extract_mappable_target(result: Any, *, require_array: bool = True) -> tuple[Any, ScalarMappable] | None:
    """Return ``(setter_target, scalar_mappable)`` for scalar-mapped plot results."""
    if getattr(result, "grayscale", False):
        return None
    target: Any
    mappable: Any
    if isinstance(result, ScalarMappable):
        target, mappable = result, result
    elif isinstance((inner := getattr(result, "_mappable", None)), ScalarMappable):
        target, mappable = result, inner
    elif isinstance((lines := getattr(result, "lines", None)), ScalarMappable):
        target, mappable = lines, lines
    else:
        return None
    if not require_array or mappable.get_array() is not None:
        return target, mappable
    return None


def _resolve_colorbar_mappable(mappable: Any) -> ScalarMappable | None:
    """Resolve a single artist or plotting helper result sequence to a ``ScalarMappable``."""
    extracted = _extract_mappable_target(mappable, require_array=False)
    if extracted is not None:
        return extracted[1]
    if isinstance(mappable, Sequence) and not isinstance(mappable, (str, bytes, bytearray)):
        for require_array in (True, False):
            for item in mappable:
                extracted = _extract_mappable_target(item, require_array=require_array)
                if extracted is not None:
                    return extracted[1]
    return None


class SplitVerticalAxes:
    """A stack of axes ordered visually from top to bottom.

    Plotting helpers pass the same input data to every segment, with each Axes
    clipping its artists to its own limits. Helpers return a tuple of results
    in the same order as :attr:`axes`.
    """

    def __init__(
        self,
        axes: tuple[Axes, ...],
        *,
        seam_lines: tuple[Any, ...] = (),
        seam_levels: tuple[float, ...] = (),
        share_x: bool = True,
    ) -> None:
        self.axes = axes
        self._seam_lines = tuple(seam_lines)
        self._seam_levels = tuple(seam_levels)
        self._share_x = bool(share_x)
        self._mappable: ScalarMappable | None = None

    @property
    def upper(self) -> Axes:
        """Topmost axes."""
        return self.axes[0]

    @property
    def lower(self) -> Axes:
        """Bottommost axes."""
        return self.axes[-1]

    @property
    def figure(self) -> Figure | SubFigure:
        """Parent figure or subfigure hosting the stack."""
        fig = self.lower.get_figure()
        if fig is None:
            raise RuntimeError("SplitVerticalAxes is not attached to a figure")
        return fig

    @property
    def seam_lines(self) -> tuple[Any, ...]:
        """Tuple of seam divider lines ordered from top seam to bottom seam."""
        return self._seam_lines

    @property
    def seam_levels(self) -> tuple[float, ...]:
        """Tuple of vertical seam coordinates ordered from top seam to bottom seam."""
        return self._seam_levels

    def _repr_spec(
        self,
    ) -> tuple[
        str,
        list[str],
        list[tuple[str, Any]],
        tuple[str, tuple[str, ...], list[tuple[Any, ...]], int],
    ]:
        max_rows = 12
        badges = [f"panels={len(self.axes)}"]
        if self._seam_levels:
            badges.append(f"seams={len(self._seam_levels)}")
        fields: list[tuple[str, Any]] = [
            ("panels", len(self.axes)),
            ("seam_levels", self._seam_levels),
            ("seam_lines", len(self._seam_lines)),
            ("share_x", self._share_x),
        ]
        rows: list[tuple[Any, ...]] = []
        for idx, ax in enumerate(self.axes[:max_rows]):
            try:
                ymin, ymax = ax.get_ylim()
                ylim_str = f"({ymin:.4g}, {ymax:.4g})"
            except Exception:
                ylim_str = "?"
            try:
                yscale = ax.get_yscale()
            except Exception:
                yscale = "?"
            rows.append((idx, ylim_str, yscale))
        return (
            "skybornplot.SplitVerticalAxes",
            badges,
            fields,
            ("Panels", ("index", "ylim", "yscale"), rows, len(self.axes)),
        )

    def __repr__(self) -> str:
        from ._repr import render_text_card

        title, badges, fields, table = self._repr_spec()
        return render_text_card(title, badges=badges, fields=fields, table=table)

    def _repr_html_(self) -> str:
        from ._repr import render_html_card

        title, badges, fields, table = self._repr_spec()
        return render_html_card(title, badges=badges, fields=fields, table=table)

    def set_xlim(self, *args: Any, **kwargs: Any) -> Any:
        """Set x-axis limits consistently across the stacked axes."""
        if self._share_x:
            return self.lower.set_xlim(*args, **kwargs)
        return tuple(ax.set_xlim(*args, **kwargs) for ax in self.axes)

    def set_xlabel(self, xlabel: str, **kwargs: Any) -> Any:
        """Set the x-axis label on the bottommost axes."""
        return self.lower.set_xlabel(xlabel, **kwargs)

    def set_ylabel(self, ylabel: str, **kwargs: Any) -> Any:
        """Set a shared y-axis label centered across the stacked axes."""
        label = self.lower.set_ylabel(ylabel, **kwargs)
        if "y" not in kwargs:
            lower_pos = self.lower.get_position()
            if lower_pos.height > 0:
                y0 = min(ax.get_position().y0 for ax in self.axes)
                y1 = max(ax.get_position().y1 for ax in self.axes)
                loc = kwargs.get("loc")
                if loc is None and not ({"ha", "horizontalalignment"} & kwargs.keys()):
                    loc = plt.rcParams.get("yaxis.labellocation", "center")
                frac = {"bottom": 0.0, "center": 0.5, "top": 1.0}.get(loc or "center", 0.5)
                target_y = y0 + frac * (y1 - y0)
                label.set_y((target_y - lower_pos.y0) / lower_pos.height)
        align_ylabels = getattr(self.figure, "align_ylabels", None)
        if callable(align_ylabels):
            align_ylabels(self.axes)
        return label

    def set_title(self, label: str, **kwargs: Any) -> Any:
        """Set the title on the topmost axes."""
        return self.upper.set_title(label, **kwargs)

    def deduplicate_seam_ticks(self) -> None:
        """Wrap non-deduplicated y-axis formatters at each seam to suppress duplicates."""
        for upper_ax, lower_ax, seam in zip(self.axes[:-1], self.axes[1:], self._seam_levels):
            axis = upper_ax.yaxis
            major_fmt = axis.get_major_formatter()
            if not isinstance(major_fmt, _SeamFormatter):
                axis.set_major_formatter(_SeamFormatter(major_fmt, lower_ax, seam, minor=False))
            minor_fmt = axis.get_minor_formatter()
            if not isinstance(minor_fmt, _SeamFormatter):
                axis.set_minor_formatter(_SeamFormatter(minor_fmt, lower_ax, seam, minor=True))

    def plot_both(
        self,
        fn: Callable[..., _T],
        *args: Any,
        share_norm: bool = True,
        **kwargs: Any,
    ) -> tuple[_T, ...]:
        """Call ``fn(ax, *args, **kwargs)`` on every panel.

        A function may return a Matplotlib scalar mappable, a Skyborn image
        plot set exposing ``_mappable`` (such as :class:`LicPlotSet` or
        :class:`ProjectedRasterPlotSet`), or a Skyborn vector result with a
        mappable ``.lines`` collection. When *share_norm* is True, the panels
        share a single normalization and colormap. Explicit bounds and discrete
        :class:`~matplotlib.colors.BoundaryNorm` instances are preserved, while
        automatically chosen bounds span the mapped data from all panels.
        """
        caller_norm = kwargs.get("norm")
        caller_norm_fixed = caller_norm is not None and (
            isinstance(caller_norm, BoundaryNorm)
            or (
                getattr(caller_norm, "vmin", None) is not None
                and getattr(caller_norm, "vmax", None) is not None
            )
        )
        clone_unfixed_norm = share_norm and caller_norm is not None and not caller_norm_fixed

        if clone_unfixed_norm:
            results = tuple(fn(ax, *args, **{**kwargs, "norm": copy.copy(caller_norm)}) for ax in self.axes)
        else:
            results = tuple(fn(ax, *args, **kwargs) for ax in self.axes)
        pairs = [
            pair
            for result in results
            if (pair := _extract_mappable_target(result, require_array=True)) is not None
        ]
        if pairs:
            first_target, first = pairs[0]
            if share_norm:
                norm = caller_norm if clone_unfixed_norm else first.norm
                if (
                    not caller_norm_fixed
                    and isinstance(norm, Normalize)
                    and not isinstance(norm, BoundaryNorm)
                ):
                    old_vmin = getattr(norm, "vmin", None)
                    old_vmax = getattr(norm, "vmax", None)
                    limits = [m.get_clim() for _, m in pairs]
                    lower = [lo for lo, _ in limits if lo is not None and math.isfinite(lo)]
                    upper = [hi for _, hi in limits if hi is not None and math.isfinite(hi)]
                    if lower and upper:
                        new_vmin, new_vmax = min(lower), max(upper)
                        if (new_vmin, new_vmax) != (old_vmin, old_vmax):
                            norm.vmin, norm.vmax = new_vmin, new_vmax
                            if first.norm is norm:
                                first_target.set_norm(norm)
                if first.norm is not norm:
                    first_target.set_norm(norm)
                for target, m in pairs[1:]:
                    if m.norm is not norm:
                        target.set_norm(norm)
                    if m.cmap != first.cmap:
                        target.set_cmap(first.cmap)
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

    def lic_plot(self, *args: Any, **kwargs: Any):
        """Draw Skyborn Line Integral Convolution (LIC) on all panels."""
        from .lic import lic_plot

        return self.plot_both(lic_plot, *args, **kwargs)

    def scatter(self, *args: Any, **kwargs: Any):
        """Draw Skyborn scatter/stippling on all panels."""
        from .scatter import scatter

        return self.plot_both(scatter, *args, **kwargs)

    def fill_between(self, *args: Any, **kwargs: Any):
        """Fill between two curves on all panels."""
        return self.plot_both(Axes.fill_between, *args, **kwargs)

    def plot(self, *args: Any, **kwargs: Any):
        """Draw lines and/or markers on all panels."""
        return self.plot_both(Axes.plot, *args, **kwargs)

    def pcolormesh(self, *args: Any, **kwargs: Any):
        """Draw a pseudocolor mesh on all panels."""
        return self.plot_both(Axes.pcolormesh, *args, **kwargs)

    def quiver(self, *args: Any, **kwargs: Any):
        """Draw a 2D field of arrows on all panels."""
        return self.plot_both(Axes.quiver, *args, **kwargs)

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
        plotting helper. A Matplotlib scalar mappable, a Skyborn image or vector
        result, or a tuple returned by a `SplitVerticalAxes` plotting helper can
        also be passed explicitly. Pad and width are in figure (or subfigure)
        coordinates.
        """
        from .plotting import add_equal_axes

        if mappable is None:
            resolved = self._mappable
        else:
            resolved = _resolve_colorbar_mappable(mappable)
        if resolved is None:
            raise ValueError("No scalar mappable available; pass mappable or plot scalar data first")
        if loc not in {"left", "right", "top", "bottom"}:
            raise ValueError("loc must be 'left', 'right', 'top', or 'bottom'")
        pad_val = _finite_float(pad, "pad")
        width_val = _finite_float(width, "width")
        if pad_val < 0 or width_val <= 0:
            raise ValueError("pad must be non-negative and width must be positive")
        fig = self.figure
        cax = add_equal_axes(self.axes, loc, pad_val, width_val)
        kwargs.setdefault("orientation", "vertical" if loc in {"left", "right"} else "horizontal")
        kwargs.setdefault("ticklocation", loc)
        return fig.colorbar(resolved, cax=cax, **kwargs)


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
    seam_style: Mapping[str, Any] | None = None,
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
    if seam_style is not None and not isinstance(seam_style, Mapping):
        raise TypeError("seam_style must be a mapping or None")

    boundaries: tuple[float, ...]
    if levels is None:
        split_val = _finite_float(split_level, "split_level")
        raw_lower = _as_sequence(lower_lim, "lower_lim")
        raw_upper = _as_sequence(upper_lim, "upper_lim")
        if len(raw_lower) != 2 or len(raw_upper) != 2:
            raise ValueError("lower_lim and upper_lim must each contain exactly two finite limits")
        lower_vals = tuple(_finite_float(v, f"lower_lim[{i}]") for i, v in enumerate(raw_lower))
        upper_vals = tuple(_finite_float(v, f"upper_lim[{i}]") for i, v in enumerate(raw_upper))
        lower = sorted(lower_vals, reverse=bool(invert_y))
        upper = sorted(upper_vals, reverse=bool(invert_y))
        if lower[1] != split_val or upper[0] != split_val:
            raise ValueError("lower_lim and upper_lim must meet at split_level in bottom-to-top order")
        boundaries = (lower[0], split_val, upper[1])
    else:
        raw_levels = _as_sequence(levels, "levels")
        boundaries = tuple(_finite_float(v, f"levels[{i}]") for i, v in enumerate(raw_levels))
    if len(boundaries) < 3:
        raise ValueError("levels must contain at least three finite boundaries")
    pairs = tuple(zip(boundaries[:-1], boundaries[1:]))
    if not all((a > b if invert_y else a < b) for a, b in pairs):
        raise ValueError("levels must be strictly monotonic in the selected y-axis direction")

    count = len(pairs)
    if height_ratios is not None:
        raw_ratios = _as_sequence(height_ratios, "height_ratios")
        ratios = tuple(_finite_float(r, f"height_ratios[{i}]") for i, r in enumerate(raw_ratios))
    else:
        ratios = (0.65, 0.35) if count == 2 else (1.0,) * count
    if len(ratios) != count or not all(ratio > 0 for ratio in ratios):
        raise ValueError("height_ratios must contain one positive finite value per segment")

    segment_scales: tuple[_Scale, ...]
    if scales is not None:
        if isinstance(scales, (str, bytes)) or not isinstance(scales, Sequence):
            raise ValueError("scales must be a sequence of 'linear' or 'log'")
        segment_scales = tuple(scales)
    else:
        default_scale: _Scale = "linear"
        segment_scales = (lower_scale, upper_scale) if count == 2 else (default_scale,) * count
    if len(segment_scales) != count or any(
        not isinstance(scale, str) or scale not in {"linear", "log"} for scale in segment_scales
    ):
        raise ValueError("scales must contain one 'linear' or 'log' value per segment")
    if any(scale == "log" and min(pair) <= 0 for pair, scale in zip(pairs, segment_scales)):
        raise ValueError("logarithmic segments require positive limits")

    created_fig = fig_or_gs is None
    if created_fig:
        fig_or_gs = plt.figure()
    fig: Figure | SubFigure
    grid: GridSpecBase
    if isinstance(fig_or_gs, (Figure, SubFigure)):
        fig = fig_or_gs
        grid = fig.add_gridspec(nrows=count, ncols=1, height_ratios=ratios[::-1], hspace=0)
    elif isinstance(fig_or_gs, (GridSpecBase, SubplotSpec)):
        slot = fig_or_gs if isinstance(fig_or_gs, SubplotSpec) else fig_or_gs[:, :]
        parent_fig = getattr(slot.get_gridspec(), "figure", None)
        fig = parent_fig if isinstance(parent_fig, (Figure, SubFigure)) else plt.gcf()
        grid = slot.subgridspec(nrows=count, ncols=1, height_ratios=ratios[::-1], hspace=0)
    else:
        raise TypeError("fig_or_gs must be a Figure, SubFigure, GridSpec or SubplotSpec")

    try:
        axes: list[Axes] = []
        for row, (pair, scale) in enumerate(zip(reversed(pairs), reversed(segment_scales))):
            ax = fig.add_subplot(grid[row, 0], sharex=axes[0] if share_x and axes else None)
            ax.set_yscale(scale)
            ax.set_ylim(*pair)
            if share_x and row < count - 1:
                ax.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
            axes.append(ax)

        style: dict[str, Any] = {
            "color": "0.4",
            "linestyle": "--",
            "linewidth": 0.8,
            "clip_on": False,
            "zorder": 3,
        }
        if seam_style is not None:
            style.update(seam_style)

        seam_levels = tuple(reversed(boundaries[1:-1]))
        seam_lines: list[Any] = []
        for upper_ax, lower_ax, seam in zip(axes[:-1], axes[1:], seam_levels):
            upper_ax.spines["bottom"].set_visible(False)
            lower_ax.spines["top"].set_visible(False)
            # Draw on the lower panel, which is rendered after the upper one.
            seam_lines.append(lower_ax.axhline(seam, **style))
    except Exception:
        if created_fig and isinstance(fig, Figure):
            plt.close(fig)
        raise

    result = SplitVerticalAxes(
        tuple(axes),
        seam_lines=tuple(seam_lines),
        seam_levels=seam_levels,
        share_x=bool(share_x),
    )
    result.deduplicate_seam_ticks()
    return result
