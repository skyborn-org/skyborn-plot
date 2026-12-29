"""Reference-vector annotation artists for Skyborn curly-vector plots.

Author: Qianye Su <suqianye2000@gmail.com>
Copyright (c) 2025-2026 Qianye Su
Created: 2026-03-01 14:58:56
"""

from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Any, Literal

import numpy as np
from matplotlib.artist import Artist, allow_rasterization
from matplotlib.axes import Axes
from matplotlib.backend_bases import RendererBase
from matplotlib.figure import Figure, SubFigure
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon, Rectangle
from matplotlib.text import Text
from matplotlib.transforms import Bbox, BboxBase, Transform

from .._core.result import CurlyVectorPlotSet
from .._shared.style import (
    _curly_head_axes_dimensions,
    _is_bool_like,
    _normalize_choice,
    _normalize_supported_arrowstyle,
)

__all__ = ["CurlyVectorKey"]

_SUPPORTED_COORDINATES = ("axes", "figure", "data", "inches")
_NON_LINE_ARROW_PROP_KEYS = frozenset({"arrowstyle", "facecolor", "edgecolor", "transform", "clip_on"})


class CurlyVectorKey(Artist):
    """NCL-like boxed reference-vector annotation for curly-vector plots.

    The annotation prefers the active :class:`CurlyVectorPlotSet` glyph scaling.
    ``reference_speed`` and ``max_arrow_length`` are only used as fallback
    controls when the plot set cannot provide a usable reference-length mapping.
    """

    def __init__(
        self,
        ax: Axes,
        curly_vector_set: CurlyVectorPlotSet,
        U: float,
        units: str = "m/s",
        label: str | None = None,
        description: str | None = None,
        width: float = 0.15,
        height: float = 0.10,
        loc: Literal["lower left", "lower right", "upper left", "upper right"] = "lower right",
        x: float | None = None,
        y: float | None = None,
        labelpos: Literal["N", "S", "E", "W"] = "N",
        max_arrow_length: float = 0.08,
        arrow_props: dict[str, Any] | None = None,
        patch_props: dict[str, Any] | None = None,
        text_props: dict[str, Any] | None = None,
        padding: float = 0.012,
        margin: float = 0.02,
        reference_speed: float = 2.0,
        center_label: bool | None = None,
        frameon: bool = True,
        show_description: bool = True,
        *,
        coordinates: Literal["axes", "figure", "data", "inches"] = "axes",
        labelsep: float | None = None,
        color: Any = None,
        labelcolor: Any = None,
        fontproperties: Mapping[str, Any] | FontProperties | None = None,
        angle: float = 0.0,
        zorder: float | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__()

        if loc not in ["lower left", "lower right", "upper left", "upper right"]:
            raise ValueError(
                f"loc must be one of ['lower left', 'lower right', 'upper left', 'upper right'], got {loc}"
            )
        if labelpos not in ["N", "S", "E", "W"]:
            raise ValueError("labelpos must be one of ['N', 'S', 'E', 'W']")
        if (x is None) != (y is None):
            raise ValueError("x and y must both be provided together")
        resolved_coordinates = _normalize_choice(
            coordinates,
            "coordinates",
            _SUPPORTED_COORDINATES,
            case_insensitive=False,
        )

        self.ax = ax
        self.curly_vector_set = curly_vector_set
        self.U = float(U)
        if not np.isfinite(self.U) or self.U <= 0.0:
            raise ValueError("U must be a finite positive reference magnitude")
        self.units = units
        self.label = label
        self.description = description
        self.coordinates: str = resolved_coordinates
        self.labelpos = labelpos
        if _is_bool_like(labelsep):
            raise TypeError("labelsep must be a finite non-negative number, not bool")
        self.labelsep: float | None = None if labelsep is None else float(labelsep)
        if self.labelsep is not None and (not np.isfinite(self.labelsep) or self.labelsep < 0.0):
            raise ValueError("labelsep must be a finite non-negative number")
        if _is_bool_like(angle):
            raise TypeError("angle must be a finite number in degrees, not bool")
        self.angle = float(angle)
        if not np.isfinite(self.angle):
            raise ValueError("angle must be a finite number in degrees")
        if _is_bool_like(zorder):
            raise TypeError("zorder must be a finite number, not bool")
        resolved_zorder = 10.0 if zorder is None else float(zorder)
        if not np.isfinite(resolved_zorder):
            raise ValueError("zorder must be a finite number")
        self.reference_speed = reference_speed
        self.margin = margin
        self.loc = loc
        self.width = float(width)
        self.height = float(height)
        self.x = None if x is None else float(x)
        self.y = None if y is None else float(y)
        self.max_arrow_length = float(max_arrow_length)
        self.padding = float(padding)
        self.frameon = bool(frameon)
        self.show_description = bool(show_description)
        self.show_units = units != ""
        if self.x is not None and self.y is not None and (not np.isfinite(self.x) or not np.isfinite(self.y)):
            raise ValueError(f"x and y must be finite {self.coordinates} coordinates")

        if center_label is None:
            self.center_label = bool(label is not None and description is None)
        else:
            self.center_label = bool(center_label)

        extra_kwargs = dict(kwargs)
        explicit_transform = extra_kwargs.pop("transform", None)
        explicit_clip_on = extra_kwargs.pop("clip_on", None)
        if explicit_transform is not None and not isinstance(explicit_transform, Transform):
            raise TypeError("transform must be a matplotlib.transforms.Transform or None")
        self._custom_transform: Transform | None = explicit_transform
        resolved_clip_on = False if explicit_clip_on is None else bool(explicit_clip_on)

        self.arrow_props = self._setup_arrow_props(
            arrow_props,
            color=color,
            extra_kwargs=extra_kwargs or None,
        )
        self.patch_props = self._setup_patch_props(patch_props)
        self.text_props = self._setup_text_props(
            text_props,
            labelcolor=labelcolor,
            fontproperties=fontproperties,
        )
        self.arrowstyle = _normalize_supported_arrowstyle(self.arrow_props.get("arrowstyle", "->"))
        self.arrow_props["arrowstyle"] = self.arrowstyle

        self.arrow_length = self._calculate_arrow_length()
        patch_kwargs = dict(self.patch_props)
        patch_transform = patch_kwargs.pop("transform", None)
        if patch_transform is None:
            patch_transform = ax.transAxes
        patch_clip_on = bool(patch_kwargs.pop("clip_on", resolved_clip_on))
        self.patch = Rectangle(
            xy=(0.0, 0.0),
            width=0.0,
            height=0.0,
            transform=patch_transform,
            clip_on=patch_clip_on,
            **patch_kwargs,
        )
        self.patch.set_visible(self.frameon)
        arrow_transform = self.arrow_props.get("transform")
        if arrow_transform is None:
            arrow_transform = ax.transAxes
        arrow_clip_on = bool(self.arrow_props.get("clip_on", resolved_clip_on))
        line_props = self._setup_line_props()
        self.arrow = Line2D([], [], transform=arrow_transform, clip_on=arrow_clip_on, **line_props)
        self.head_left = Line2D([], [], transform=arrow_transform, clip_on=arrow_clip_on, **line_props)
        self.head_right = Line2D([], [], transform=arrow_transform, clip_on=arrow_clip_on, **line_props)
        self.head_fill = Polygon(
            np.zeros((3, 2), dtype=float),
            closed=True,
            transform=arrow_transform,
            clip_on=arrow_clip_on,
            visible=False,
            **self._setup_head_fill_props(),
        )
        text_clip_on = bool(self.text_props.get("clip_on", resolved_clip_on))
        self.text = Text(0.0, 0.0, "", transform=ax.transAxes, clip_on=text_clip_on)
        self.text2 = Text(0.0, 0.0, "", transform=ax.transAxes, clip_on=text_clip_on)
        self._text_measure_cache: dict[Any, tuple[float, float]] = {}
        self._layout_cache_key: Any = None

        # The key may extend outside the axes unless clipping is explicitly enabled.
        self.set_transform(self._resolve_transform())
        super().set_clip_on(resolved_clip_on)
        self.set_zorder(resolved_zorder)
        self.ax.add_artist(self)

    def _resolve_transform(self) -> Transform:
        """Resolve the Matplotlib transform corresponding to ``self.coordinates``."""
        if self._custom_transform is not None:
            return self._custom_transform
        if self.coordinates == "axes":
            return self.ax.transAxes
        if self.coordinates == "data":
            return self.ax.transData
        fig = self.figure or getattr(self.ax, "figure", None)
        if fig is None:
            return self.ax.transAxes
        if self.coordinates == "figure":
            return fig.transFigure
        dpi_scale = getattr(fig, "dpi_scale_trans", None)
        if dpi_scale is not None:
            return dpi_scale
        root_fig = getattr(fig, "figure", None)
        if root_fig is not None and hasattr(root_fig, "dpi_scale_trans"):
            return root_fig.dpi_scale_trans
        return self.ax.transAxes

    def _format_reference_value(self) -> str:
        rounded = round(self.U)
        if np.isfinite(self.U) and abs(self.U - rounded) <= 1e-8:
            value_text = str(int(rounded))
        else:
            value_text = f"{self.U:g}"
        return value_text if not self.show_units else f"{value_text} {self.units}"

    def _resolve_text_blocks(self) -> tuple[str | None, str | None, str | None]:
        description_text: str | None
        if self.label is not None:
            main_text = str(self.label)
            description_text = None if self.center_label else self.description
        else:
            main_text = self._format_reference_value()
            description_text = None if self.center_label else self.description
            if description_text is None and not self.center_label and self.show_description:
                description_text = "Reference Vector"

        if not self.show_description:
            description_text = None

        if self.labelpos in ("E", "W"):
            parts = [main_text]
            if description_text:
                parts.append(str(description_text))
            return None, None, "\n".join(parts)

        if self.labelpos == "S":
            return description_text, main_text, None
        return main_text, description_text, None

    def _frozen_text_props_key(self) -> tuple[tuple[str, Any], ...]:
        items: list[tuple[str, Any]] = []
        for key in sorted(self.text_props):
            value = self.text_props[key]
            if isinstance(value, FontProperties):
                value = value.get_fontconfig_pattern()
            else:
                try:
                    hash(value)
                except TypeError:
                    value = repr(value)
            items.append((key, value))
        return tuple(items)

    def _renderer_dpi(self, renderer: RendererBase) -> float:
        dpi = getattr(renderer, "dpi", None)
        if dpi is None:
            fig = self.figure or getattr(self.ax, "figure", None)
            dpi = getattr(fig, "dpi", 100.0) if fig is not None else 100.0
        return float(dpi)

    def _measure_text(self, text: str | None, renderer: RendererBase) -> tuple[float, float]:
        if not text:
            return 0.0, 0.0

        text_str = str(text)
        axes_width = max(float(self.ax.bbox.width), 1.0)
        axes_height = max(float(self.ax.bbox.height), 1.0)
        cache_key = (
            text_str,
            axes_width,
            axes_height,
            self._renderer_dpi(renderer),
            type(renderer),
            self._frozen_text_props_key(),
        )
        cached = self._text_measure_cache.get(cache_key)
        if cached is not None:
            return cached

        temp = Text(0.0, 0.0, text_str, **self.text_props)
        temp.set_figure(self.figure or self.ax.figure)
        bbox = temp.get_window_extent(renderer=renderer)
        result = (
            float(bbox.width) / axes_width,
            float(bbox.height) / axes_height,
        )
        if len(self._text_measure_cache) >= 64:
            self._text_measure_cache.clear()
        self._text_measure_cache[cache_key] = result
        return result

    def _calculate_head_geometry(self) -> tuple[float, float]:
        try:
            head_length, head_width = _curly_head_axes_dimensions(
                self.ax,
                self.U,
                max_magnitude=getattr(self.curly_vector_set, "max_magnitude", None),
                arrowsize=getattr(self.curly_vector_set, "arrowsize", 1.0),
            )
        except Exception:
            head_length, head_width = np.nan, np.nan

        if np.isfinite(head_length) and np.isfinite(head_width):
            head_length = max(float(head_length), 0.0)
            head_width = max(float(head_width), 0.0)
            if head_length > 0.0 and head_width > 0.0:
                max_head_length = self.arrow_length * 0.5
                if head_length > max_head_length:
                    head_width *= max_head_length / head_length
                    head_length = max_head_length
                return head_length, head_width

        fallback_length = min(max(self.arrow_length * 0.18, 0.010), self.arrow_length * 0.5)
        fallback_width = max(fallback_length * 1.1, 0.018)
        return fallback_length, fallback_width

    def _set_text_artist(
        self,
        artist: Text,
        text: str | None,
        x: float,
        y: float,
        ha: Literal["left", "center", "right"],
        va: Literal["bottom", "baseline", "center", "center_baseline", "top"],
    ) -> None:
        artist.set_text("" if text is None else str(text))
        artist.update(self.text_props)
        artist.set_position((x, y))
        artist.set_horizontalalignment(ha)
        artist.set_verticalalignment(va)
        artist.set_visible(bool(text))
        artist.set_clip_on(bool(self.text_props.get("clip_on", self.get_clip_on())))

    def _rotated_arrow_offsets_axes(
        self,
        arrow_length: float,
        head_length: float,
        head_width: float,
    ) -> tuple[
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
    ]:
        """Compute rotated arrow vertex offsets in axes fractions around the midpoint."""
        axes_w = max(float(self.ax.bbox.width), 1.0)
        axes_h = max(float(self.ax.bbox.height), 1.0)
        half_len_px = 0.5 * arrow_length * axes_w
        head_len_px = max(float(head_length), 0.0) * axes_w
        head_wid_px = max(float(head_width), 0.0) * axes_h
        base_dist_px = max(-half_len_px, half_len_px - head_len_px)

        angle_rad = math.radians(self.angle)
        cos_a = math.cos(angle_rad)
        sin_a = math.sin(angle_rad)
        inv_w = 1.0 / axes_w
        inv_h = 1.0 / axes_h

        half_head_w = 0.5 * head_wid_px
        base_x_px = base_dist_px * cos_a
        base_y_px = base_dist_px * sin_a
        wing_x_px = half_head_w * sin_a
        wing_y_px = half_head_w * cos_a

        tip_dx = half_len_px * cos_a * inv_w
        tip_dy = half_len_px * sin_a * inv_h
        return (
            (-tip_dx, -tip_dy),
            (tip_dx, tip_dy),
            (base_x_px * inv_w, base_y_px * inv_h),
            ((base_x_px - wing_x_px) * inv_w, (base_y_px + wing_y_px) * inv_h),
            ((base_x_px + wing_x_px) * inv_w, (base_y_px - wing_y_px) * inv_h),
        )

    def _arrow_box_dimensions(
        self,
        head_length: float,
        head_width: float,
    ) -> tuple[float, float]:
        """Compute axis-aligned bounding box of the (possibly rotated) arrow in axes fractions."""
        if self.angle % 360.0 == 0.0:
            return self.arrow_length, max(head_width, 0.010)

        d_start, d_tip, _d_base, d_left, d_right = self._rotated_arrow_offsets_axes(
            self.arrow_length,
            head_length,
            head_width,
        )
        xs = (d_start[0], d_tip[0], d_left[0], d_right[0])
        ys = (d_start[1], d_tip[1], d_left[1], d_right[1])
        return max(xs) - min(xs), max(max(ys) - min(ys), 0.010)

    def _update_arrow_geometry(
        self,
        start_x: float,
        tip_x: float,
        center_y: float,
        head_length: float,
        head_width: float,
    ) -> None:
        start_x = float(start_x)
        tip_x = max(float(tip_x), start_x)
        center_y = float(center_y)
        head_length = max(float(head_length), 0.0)
        head_width = max(float(head_width), 0.0)

        if self.angle % 360.0 == 0.0:
            shaft_end_x = max(start_x, tip_x - head_length)
            if self.arrowstyle == "->":
                # Keep the shaft running beneath the open head so the key arrow
                # reads as one connected glyph instead of a detached line plus head.
                shaft_end_x = tip_x
            self.arrow.set_data([start_x, shaft_end_x], [center_y, center_y])
            self.arrow.set_visible(True)

            if self.arrowstyle == "->":
                base_x = tip_x - head_length
                self.head_left.set_data([base_x, tip_x], [center_y + head_width / 2.0, center_y])
                self.head_right.set_data([base_x, tip_x], [center_y - head_width / 2.0, center_y])
                self.head_left.set_visible(True)
                self.head_right.set_visible(True)
                self.head_fill.set_visible(False)
                return

            self.head_left.set_visible(False)
            self.head_right.set_visible(False)
            self.head_fill.set_xy(
                np.asarray(
                    [
                        [tip_x, center_y],
                        [tip_x - head_length, center_y + head_width / 2.0],
                        [tip_x - head_length, center_y - head_width / 2.0],
                    ],
                    dtype=float,
                )
            )
            self.head_fill.set_visible(True)
            return

        # Rotate in display pixel space around the arrow midpoint so physical
        # length and arrowhead proportions remain invariant across aspect ratios.
        center_x = 0.5 * (start_x + tip_x)
        d_start, d_tip, d_base, d_left, d_right = self._rotated_arrow_offsets_axes(
            tip_x - start_x,
            head_length,
            head_width,
        )
        p_start = (center_x + d_start[0], center_y + d_start[1])
        p_tip = (center_x + d_tip[0], center_y + d_tip[1])
        p_base = (center_x + d_base[0], center_y + d_base[1])
        p_shaft_end = p_tip if self.arrowstyle == "->" else p_base
        p_left = (center_x + d_left[0], center_y + d_left[1])
        p_right = (center_x + d_right[0], center_y + d_right[1])

        self.arrow.set_data([p_start[0], p_shaft_end[0]], [p_start[1], p_shaft_end[1]])
        self.arrow.set_visible(True)

        if self.arrowstyle == "->":
            self.head_left.set_data([p_left[0], p_tip[0]], [p_left[1], p_tip[1]])
            self.head_right.set_data([p_right[0], p_tip[0]], [p_right[1], p_tip[1]])
            self.head_left.set_visible(True)
            self.head_right.set_visible(True)
            self.head_fill.set_visible(False)
            return

        self.head_left.set_visible(False)
        self.head_right.set_visible(False)
        self.head_fill.set_xy(np.asarray([p_tip, p_left, p_right], dtype=float))
        self.head_fill.set_visible(True)

    def _layout_vertical(
        self,
        renderer: RendererBase,
        top_text: str | None,
        bottom_text: str | None,
    ) -> None:
        top_width, top_height = self._measure_text(top_text, renderer)
        bottom_width, bottom_height = self._measure_text(bottom_text, renderer)
        head_length, head_width = self._calculate_head_geometry()
        arrow_box_w, arrow_height = self._arrow_box_dimensions(head_length, head_width)
        if self.labelsep is None:
            content_gap = max(self.padding * 0.8, 0.008)
        else:
            axes_height = max(float(self.ax.bbox.height), 1.0)
            content_gap = self.labelsep * self._renderer_dpi(renderer) / axes_height
        top_block = top_height + (content_gap if top_text else 0.0)
        bottom_block = bottom_height + (content_gap if bottom_text else 0.0)
        content_width = max(arrow_box_w, top_width, bottom_width)
        content_height = top_block + arrow_height + bottom_block

        width = max(self.width, content_width + 2.0 * self.padding)
        height = max(self.height, content_height + 2.0 * self.padding)
        x, y = self._calculate_position(width, height)
        center_x = x + width / 2.0
        center_y = y + self.padding + bottom_block + arrow_height / 2.0

        self.patch.set_bounds(x, y, width, height)
        self._update_arrow_geometry(
            center_x - self.arrow_length / 2.0,
            center_x + self.arrow_length / 2.0,
            center_y,
            head_length,
            head_width,
        )

        if top_text:
            self._set_text_artist(
                self.text,
                top_text,
                center_x,
                y + height - self.padding,
                "center",
                "top",
            )
        else:
            self._set_text_artist(self.text, None, center_x, center_y, "center", "center")

        if bottom_text:
            self._set_text_artist(
                self.text2,
                bottom_text,
                center_x,
                y + self.padding,
                "center",
                "bottom",
            )
        else:
            self._set_text_artist(self.text2, None, center_x, center_y, "center", "center")

    def _layout_horizontal(self, renderer: RendererBase, side_text: str | None) -> None:
        side_width, side_height = self._measure_text(side_text, renderer)
        head_length, head_width = self._calculate_head_geometry()
        arrow_box_w, arrow_height = self._arrow_box_dimensions(head_length, head_width)
        if self.labelsep is None:
            content_gap = max(self.padding * 0.9, 0.010)
        else:
            axes_width = max(float(self.ax.bbox.width), 1.0)
            content_gap = self.labelsep * self._renderer_dpi(renderer) / axes_width
        has_side = bool(side_text)
        content_width = arrow_box_w + (content_gap + side_width if has_side else 0.0)
        content_height = max(arrow_height, side_height)

        width = max(self.width, content_width + 2.0 * self.padding)
        height = max(self.height, content_height + 2.0 * self.padding)
        x, y = self._calculate_position(width, height)
        center_y = y + height / 2.0

        self.patch.set_bounds(x, y, width, height)
        text_ha: Literal["left", "center", "right"]
        if self.labelpos == "W" and has_side:
            arrow_start = x + self.padding + side_width + content_gap
            text_x = x + self.padding + side_width
            text_ha = "right"
        else:
            arrow_start = x + self.padding
            text_x = arrow_start + arrow_box_w + content_gap
            text_ha = "left"

        arrow_center_x = arrow_start + arrow_box_w / 2.0
        self._update_arrow_geometry(
            arrow_center_x - self.arrow_length / 2.0,
            arrow_center_x + self.arrow_length / 2.0,
            center_y,
            head_length,
            head_width,
        )
        self._set_text_artist(
            self.text,
            side_text,
            text_x,
            center_y,
            text_ha,
            "center",
        )
        self._set_text_artist(self.text2, None, text_x, center_y, text_ha, "center")

    def _update_layout(self, renderer: RendererBase) -> None:
        self.arrow_length = self._calculate_arrow_length()
        top_text, bottom_text, side_text = self._resolve_text_blocks()
        ax_bbox = self.ax.bbox
        fig = self.figure or getattr(self.ax, "figure", None)
        fig_bbox = fig.bbox if fig is not None else None
        fig_bbox_key = (
            (
                float(fig_bbox.x0),
                float(fig_bbox.y0),
                float(fig_bbox.width),
                float(fig_bbox.height),
            )
            if fig_bbox is not None
            and (self.coordinates in ("figure", "inches") or self._custom_transform is not None)
            else None
        )
        anchor_transform = self._resolve_transform()
        anchor_disp_key: tuple[float, float] | None
        if self.x is not None and self.y is not None and anchor_transform is not self.ax.transAxes:
            anchor_disp = anchor_transform.transform((self.x, self.y))
            anchor_disp_key = (float(anchor_disp[0]), float(anchor_disp[1]))
        else:
            anchor_disp_key = None
        data_limits_key = (*self.ax.get_xlim(), *self.ax.get_ylim()) if self.coordinates == "data" else None
        layout_key = (
            float(ax_bbox.x0),
            float(ax_bbox.y0),
            float(ax_bbox.width),
            float(ax_bbox.height),
            fig_bbox_key,
            anchor_disp_key,
            data_limits_key,
            self._renderer_dpi(renderer),
            type(renderer),
            self.arrow_length,
            top_text,
            bottom_text,
            side_text,
            self.coordinates,
            self.angle,
            self.labelsep,
            self.labelpos,
            self.loc,
            self.x,
            self.y,
            self.width,
            self.height,
            self.padding,
            self.margin,
            self.frameon,
            self.get_clip_on(),
            self.arrowstyle,
            self.get_zorder(),
            self.U,
            getattr(self.curly_vector_set, "max_magnitude", None),
            getattr(self.curly_vector_set, "arrowsize", 1.0),
            self._frozen_text_props_key(),
        )
        if self._layout_cache_key == layout_key:
            return

        if self.labelpos in ("E", "W"):
            self._layout_horizontal(renderer, side_text)
        else:
            self._layout_vertical(renderer, top_text, bottom_text)

        self.patch.set_visible(self.frameon)
        self.patch.set_zorder(self.get_zorder() - 1)
        for artist in (
            self.arrow,
            self.head_left,
            self.head_right,
            self.head_fill,
            self.text,
            self.text2,
        ):
            artist.set_zorder(self.get_zorder())
        self._layout_cache_key = layout_key

    def _calculate_arrow_length(self) -> float:
        """Calculate annotation arrow length from the active glyph scaling."""
        try:
            glyph_length = getattr(self.curly_vector_set, "glyph_length_axes_fraction", None)
            if callable(glyph_length):
                try:
                    arrow_length = float(glyph_length(self.U))
                except (TypeError, ValueError):
                    arrow_length = np.nan
                if np.isfinite(arrow_length) and arrow_length > 0.0:
                    return arrow_length

            max_magnitude = getattr(self.curly_vector_set, "max_magnitude", None)
            ref_length_fraction = getattr(self.curly_vector_set, "ref_length_fraction", None)
            if max_magnitude is not None and ref_length_fraction is not None:
                try:
                    arrow_length = np.clip(
                        float(self.U) / max(float(max_magnitude), 1e-12), 0.0, 1.0
                    ) * float(ref_length_fraction)
                except (TypeError, ValueError):
                    arrow_length = np.nan
                if np.isfinite(arrow_length) and arrow_length > 0.0:
                    return arrow_length

            reference_speed = max(float(getattr(self, "reference_speed", 2.0)), 1e-12)
            scale_factor = float(self.U) / reference_speed
            arrow_length = min(scale_factor * self.max_arrow_length, self.max_arrow_length * 4.0)
            return max(arrow_length, self.max_arrow_length * 0.2)

        except Exception:
            return self.max_arrow_length * 0.6

    def _calculate_position(
        self,
        width: float | None = None,
        height: float | None = None,
    ) -> tuple[float, float]:
        width = self.width if width is None else float(width)
        height = self.height if height is None else float(height)
        if self.x is not None and self.y is not None:
            anchor_transform = self._resolve_transform()
            if anchor_transform is self.ax.transAxes:
                return self.x, self.y
            anchor_disp = anchor_transform.transform((self.x, self.y))
            ax_xy = self.ax.transAxes.inverted().transform(anchor_disp)
            return float(ax_xy[0]), float(ax_xy[1])

        margin = getattr(self, "margin", 0.02)
        if self.coordinates in ("figure", "inches"):
            fig = self.figure or getattr(self.ax, "figure", None)
            if fig is not None:
                fig_bbox = fig.bbox
                ax_bbox = self.ax.bbox
                box_w_disp = width * float(ax_bbox.width)
                box_h_disp = height * float(ax_bbox.height)
                margin_x_disp = margin * float(fig_bbox.width)
                margin_y_disp = margin * float(fig_bbox.height)
                if self.loc == "lower left":
                    x_disp = float(fig_bbox.x0) + margin_x_disp
                    y_disp = float(fig_bbox.y0) + margin_y_disp
                elif self.loc == "lower right":
                    x_disp = float(fig_bbox.x1) - margin_x_disp - box_w_disp
                    y_disp = float(fig_bbox.y0) + margin_y_disp
                elif self.loc == "upper left":
                    x_disp = float(fig_bbox.x0) + margin_x_disp
                    y_disp = float(fig_bbox.y1) - margin_y_disp - box_h_disp
                else:
                    x_disp = float(fig_bbox.x1) - margin_x_disp - box_w_disp
                    y_disp = float(fig_bbox.y1) - margin_y_disp - box_h_disp
                ax_xy = self.ax.transAxes.inverted().transform((x_disp, y_disp))
                return float(ax_xy[0]), float(ax_xy[1])

        if self.loc == "lower left":
            return margin, margin
        if self.loc == "lower right":
            return 1.0 - width - margin, margin
        if self.loc == "upper left":
            return margin, 1.0 - height - margin
        return 1.0 - width - margin, 1.0 - height - margin

    def _setup_props(
        self,
        user_props: dict[str, Any] | None,
        defaults: dict[str, Any],
    ) -> dict[str, Any]:
        merged = defaults.copy()
        if user_props:
            merged.update(user_props)
        return merged

    def _setup_arrow_props(
        self,
        arrow_props: dict[str, Any] | None,
        *,
        color: Any = None,
        extra_kwargs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        defaults: dict[str, Any] = {
            "arrowstyle": getattr(self.curly_vector_set, "arrowstyle", "->"),
            "linewidth": 1.5,
            "color": "black",
        }
        if extra_kwargs:
            defaults.update(extra_kwargs)
        if color is not None:
            defaults["color"] = color
        return self._setup_props(arrow_props, defaults)

    def _setup_patch_props(self, patch_props: dict[str, Any] | None) -> dict[str, Any]:
        defaults = {
            "linewidth": 1,
            "edgecolor": "black",
            "facecolor": "white",
            "alpha": 0.95,
        }
        return self._setup_props(patch_props, defaults)

    def _setup_text_props(
        self,
        text_props: dict[str, Any] | None,
        *,
        labelcolor: Any = None,
        fontproperties: Mapping[str, Any] | FontProperties | None = None,
    ) -> dict[str, Any]:
        defaults: dict[str, Any] = {}
        has_explicit_size = False
        if fontproperties is not None:
            if isinstance(fontproperties, Mapping):
                fp_dict = dict(fontproperties)
                if "fontsize" in fp_dict:
                    fontsize_value = fp_dict.pop("fontsize")
                    if fp_dict.get("size") is None:
                        fp_dict["size"] = fontsize_value
                    if fontsize_value is not None:
                        has_explicit_size = True
                if fp_dict.get("size") is not None:
                    has_explicit_size = True
                defaults["fontproperties"] = FontProperties(**fp_dict)
            elif isinstance(fontproperties, FontProperties):
                defaults["fontproperties"] = fontproperties
                has_explicit_size = True
            else:
                defaults["fontproperties"] = FontProperties(fontproperties)
                has_explicit_size = True
        if not has_explicit_size:
            defaults["fontsize"] = 10
        defaults["color"] = "black" if labelcolor is None else labelcolor
        return self._setup_props(text_props, defaults)

    def _setup_line_props(self) -> dict[str, Any]:
        line_props: dict[str, Any] = {
            "linewidth": float(self.arrow_props.get("linewidth", 1.5)),
            "color": self.arrow_props.get("color", "black"),
            "alpha": self.arrow_props.get("alpha", 1.0),
            "solid_capstyle": "round",
            "solid_joinstyle": "round",
        }
        for key, value in self.arrow_props.items():
            if key not in _NON_LINE_ARROW_PROP_KEYS and key not in ("linewidth", "color", "alpha"):
                line_props[key] = value
        return line_props

    def _setup_head_fill_props(self) -> dict[str, Any]:
        color = self.arrow_props.get("color", "black")
        return {
            "facecolor": self.arrow_props.get("facecolor", color),
            "edgecolor": self.arrow_props.get("edgecolor", color),
            "linewidth": max(float(self.arrow_props.get("linewidth", 1.5)) * 0.75, 0.5),
            "alpha": self.arrow_props.get("alpha", 1.0),
        }

    def get_children(self) -> list[Artist]:
        return [
            self.patch,
            self.arrow,
            self.head_left,
            self.head_right,
            self.head_fill,
            self.text,
            self.text2,
        ]

    def set_figure(self, fig: Figure | SubFigure) -> None:
        super().set_figure(fig)
        self.set_transform(self._resolve_transform())
        for artist in self.get_children():
            artist.set_figure(fig)

    def set_clip_on(self, b: bool) -> None:
        super().set_clip_on(b)
        if hasattr(self, "patch"):
            for artist in self.get_children():
                artist.set_clip_on(b)

    def set_clip_box(self, clipbox: BboxBase | None) -> None:
        super().set_clip_box(clipbox)
        if hasattr(self, "patch"):
            for artist in self.get_children():
                artist.set_clip_box(clipbox)

    def set_clip_path(self, path: Any, transform: Transform | None = None) -> None:
        super().set_clip_path(path, transform)
        if hasattr(self, "patch"):
            for artist in self.get_children():
                artist.set_clip_path(path, transform)

    def get_window_extent(self, renderer: RendererBase | None = None) -> Bbox:
        if not self.get_visible():
            return Bbox.null()

        if renderer is None:
            fig = self.figure or getattr(self.ax, "figure", None)
            if fig is None:
                return Bbox.null()
            get_renderer = getattr(fig, "_get_renderer", None)
            if callable(get_renderer):
                renderer = get_renderer()
            elif getattr(fig, "canvas", None) is not None and hasattr(fig.canvas, "get_renderer"):
                renderer = fig.canvas.get_renderer()
        if renderer is None:
            return Bbox.null()

        fig = self.figure or getattr(self.ax, "figure", None)
        child_artists = self.get_children()
        if fig is not None:
            for artist in child_artists:
                if artist.figure is None:
                    artist.set_figure(fig)

        self._update_layout(renderer)
        bboxes: list[Bbox] = []
        for artist in child_artists:
            if not artist.get_visible():
                continue
            bbox = artist.get_window_extent(renderer)
            if (
                bbox is not None
                and np.all(np.isfinite(bbox.extents))
                and bbox.width >= 0.0
                and bbox.height >= 0.0
            ):
                bboxes.append(bbox)

        if not bboxes:
            return Bbox.null()
        return Bbox.union(bboxes)

    @allow_rasterization
    def draw(self, renderer: RendererBase) -> None:
        if not self.get_visible():
            return

        self._update_layout(renderer)
        for artist in self.get_children():
            if artist.get_visible():
                artist.draw(renderer)
        self.stale = False
