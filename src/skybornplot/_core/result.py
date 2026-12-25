"""Result containers for Skyborn vector and streamline plotting."""

from __future__ import annotations

from typing import Any

import numpy as np

from .vector_engine import _curve_length_from_magnitude

_UNSET = object()


class _VectorPlotSetBase:
    """Shared lifecycle and cleanup methods for Skyborn vector/streamline plot sets."""

    lines: Any
    arrows: tuple[Any, ...]
    zero_field_text: Any

    @staticmethod
    def _resolve_max_magnitude(magnitude: Any, max_magnitude: Any) -> float | None:
        if max_magnitude is _UNSET:
            return (
                float(np.nanmax(magnitude))
                if magnitude is not None and np.isfinite(magnitude).any()
                else None
            )
        return None if max_magnitude is None else float(max_magnitude)

    def remove(self) -> None:
        """Remove the line collection, any arrow artists, and zero-field text."""
        if self.lines is not None and hasattr(self.lines, "remove"):
            try:
                self.lines.remove()
            except (ValueError, NotImplementedError):
                pass
        for artist in self.arrows:
            if artist is not None and hasattr(artist, "remove"):
                try:
                    artist.remove()
                except (ValueError, NotImplementedError):
                    pass
        if self.zero_field_text is not None and hasattr(self.zero_field_text, "remove"):
            try:
                self.zero_field_text.remove()
            except (ValueError, NotImplementedError):
                pass


class CurlyVectorPlotSet(_VectorPlotSetBase):
    """Container returned by :func:`skybornplot.curly_vector`."""

    def __init__(
        self,
        lines: Any,
        arrows: Any,
        resolution: float,
        magnitude: Any,
        zorder: float | None,
        transform: Any,
        axes: Any,
        linewidth: Any,
        color: Any,
        cmap: Any,
        arrowsize: float,
        arrowstyle: str,
        start_points: Any,
        integration_direction: str,
        grains: Any,
        broken_streamlines: bool,
        allow_non_uniform_grid: bool = False,
        density: Any = None,
        anchor: str | None = None,
        ncl_preset: str | None = None,
        length_scale: Any = None,
        rasterized: bool | None = None,
        max_magnitude: Any = _UNSET,
        min_magnitude: float | None = None,
        zero_field_text: Any = None,
    ) -> None:
        self.lines = lines
        self.arrows = tuple(arrows) if arrows is not None else ()
        self.resolution = resolution
        self.magnitude = magnitude
        self.zorder = zorder
        self.transform = transform
        self.axes = axes
        self.linewidth = linewidth
        self.color = color
        self.cmap = cmap
        self.arrowsize = arrowsize
        self.arrowstyle = arrowstyle
        self.start_points = start_points
        self.integration_direction = integration_direction
        self.grains = grains
        self.broken_streamlines = broken_streamlines
        self.allow_non_uniform_grid = allow_non_uniform_grid
        self.density = density
        self.render_mode = "ncl_curly"
        self.anchor = anchor
        self.ncl_preset = ncl_preset
        self.length_scale = length_scale
        self.ref_length_fraction = resolution
        self.rasterized = rasterized
        self.min_magnitude = None if min_magnitude is None else float(min_magnitude)
        self.zero_field_text = zero_field_text
        self.max_magnitude = self._resolve_max_magnitude(magnitude, max_magnitude)
        self.scale_factor = 2.0 if integration_direction == "both" else 1.0

    def get_scale_factor(self) -> float:
        return self.scale_factor

    def scale_value(self, value: float) -> float:
        return value / self.scale_factor

    def unscale_value(self, value: float) -> float:
        return value * self.scale_factor

    def glyph_length_axes_fraction(self, magnitude_value: float) -> float:
        try:
            magnitude_value = float(magnitude_value)
        except (TypeError, ValueError):
            return 0.0

        if not np.isfinite(magnitude_value) or magnitude_value <= 0.0:
            return 0.0

        # The key may be measured or drawn before the vector collections.
        geometry = getattr(self.lines, "geometry", None)
        if geometry is not None:
            geometry.refresh()
        if self.length_scale is not None and self.axes is not None:
            axes_width_px = max(
                float(self.length_scale.get("axes_width_px") or self.axes.bbox.width),
                1.0,
            )
            length_px = _curve_length_from_magnitude(magnitude_value, self.length_scale)
            return max(float(length_px) / axes_width_px, 0.0)

        if self.max_magnitude is not None and float(self.max_magnitude) > 0.0:
            return max(
                float(self.resolution)
                * np.clip(magnitude_value / float(self.max_magnitude), 0.0, 1.0),
                0.0,
            )

        return 0.0


class StreamlinePlotSet(_VectorPlotSetBase):
    """Container returned by :func:`skybornplot.streamline`."""

    def __init__(
        self,
        lines: Any,
        arrows: Any,
        resolution: float,
        magnitude: Any,
        zorder: float | None,
        transform: Any,
        axes: Any,
        linewidth: Any,
        color: Any,
        cmap: Any,
        norm: Any,
        arrowsize: float,
        arrowstyle: str,
        start_points: Any,
        integration_direction: str,
        density: Any = 1,
        ncl_preset: str | None = None,
        map_direction: bool = True,
        interpolation: str = "bessel",
        cyclic: bool = False,
        rasterized: bool | None = None,
        max_magnitude: Any = _UNSET,
        min_magnitude: float | None = None,
        zero_field_text: Any = None,
    ) -> None:
        self.lines = lines
        self.arrows = tuple(arrows) if arrows is not None else ()
        self.resolution = resolution
        self.magnitude = magnitude
        self.zorder = zorder
        self.transform = transform
        self.axes = axes
        self.linewidth = linewidth
        self.color = color
        self.cmap = cmap
        self.norm = norm
        self.arrowsize = arrowsize
        self.arrowstyle = arrowstyle
        self.start_points = start_points
        self.integration_direction = integration_direction
        self.density = density
        self.ncl_preset = ncl_preset
        self.map_direction = bool(map_direction)
        self.interpolation = interpolation
        self.cyclic = bool(cyclic)
        self.rasterized = rasterized
        self.render_mode = "ncl_stream"
        self.min_magnitude = None if min_magnitude is None else float(min_magnitude)
        self.zero_field_text = zero_field_text
        self.max_magnitude = self._resolve_max_magnitude(magnitude, max_magnitude)
