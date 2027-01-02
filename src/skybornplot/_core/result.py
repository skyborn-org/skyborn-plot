"""Result containers for Skyborn vector, streamline, and text plotting."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np

from .._repr import cmap_name as _cmap_name, render_html_card, render_text_card
from .vector_engine import _curve_length_from_magnitude

_UNSET = object()


class _PlotSetBase:
    """Shared lifecycle, visibility, zorder, and clip-path management across plot containers."""

    def _iter_artists(self) -> Iterable[Any]:
        return ()

    def _iter_obstacle_artists(self) -> Iterable[Any]:
        return self._iter_artists()

    def _iter_removable_artists(self) -> Iterable[Any]:
        return self._iter_artists()

    def remove(self) -> None:
        """Remove all managed Matplotlib artists from the host axes."""
        for artist in self._iter_removable_artists():
            if artist is not None and hasattr(artist, "remove"):
                try:
                    artist.remove()
                except (ValueError, NotImplementedError):
                    pass

    def set_clip_path(self, path: Any, transform: Any = None) -> None:
        """Apply a clip path (e.g. ``regionmaskx`` region patch) to all managed artists."""
        for artist in self._iter_artists():
            if artist is not None and hasattr(artist, "set_clip_path"):
                if path is not None and hasattr(artist, "set_clip_on"):
                    artist.set_clip_on(True)
                artist.set_clip_path(path, transform)

    def set_clip_on(self, b: bool) -> None:
        """Set whether managed artists are clipped to the axes or clip path."""
        flag = bool(b)
        for artist in self._iter_artists():
            if artist is not None and hasattr(artist, "set_clip_on"):
                artist.set_clip_on(flag)

    def set_visible(self, visible: bool) -> None:
        """Set visibility for all managed artists."""
        flag = bool(visible)
        for artist in self._iter_artists():
            if artist is not None and hasattr(artist, "set_visible"):
                artist.set_visible(flag)

    def set_alpha(self, alpha: float | None) -> None:
        """Set opacity for all managed artists."""
        for artist in self._iter_artists():
            if artist is not None and hasattr(artist, "set_alpha"):
                artist.set_alpha(alpha)

    def set_zorder(self, level: float) -> None:
        """Set z-order for all managed artists."""
        z_val = float(level)
        for artist in self._iter_artists():
            if artist is not None and hasattr(artist, "set_zorder"):
                artist.set_zorder(z_val)

    def _repr_spec(self) -> tuple[str, list[str], list[tuple[str, Any]]]:
        return f"skybornplot.{type(self).__name__}", [], []

    def __repr__(self) -> str:
        title, badges, fields = self._repr_spec()
        return render_text_card(title, badges=badges, fields=fields)

    def _repr_html_(self) -> str:
        title, badges, fields = self._repr_spec()
        return render_html_card(title, badges=badges, fields=fields)


class _ScalarMappablePlotSetBase(_PlotSetBase):
    """Shared ScalarMappable forwarding for plot sets backed by a Matplotlib mappable."""

    _cmap_fallback: Any = None
    _norm_fallback: Any = None

    @property
    def _mappable(self) -> Any:
        return None

    def _on_mappable_changed(self) -> None:
        pass

    @property
    def cmap(self) -> Any:
        mappable = self._mappable
        if mappable is None:
            return self._cmap_fallback
        return mappable.cmap

    @cmap.setter
    def cmap(self, value: Any) -> None:
        self.set_cmap(value)

    @property
    def norm(self) -> Any:
        mappable = self._mappable
        if mappable is None:
            return self._norm_fallback
        return mappable.norm

    @norm.setter
    def norm(self, value: Any) -> None:
        self.set_norm(value)

    @property
    def colorbar(self) -> Any:
        mappable = self._mappable
        return getattr(mappable, "colorbar", None) if mappable is not None else None

    @colorbar.setter
    def colorbar(self, value: Any) -> None:
        self._mappable.colorbar = value

    @property
    def callbacks(self) -> Any:
        return self._mappable.callbacks

    @property
    def callbacksSM(self) -> Any:
        return self._mappable.callbacks

    def get_array(self) -> Any:
        return self._mappable.get_array()

    def set_array(self, array: Any) -> None:
        self._mappable.set_array(array)

    def get_cmap(self) -> Any:
        mappable = self._mappable
        if mappable is None:
            return self._cmap_fallback
        return mappable.get_cmap()

    def set_cmap(self, cmap: Any) -> None:
        self._cmap_fallback = cmap
        mappable = self._mappable
        if mappable is not None:
            mappable.set_cmap(cmap)
            self._on_mappable_changed()

    def get_clim(self) -> tuple[float | None, float | None]:
        return self._mappable.get_clim()

    def set_clim(self, vmin: Any = None, vmax: Any = None) -> None:
        self._mappable.set_clim(vmin, vmax)
        self._on_mappable_changed()

    def get_norm(self) -> Any:
        return self.norm

    def set_norm(self, norm: Any) -> None:
        self._norm_fallback = norm
        mappable = self._mappable
        if mappable is not None:
            mappable.set_norm(norm)
            self._on_mappable_changed()

    def to_rgba(self, x: Any, alpha: Any = None, bytes: bool = False, norm: bool = True) -> Any:
        return self._mappable.to_rgba(x, alpha=alpha, bytes=bytes, norm=norm)

    def autoscale(self) -> None:
        self._mappable.autoscale()
        self._on_mappable_changed()

    def autoscale_None(self) -> None:
        self._mappable.autoscale_None()
        self._on_mappable_changed()

    def changed(self) -> None:
        self._mappable.changed()
        self._on_mappable_changed()


class _VectorPlotSetBase(_ScalarMappablePlotSetBase):
    """Shared lifecycle and cleanup methods for Skyborn vector/streamline plot sets."""

    lines: Any
    arrows: tuple[Any, ...]
    zero_field_text: Any

    @property
    def _mappable(self) -> Any:
        return self.lines

    def _iter_artists(self) -> Iterable[Any]:
        yield self.lines
        yield from self.arrows
        yield self.zero_field_text

    @staticmethod
    def _resolve_max_magnitude(magnitude: Any, max_magnitude: Any) -> float | None:
        if max_magnitude is _UNSET:
            return (
                float(np.nanmax(magnitude))
                if magnitude is not None and np.isfinite(magnitude).any()
                else None
            )
        return None if max_magnitude is None else float(max_magnitude)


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
        self._cmap_fallback = cmap
        self._norm_fallback = None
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
                float(self.resolution) * np.clip(magnitude_value / float(self.max_magnitude), 0.0, 1.0),
                0.0,
            )

        return 0.0

    def _repr_spec(
        self,
    ) -> tuple[str, list[str], list[tuple[str, Any]]]:
        cmap = _cmap_name(self.cmap)
        badges = [f"mode={self.render_mode}", f"arrows={len(self.arrows)}"]
        fields: list[tuple[str, Any]] = [
            ("render_mode", self.render_mode),
            ("arrows", len(self.arrows)),
            ("resolution", self.resolution),
            ("integration_direction", self.integration_direction),
            ("arrowstyle", self.arrowstyle),
            ("arrowsize", self.arrowsize),
        ]
        if self.density is not None:
            fields.append(("density", self.density))
        if self.anchor is not None:
            fields.append(("anchor", self.anchor))
        if self.ncl_preset is not None:
            fields.append(("ncl_preset", self.ncl_preset))
        if self.min_magnitude is not None or self.max_magnitude is not None:
            fields.append(("magnitude_range", (self.min_magnitude, self.max_magnitude)))
        if cmap is not None:
            fields.append(("cmap", cmap))
        if self.rasterized is not None:
            fields.append(("rasterized", self.rasterized))
        return "skybornplot.CurlyVectorPlotSet", badges, fields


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
        self._cmap_fallback = cmap
        self._norm_fallback = norm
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

    def _repr_spec(
        self,
    ) -> tuple[str, list[str], list[tuple[str, Any]]]:
        cmap = _cmap_name(self.cmap)
        badges = [f"mode={self.render_mode}", f"arrows={len(self.arrows)}"]
        fields: list[tuple[str, Any]] = [
            ("render_mode", self.render_mode),
            ("arrows", len(self.arrows)),
            ("resolution", self.resolution),
            ("integration_direction", self.integration_direction),
            ("density", self.density),
            ("interpolation", self.interpolation),
            ("map_direction", self.map_direction),
            ("cyclic", self.cyclic),
        ]
        if self.ncl_preset is not None:
            fields.append(("ncl_preset", self.ncl_preset))
        if self.min_magnitude is not None or self.max_magnitude is not None:
            fields.append(("magnitude_range", (self.min_magnitude, self.max_magnitude)))
        if cmap is not None:
            fields.append(("cmap", cmap))
        if self.rasterized is not None:
            fields.append(("rasterized", self.rasterized))
        return "skybornplot.StreamlinePlotSet", badges, fields


class RepelLabelSet(_PlotSetBase):
    """Container returned by :func:`skybornplot.repel_labels`."""

    def __init__(
        self,
        axes: Any,
        texts: Iterable[Any],
        leaders: Any,
        overlaps: int,
        point_overlaps: int,
        iterations: int,
        positions: np.ndarray,
        *,
        arrows: Iterable[Any] | None = None,
        active_mask: Iterable[bool] | None = None,
        refresh_hook: Any = None,
        geometry: Any = None,
    ) -> None:
        self.axes = axes
        self.texts = list(texts)
        self.leaders = leaders
        self.arrows: list[Any] = list(arrows) if arrows is not None else []
        self.overlaps = int(overlaps)
        self.point_overlaps = int(point_overlaps)
        self.iterations = int(iterations)
        self.positions = np.asarray(positions, dtype=np.float64)
        self._active_mask = (
            [bool(flag) for flag in active_mask] if active_mask is not None else [True] * len(self.texts)
        )
        self._visible = True
        self._zorder_override: float | None = None
        self._clip_path: tuple[Any, Any] | None = None
        self._refresh_hook = refresh_hook
        self._geometry = geometry

    def _iter_artists(self) -> Iterable[Any]:
        yield from self.texts
        yield self.leaders
        yield from self.arrows

    def _iter_removable_artists(self) -> Iterable[Any]:
        yield from self._iter_artists()
        yield self._refresh_hook

    def set_clip_path(self, path: Any, transform: Any = None) -> None:
        """Apply a clip path to all managed labels, leaders, and arrow patches."""
        self._clip_path = (path, transform) if path is not None else None
        super().set_clip_path(path, transform)

    def set_visible(self, visible: bool) -> None:
        """Set visibility for active labels, leaders, arrows, and the dynamic refresh hook."""
        flag = bool(visible)
        self._visible = flag
        for idx, text in enumerate(self.texts):
            if text is not None and hasattr(text, "set_visible"):
                is_active = self._active_mask[idx] if idx < len(self._active_mask) else True
                text.set_visible(flag and bool(is_active))
        if self.leaders is not None and hasattr(self.leaders, "set_visible"):
            self.leaders.set_visible(flag)
        for arrow in self.arrows:
            if arrow is not None and hasattr(arrow, "set_visible"):
                arrow.set_visible(flag)
        if self._refresh_hook is not None:
            self._refresh_hook.set_visible(flag)

    def set_zorder(self, level: float) -> None:
        """Set label z-order while keeping leader lines, arrows, and refresh hook layered below."""
        z_val = float(level)
        self._zorder_override = z_val
        for text in self.texts:
            if text is not None and hasattr(text, "set_zorder"):
                text.set_zorder(z_val)
        if self.leaders is not None and hasattr(self.leaders, "set_zorder"):
            self.leaders.set_zorder(z_val - 0.5)
        for arrow in self.arrows:
            if arrow is not None and hasattr(arrow, "set_zorder"):
                arrow.set_zorder(z_val - 0.5)
        if self._refresh_hook is not None:
            self._refresh_hook.set_zorder(z_val - 1.0)

    def refresh(self, renderer: Any = None) -> None:
        """Re-solve label positions if axes bounds, limits, or DPI have changed."""
        if self._geometry is not None:
            self._geometry.refresh(renderer=renderer)

    def _repr_spec(
        self,
    ) -> tuple[str, list[str], list[tuple[str, Any]]]:
        active = sum(1 for flag in self._active_mask if flag)
        badges = [f"labels={len(self.texts)}", f"overlaps={self.overlaps}"]
        fields: list[tuple[str, Any]] = [
            ("labels", len(self.texts)),
            ("active_labels", active),
            ("overlaps", self.overlaps),
            ("point_overlaps", self.point_overlaps),
            ("iterations", self.iterations),
            ("leaders", self.leaders is not None or bool(self.arrows)),
        ]
        if self.arrows:
            fields.append(("arrows", len(self.arrows)))
        return "skybornplot.RepelLabelSet", badges, fields


class _ImagePlotSetBase(_ScalarMappablePlotSetBase):
    """Shared container for AxesImage-backed raster and flow plots supporting colorbar & lifecycle."""

    def __init__(
        self,
        axes: Any,
        image: Any,
        *,
        edge_image: Any = None,
        geometry: Any = None,
    ) -> None:
        self.axes = axes
        self.image = image
        self.edge_image = edge_image
        self._geometry = geometry

    def _iter_artists(self) -> Iterable[Any]:
        yield self.image
        yield self.edge_image

    @property
    def _mappable(self) -> Any:
        return self.image

    def get_alpha(self) -> float | None:
        return self.image.get_alpha()

    def set_alpha(self, alpha: float | None) -> None:
        self.image.set_alpha(alpha)

    def set_zorder(self, level: float) -> None:
        z_val = float(level)
        if self.image is not None:
            self.image.set_zorder(z_val)
        if self.edge_image is not None:
            self.edge_image.set_zorder(z_val + 0.01)

    def refresh(self, renderer: Any = None) -> None:
        """Re-rasterize image data if axes bounds, limits, or DPI have changed."""
        if self._geometry is not None:
            self._geometry.refresh(renderer=renderer)


class ProjectedRasterPlotSet(_ImagePlotSetBase):
    """Container returned by ``raster_pcolormesh``, ``reduced_gg_plot``, ``healpix_plot``, and ``geo_raster``."""

    def __init__(
        self,
        axes: Any,
        image: Any,
        *,
        grid_kind: str,
        sampling: str,
        resolution: tuple[int, int],
        uses_builtin_projection: bool,
        projection_name: str,
        edge_image: Any = None,
        geometry: Any = None,
    ) -> None:
        super().__init__(axes, image, edge_image=edge_image, geometry=geometry)
        self.grid_kind = grid_kind
        self.sampling = sampling
        self.resolution = tuple(resolution)
        self.show_edges = edge_image is not None
        self.uses_builtin_projection = bool(uses_builtin_projection)
        self.projection_name = projection_name

    def _repr_spec(
        self,
    ) -> tuple[str, list[str], list[tuple[str, Any]]]:
        cmap = _cmap_name(self.cmap)
        badges = [self.grid_kind, f"{self.resolution[0]}x{self.resolution[1]}"]
        fields: list[tuple[str, Any]] = [
            ("grid_kind", self.grid_kind),
            ("sampling", self.sampling),
            ("resolution", self.resolution),
            ("projection", self.projection_name),
            ("builtin_projection", self.uses_builtin_projection),
            ("show_edges", self.show_edges),
        ]
        if cmap is not None:
            fields.append(("cmap", cmap))
        return "skybornplot.ProjectedRasterPlotSet", badges, fields


class LicPlotSet(_ImagePlotSetBase):
    """Container returned by :func:`skybornplot.lic_plot` with fast Rust re-blending."""

    def __init__(
        self,
        axes: Any,
        image: Any,
        *,
        scalar_mappable: Any,
        lic_field: np.ndarray,
        scalar_field: np.ndarray | None,
        grayscale: bool,
        blend_mode: str,
        blend_strength: float,
        contrast: tuple[float, float],
        alpha: float,
        resolution: tuple[int, int],
        uses_builtin_projection: bool,
        projection_name: str,
        reblend_fn: Any,
        geometry: Any = None,
    ) -> None:
        super().__init__(axes, image, geometry=geometry)
        self._scalar_mappable = scalar_mappable
        self.lic_field = lic_field
        self.scalar_field = scalar_field
        self.grayscale = bool(grayscale)
        self.blend_mode = blend_mode
        self.blend_strength = float(blend_strength)
        self.contrast = (float(contrast[0]), float(contrast[1]))
        self._alpha_value = float(alpha)
        self.resolution = tuple(resolution)
        self.uses_builtin_projection = bool(uses_builtin_projection)
        self.projection_name = projection_name
        self._reblend_fn = reblend_fn

    @property
    def _mappable(self) -> Any:
        return self._scalar_mappable

    def _on_mappable_changed(self) -> None:
        if self._reblend_fn is not None and self.image is not None:
            self.image.set_data(self._reblend_fn(self))

    def get_array(self) -> Any:
        if self.scalar_field is not None and not self.grayscale:
            return self.scalar_field
        return self.lic_field

    def get_alpha(self) -> float | None:
        return self._alpha_value

    def set_alpha(self, alpha: float | None) -> None:
        from .._shared.style import _normalize_artist_alpha

        val = _normalize_artist_alpha(alpha)
        self._alpha_value = 1.0 if val is None else val
        self._on_mappable_changed()

    def _repr_spec(
        self,
    ) -> tuple[str, list[str], list[tuple[str, Any]]]:
        cmap = _cmap_name(self.cmap)
        badges = [f"blend={self.blend_mode}", f"{self.resolution[0]}x{self.resolution[1]}"]
        fields: list[tuple[str, Any]] = [
            ("blend_mode", self.blend_mode),
            ("blend_strength", self.blend_strength),
            ("grayscale", self.grayscale),
            ("contrast", self.contrast),
            ("alpha", self._alpha_value),
            ("resolution", self.resolution),
            ("projection", self.projection_name),
            ("builtin_projection", self.uses_builtin_projection),
        ]
        if cmap is not None:
            fields.append(("cmap", cmap))
        return "skybornplot.LicPlotSet", badges, fields
