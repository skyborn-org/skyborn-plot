"""Shared draw-time dynamic geometry refresh primitives for Skyborn artists."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import matplotlib.artist as martist
import matplotlib.collections as mcollections
from matplotlib.artist import allow_rasterization


class _DynamicGeometry:
    """Rebuild existing artists when a draw changes their display transform or size."""

    def __init__(
        self,
        result: Any,
        transform: Any,
        rebuild: Any,
        *,
        pass_renderer: bool = False,
    ) -> None:
        self.result = result
        self.transform = transform
        self.rebuild = rebuild
        self.pass_renderer = bool(pass_renderer)
        self._refreshing = False
        self.view = self._view()

    def _view(self):
        axes = self.result.axes
        dpi = float(axes.figure.dpi) if getattr(axes, "figure", None) is not None else 0.0
        transform = self.transform if self.transform is not None else axes.transData
        return (
            tuple(axes.bbox.bounds),
            tuple(axes.viewLim.bounds),
            tuple(transform.get_affine().get_matrix().flat),
            axes.get_xscale(),
            axes.get_yscale(),
            dpi,
        )

    def refresh(self, renderer: Any = None) -> None:
        if self._refreshing:
            return
        view = self._view()
        if view != self.view:
            self._refreshing = True
            try:
                if self.pass_renderer:
                    self.rebuild(existing_result=self.result, renderer=renderer)
                else:
                    self.rebuild(existing_result=self.result)
                self.view = self._view()
            finally:
                self._refreshing = False


if TYPE_CHECKING:
    _DynamicOnDrawBase = martist.Artist
else:
    _DynamicOnDrawBase = object


class _DynamicGeometryOnDraw(_DynamicOnDrawBase):
    """Mixin triggering :class:`_DynamicGeometry` refresh before Matplotlib draw."""

    geometry: _DynamicGeometry | None = None

    @allow_rasterization
    def draw(self, renderer) -> None:
        if self.geometry is not None:
            self.geometry.refresh(renderer=renderer)
        super().draw(renderer)


class _DynamicLineCollection(_DynamicGeometryOnDraw, mcollections.LineCollection):
    """LineCollection supporting automatic display-geometry recomputation on draw."""


class _DynamicPolyCollection(_DynamicGeometryOnDraw, mcollections.PolyCollection):
    """PolyCollection supporting automatic display-geometry recomputation on draw."""

    _skyborn_head_scalars: Any = None
    _skyborn_head_alpha: Any = None


class _DynamicRefreshHook(martist.Artist):
    """Lightweight invisible Axes artist that triggers dynamic geometry refresh before sibling draws."""

    geometry: _DynamicGeometry | None = None

    def __init__(self, *, zorder: float = 0.0) -> None:
        super().__init__()
        self.set_in_layout(False)
        self.set_zorder(zorder)

    def get_tightbbox(self, renderer: Any = None) -> Any:
        return None

    @allow_rasterization
    def draw(self, renderer) -> None:
        if self.get_visible() and self.geometry is not None:
            self.geometry.refresh(renderer=renderer)
        self.stale = False
