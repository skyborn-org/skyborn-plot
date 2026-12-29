"""Public Skyborn plotting API.

Author: Qianye Su <suqianye2000@gmail.com>
Copyright (c) 2025-2026 Qianye Su
Created: 2026-03-01 14:58:56
"""

from __future__ import annotations

import importlib
import sys
import types
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .contour import arrow_contour, arrow_contour_clabel, shadow_contourf
    from .lic import LicPlotSet, lic_plot
    from .plotting import (
        GradientFillBetween,
        SplitVerticalAxes,
        add_centered_axes,
        add_equal_axes,
        createFigure,
        create_figure,
        gradient_fill_between,
        split_vertical_axes,
    )
    from .raster import (
        ProjectedRasterPlotSet,
        geo_raster,
        healpix_plot,
        raster_pcolormesh,
        reduced_gg_plot,
    )
    from .scatter import scatter
    from .streamline import StreamlinePlotSet, streamline
    from .text import RepelLabelSet, repel_labels
    from .vector import curly_vector, curly_vector_key

try:
    __version__ = _pkg_version("skyborn-plot")
except PackageNotFoundError:  # pragma: no cover
    try:
        from ._plot_rs import __version__
    except ImportError:
        __version__ = "0.0.0+unknown"

__all__ = [
    "GradientFillBetween",
    "LicPlotSet",
    "ProjectedRasterPlotSet",
    "RepelLabelSet",
    "SplitVerticalAxes",
    "StreamlinePlotSet",
    "__version__",
    "add_centered_axes",
    "add_equal_axes",
    "arrow_contour",
    "arrow_contour_clabel",
    "createFigure",
    "create_figure",
    "curly_vector",
    "curly_vector_key",
    "geo_raster",
    "gradient_fill_between",
    "healpix_plot",
    "lic_plot",
    "raster_pcolormesh",
    "reduced_gg_plot",
    "repel_labels",
    "scatter",
    "shadow_contourf",
    "split_vertical_axes",
    "streamline",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "GradientFillBetween": (".plotting", "GradientFillBetween"),
    "LicPlotSet": (".lic", "LicPlotSet"),
    "ProjectedRasterPlotSet": (".raster", "ProjectedRasterPlotSet"),
    "RepelLabelSet": (".text", "RepelLabelSet"),
    "SplitVerticalAxes": (".plotting", "SplitVerticalAxes"),
    "StreamlinePlotSet": (".streamline", "StreamlinePlotSet"),
    "add_equal_axes": (".plotting", "add_equal_axes"),
    "add_centered_axes": (".plotting", "add_centered_axes"),
    "arrow_contour": (".contour", "arrow_contour"),
    "arrow_contour_clabel": (".contour", "arrow_contour_clabel"),
    "createFigure": (".plotting", "createFigure"),
    "create_figure": (".plotting", "create_figure"),
    "curly_vector": (".vector", "curly_vector"),
    "curly_vector_key": (".vector", "curly_vector_key"),
    "geo_raster": (".raster", "geo_raster"),
    "gradient_fill_between": (".plotting", "gradient_fill_between"),
    "healpix_plot": (".raster", "healpix_plot"),
    "lic_plot": (".lic", "lic_plot"),
    "raster_pcolormesh": (".raster", "raster_pcolormesh"),
    "reduced_gg_plot": (".raster", "reduced_gg_plot"),
    "repel_labels": (".text", "repel_labels"),
    "scatter": (".scatter", "scatter"),
    "shadow_contourf": (".contour", "shadow_contourf"),
    "split_vertical_axes": (".plotting", "split_vertical_axes"),
    "streamline": (".streamline", "streamline"),
}


class _SkybornPlotModule(types.ModuleType):
    """Package module type preserving exported callables across submodule imports."""

    def __setattr__(self, name: str, value: Any) -> None:
        # Prevent `import skybornplot.scatter` from shadowing the exported
        # `scatter` function in `__all__` with the submodule object.
        if name in _LAZY_EXPORTS and isinstance(value, types.ModuleType):
            return
        super().__setattr__(name, value)


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    module = importlib.import_module(module_name, __name__)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


sys.modules[__name__].__class__ = _SkybornPlotModule
