"""Public Line Integral Convolution (LIC) visualization API."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, TypedDict, overload

from ._core.lic_engine import _lic_plot_impl
from ._core.result import LicPlotSet
from ._shared.axes import _resolve_axes_and_args

if TYPE_CHECKING:  # pragma: no cover
    from matplotlib.axes import Axes  # pragma: no cover
    from typing_extensions import Unpack  # pragma: no cover

    class _LicPlotOptions(TypedDict, total=False):
        scalar: Any
        cmap: Any
        norm: Any
        vmin: float | None
        vmax: float | None
        transform: Any
        kernel_length: int
        step_px: float
        contrast: tuple[float, float]
        blend_mode: Literal["luminance", "soft_light", "multiply"]
        blend_strength: float
        interpolation: Literal["bessel", "linear"]
        map_direction: bool
        cyclic: bool
        period_x: float | None
        resolution: int | tuple[int, int] | None
        oversample: float
        seed: int
        alpha: float
        zorder: float
        stagnation_eps: float | None
        pole_cos_floor: float | None
        jacobian_det_eps: float | None
        dynamic: bool


__all__ = [
    "LicPlotSet",
    "lic_plot",
]


@overload
def lic_plot(
    ax: Axes,
    x: Any,
    y: Any,
    u: Any,
    v: Any,
    /,
    **kwargs: Unpack[_LicPlotOptions],
) -> LicPlotSet: ...


@overload
def lic_plot(
    x: Any,
    y: Any,
    u: Any,
    v: Any,
    /,
    *,
    ax: Axes | None = None,
    **kwargs: Unpack[_LicPlotOptions],
) -> LicPlotSet: ...


def lic_plot(
    *args: Any,
    ax: Axes | None = None,
    scalar: Any = None,
    cmap: Any = "viridis",
    norm: Any = None,
    vmin: float | None = None,
    vmax: float | None = None,
    transform: Any = None,
    kernel_length: int = 31,
    step_px: float = 0.85,
    contrast: tuple[float, float] = (2.0, 98.0),
    blend_mode: Literal["luminance", "soft_light", "multiply"] = "luminance",
    blend_strength: float = 0.72,
    interpolation: Literal["bessel", "linear"] = "bessel",
    map_direction: bool = True,
    cyclic: bool = False,
    period_x: float | None = None,
    resolution: int | tuple[int, int] | None = None,
    oversample: float = 1.0,
    seed: int = 0,
    alpha: float = 1.0,
    zorder: float = 1.0,
    stagnation_eps: float | None = None,
    pole_cos_floor: float | None = None,
    jacobian_det_eps: float | None = None,
    dynamic: bool = True,
) -> LicPlotSet:
    """Render a parallel Line Integral Convolution (LIC) flow texture on *ax*.

    Supports regular Matplotlib ``Axes`` (including log-pressure / inverted
    vertical sections) and Cartopy ``GeoAxes`` (using analytical inverse
    projections with automatic fallback to ``transform_points``).

    Supported call styles
    ---------------------
    - ``lic_plot(ax, x, y, u, v, ...)``
    - ``lic_plot(x, y, u, v, ..., ax=ax)``
    - ``lic_plot(x, y, u, v, ...)``

    Parameters
    ----------
    ax : matplotlib.axes.Axes or cartopy.mpl.geoaxes.GeoAxes, optional
        Target axes. Defaults to ``matplotlib.pyplot.gca()`` when omitted.
    x, y : array-like
        1D or 2D rectilinear coordinates matching ``u`` and ``v``.
    u, v : array-like
        2D horizontal (or cross-section) velocity components. ``NaN`` and masked
        values remain transparent with zero bleeding across boundaries.
    scalar : array-like, False, or None, default: None
        Optional 2D scalar field to color-map under the LIC texture. Pass
        ``None`` to color by speed ``hypot(u, v)``, or ``False`` for a
        grayscale-only flow texture.
    cmap, norm, vmin, vmax : optional
        Colormap and normalization applied to ``scalar``.
    transform : optional
        Cartopy CRS of ``x, y, u, v`` when plotting on a ``GeoAxes``.
    kernel_length : int, default: 31
        Total forward + backward RK2 convolution kernel length (``>= 3``).
    step_px : float, default: 0.85
        RK2 integration step size in screen pixels.
    contrast : tuple[float, float], default: (2.0, 98.0)
        Lower and upper percentiles used for contrast stretching.
    blend_mode : {"luminance", "soft_light", "multiply"}, default: "luminance"
        Compositing mode combining LIC texture with scalar colors.
    blend_strength : float, default: 0.72
        Texture modulation strength in ``[0, 1]``.
    interpolation : {"bessel", "linear"}, default: "bessel"
        Vector interpolation scheme reused from ``ncl_stream``.
    map_direction : bool, default: True
        Adjust screen-space tangent direction by local axis aspect / ``cos(lat)``.
    cyclic : bool, default: False
        Treat ``x`` as periodic (wrapping across ``period_x``).
    period_x : float, optional
        Explicit period when ``cyclic=True`` (defaults to auto-detected span).
    resolution : int or tuple[int, int], optional
        Explicit output pixel ``(width, height)``; defaults to axes box pixels.
    oversample : float, default: 1.0
        Pixel density multiplier when ``resolution`` is omitted.
    seed : int, default: 0
        Deterministic PRNG seed for the LIC noise texture.
    alpha : float, default: 1.0
        Overall image opacity in ``[0, 1]``.
    zorder : float, default: 1.0
        Artist draw order.
    dynamic : bool, default: True
        Re-render automatically on zoom, pan, or figure resize.

    Returns
    -------
    LicPlotSet
        Image-backed result container supporting ``colorbar``, ``set_cmap``,
        ``set_clim``, ``set_norm``, ``set_alpha``, ``set_clip_path``,
        ``set_zorder``, and ``remove``.
    """
    axes, rest = _resolve_axes_and_args(args, ax, name="lic_plot", min_rest=4, max_rest=4)
    x, y, u, v = rest
    return _lic_plot_impl(
        axes,
        x,
        y,
        u,
        v,
        scalar=scalar,
        cmap=cmap,
        norm=norm,
        vmin=vmin,
        vmax=vmax,
        transform=transform,
        kernel_length=kernel_length,
        step_px=step_px,
        contrast=contrast,
        blend_mode=blend_mode,
        blend_strength=blend_strength,
        interpolation=interpolation,
        map_direction=map_direction,
        cyclic=cyclic,
        period_x=period_x,
        resolution=resolution,
        oversample=oversample,
        seed=seed,
        alpha=alpha,
        zorder=zorder,
        stagnation_eps=stagnation_eps,
        pole_cos_floor=pole_cos_floor,
        jacobian_det_eps=jacobian_det_eps,
        dynamic=dynamic,
    )
