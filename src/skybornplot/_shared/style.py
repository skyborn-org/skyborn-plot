"""Shared style-alias and kwargs helpers for Skyborn plots."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

_SUPPORTED_CURLY_ARROWSTYLES = ("->", "-|>")
_PROFILE_PRESET_NAMES = frozenset({"profile", "vertical_profile", "vertical-profile", "lat_pressure"})
_OPEN_ARROW_HALF_ANGLE = 0.5
_OPEN_ARROW_COS_HALF = math.cos(_OPEN_ARROW_HALF_ANGLE)
_OPEN_ARROW_TWO_SIN_HALF = 2.0 * math.sin(_OPEN_ARROW_HALF_ANGLE)


def _collect_named_kwargs(scope: dict[str, Any], names: tuple[str, ...]) -> dict[str, Any]:
    """Collect a stable subset of keyword arguments from a local scope."""
    return {name: scope[name] for name in names}


def _normalize_choice(
    value: Any,
    name: str,
    choices: tuple[str, ...],
    *,
    case_insensitive: bool = True,
) -> str:
    """Validate and normalize a string option against supported choices."""
    normalized = str(value).strip()
    if case_insensitive:
        normalized = normalized.lower()
    if normalized not in choices:
        supported = ", ".join(repr(item) for item in choices)
        raise ValueError(f"{name} must be one of {supported}; got {value!r}")
    return normalized


def _normalize_ncl_preset(ncl_preset: Any) -> str | None:
    """Normalize supported NCL-like preset names."""
    if ncl_preset is None:
        return None
    preset = str(ncl_preset).strip().lower()
    if preset in _PROFILE_PRESET_NAMES:
        return "profile"
    raise ValueError(f"Unsupported ncl_preset {ncl_preset!r}")


def _normalize_supported_arrowstyle(arrowstyle: Any) -> str:
    """Validate and normalize the supported curly-vector arrow styles."""
    return _normalize_choice(
        arrowstyle,
        "arrowstyle",
        _SUPPORTED_CURLY_ARROWSTYLES,
        case_insensitive=False,
    )


def _is_bool_like(value: Any) -> bool:
    """Return True if *value* is a Python or NumPy boolean scalar."""
    return isinstance(value, (bool, np.bool_))


def _finite_float(value: Any, name: str) -> float:
    """Convert *value* to a finite float, rejecting booleans."""
    if _is_bool_like(value):
        raise ValueError(f"{name} must be a finite number, not bool")
    try:
        fval = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number, got {value!r}") from exc
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return fval


def _normalize_artist_alpha(alpha: Any) -> float | None:
    """Validate a Matplotlib-style artist alpha value."""
    if alpha is None:
        return None
    if _is_bool_like(alpha):
        raise ValueError("alpha must be a finite number between 0 and 1, not bool")

    alpha_value = float(alpha)
    if not np.isfinite(alpha_value) or not 0.0 <= alpha_value <= 1.0:
        raise ValueError("alpha must be a finite number between 0 and 1")
    return alpha_value


def _ncl_arrow_edge_size_px(
    magnitude_value: Any,
    max_mag: Any,
    min_edge_px: Any,
    max_edge_px: Any,
) -> float | np.ndarray:
    """Scale the NCL-like arrow edge size between configured pixel bounds."""
    max_mag_val = max(float(max_mag), 1e-12)
    min_edge = float(min_edge_px)
    max_edge = float(max_edge_px)
    if isinstance(magnitude_value, (int, float, np.number)):
        ratio = float(magnitude_value) / max_mag_val
        if ratio <= 0.0:
            vmf = 0.0
        elif ratio >= 1.0:
            vmf = 1.0
        else:
            vmf = ratio
        return min_edge + (max_edge - min_edge) * vmf

    arr = np.asarray(magnitude_value, dtype=float)
    if arr.ndim == 0:
        ratio = float(arr.item()) / max_mag_val
        if ratio <= 0.0:
            vmf = 0.0
        elif ratio >= 1.0:
            vmf = 1.0
        else:
            vmf = ratio
        return min_edge + (max_edge - min_edge) * vmf

    vmf_arr = np.clip(arr / max_mag_val, 0.0, 1.0)
    return min_edge + (max_edge - min_edge) * vmf_arr


def _resolve_open_arrow_size(
    edge_size_px: Any,
) -> tuple[float, float] | tuple[np.ndarray, np.ndarray]:
    """Convert an NCL-like edge size into open-head length/width pixels."""
    if isinstance(edge_size_px, (int, float, np.number)):
        edge = max(float(edge_size_px), 1.0)
        return edge * _OPEN_ARROW_COS_HALF, edge * _OPEN_ARROW_TWO_SIN_HALF

    arr = np.asarray(edge_size_px, dtype=float)
    if arr.ndim == 0:
        edge = max(float(arr.item()), 1.0)
        return edge * _OPEN_ARROW_COS_HALF, edge * _OPEN_ARROW_TWO_SIN_HALF

    edge_arr = np.maximum(arr, 1.0)
    return edge_arr * _OPEN_ARROW_COS_HALF, edge_arr * _OPEN_ARROW_TWO_SIN_HALF


def _curly_head_axes_dimensions(
    axes: Any,
    magnitude_value: Any,
    *,
    max_magnitude: Any,
    arrowsize: Any,
) -> tuple[float, float]:
    """Resolve reference-key head dimensions in axes fractions."""
    try:
        magnitude_value = float(magnitude_value)
    except (TypeError, ValueError):
        return 0.0, 0.0

    if axes is None or not np.isfinite(magnitude_value) or magnitude_value <= 0.0:
        return 0.0, 0.0

    try:
        axes_width_px = max(float(axes.bbox.width), 1.0)
        axes_height_px = max(float(axes.bbox.height), 1.0)
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return 0.0, 0.0

    try:
        max_mag = float(max_magnitude) if max_magnitude is not None else magnitude_value
    except (TypeError, ValueError):
        max_mag = magnitude_value
    if not np.isfinite(max_mag) or max_mag <= 0.0:
        max_mag = magnitude_value

    try:
        arrowsize = max(float(arrowsize), 0.1)
    except (TypeError, ValueError):
        arrowsize = 1.0

    min_edge_px = max(axes_width_px * 0.003 * arrowsize, 1.2)
    max_edge_px = max(axes_width_px * 0.012 * arrowsize, min_edge_px)
    head_length_px, head_width_px = _resolve_open_arrow_size(
        _ncl_arrow_edge_size_px(
            magnitude_value,
            max_mag=max_mag,
            min_edge_px=min_edge_px,
            max_edge_px=max_edge_px,
        )
    )
    return (
        max(float(head_length_px) / axes_width_px, 0.0),
        max(float(head_width_px) / axes_height_px, 0.0),
    )


def _normalize_curly_pivot(pivot: Any) -> str | None:
    """Map Matplotlib quiver-style pivots to curly-vector anchors."""
    if pivot is None:
        return None

    normalized = str(pivot).strip().lower()
    mapping = {
        "tail": "tail",
        "mid": "center",
        "middle": "center",
        "tip": "head",
    }
    if normalized not in mapping:
        supported = ", ".join(repr(value) for value in mapping)
        raise ValueError(f"pivot must be one of {supported}; got {pivot!r}")
    return mapping[normalized]


def _resolve_curly_anchor_alias(anchor: Any, pivot: Any) -> Any:
    """Resolve Matplotlib-style ``pivot`` into the native ``anchor`` setting."""
    pivot_anchor = _normalize_curly_pivot(pivot)
    if anchor is None:
        return pivot_anchor
    if pivot_anchor is None:
        return anchor
    if str(anchor).strip().lower() != pivot_anchor:
        raise ValueError(
            f"anchor and pivot refer to different glyph anchors; got anchor={anchor!r} and pivot={pivot!r}"
        )
    return anchor


def _resolve_curly_style_aliases(
    *,
    color: Any,
    c: Any,
    linewidth: Any,
    linewidths: Any,
    facecolor: Any,
    facecolors: Any,
    edgecolor: Any,
    edgecolors: Any,
    norm: Any,
    vmin: Any,
    vmax: Any,
    hue: Any = None,
) -> tuple[Any, Any, Any, Any, float | None, float | None]:
    """Resolve Matplotlib-style curly-vector aliases onto canonical names."""
    if hue is not None and (color is not None or c is not None):
        raise ValueError("Use only one of 'hue', 'color', or 'c'")
    if color is not None and c is not None:
        raise ValueError("Use only one of 'c' or 'color'")
    if linewidth is not None and linewidths is not None:
        raise ValueError("Use only one of 'linewidth' or 'linewidths'")
    if facecolor is not None and facecolors is not None:
        raise ValueError("Use only one of 'facecolor' or 'facecolors'")
    if edgecolor is not None and edgecolors is not None:
        raise ValueError("Use only one of 'edgecolor' or 'edgecolors'")
    if norm is not None and (vmin is not None or vmax is not None):
        raise ValueError("Use only one of 'norm' or 'vmin'/'vmax'")

    if color is None:
        color = c
    if linewidth is None:
        linewidth = linewidths
    if facecolor is None:
        facecolor = facecolors
    if edgecolor is None:
        edgecolor = edgecolors

    vmin_value = None if vmin is None else float(vmin)
    vmax_value = None if vmax is None else float(vmax)
    if vmin_value is not None and not np.isfinite(vmin_value):
        raise ValueError("vmin must be finite")
    if vmax_value is not None and not np.isfinite(vmax_value):
        raise ValueError("vmax must be finite")

    return color, linewidth, facecolor, edgecolor, vmin_value, vmax_value


def _resolve_scatter_aliases(
    c: Any,
    kwargs: dict[str, Any],
) -> tuple[Any, dict[str, Any]]:
    """Resolve singular compatibility aliases onto Matplotlib scatter kwargs."""
    resolved = dict(kwargs)

    if "color" in resolved:
        if c is not None:
            raise ValueError("Use only one of 'c' or 'color'")
        c = resolved.pop("color")

    if "linewidth" in resolved:
        if "linewidths" in resolved:
            raise ValueError("Use only one of 'linewidth' or 'linewidths'")
        resolved["linewidths"] = resolved.pop("linewidth")

    if "facecolor" in resolved:
        if "facecolors" in resolved:
            raise ValueError("Use only one of 'facecolor' or 'facecolors'")
        resolved["facecolors"] = resolved.pop("facecolor")

    if "edgecolor" in resolved:
        if "edgecolors" in resolved:
            raise ValueError("Use only one of 'edgecolor' or 'edgecolors'")
        resolved["edgecolors"] = resolved.pop("edgecolor")

    return c, resolved
