"""Shared Matplotlib artist and ScalarMappable proxy forwarding for contour helpers."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
import types
from typing import Any

import numpy as np
from matplotlib.collections import Collection


def _clear_artist_agg_filter_cache(artist: Any) -> None:
    agg_filter = artist.get_agg_filter() if hasattr(artist, "get_agg_filter") else None
    clear_cache = getattr(agg_filter, "_clear_cache", None)
    if callable(clear_cache):
        clear_cache()


def _scale_proxy_alpha(alpha: Any, scale: float) -> Any:
    if alpha is None:
        return scale
    if isinstance(alpha, (int, float, np.integer, np.floating)):
        return float(np.clip(float(alpha) * scale, 0.0, 1.0))
    return np.clip(np.asarray(alpha, dtype=float) * scale, 0.0, 1.0)


def _install_contour_proxy_hooks(
    contour_set: Any,
    proxy_artists: list[Any],
    *,
    base_zorder: float | None = None,
    alpha_scales: Mapping[int, float] | None = None,
    on_color_change: Callable[[Any], None] | None = None,
) -> None:
    """Bind artist and mappable mutators on *contour_set* to forward to *proxy_artists*.

    Keeps the backing *contour_set* hidden when ``set_visible(True)`` is called,
    preserves per-artist relative z-order offsets, scales shadow proxy opacity
    proportionally to its initial alpha, and guards color recomputations against
    re-entrant ``changed()`` callbacks.
    """
    if base_zorder is None:
        get_zorder = getattr(contour_set, "get_zorder", None)
        resolved_base_zorder = float(get_zorder()) if callable(get_zorder) else 0.0
    else:
        resolved_base_zorder = float(base_zorder)

    zorder_offsets: dict[int, float] = {}
    for artist in proxy_artists:
        if artist is not None and hasattr(artist, "get_zorder"):
            zorder_offsets[id(artist)] = float(artist.get_zorder()) - resolved_base_zorder

    resolved_alpha_scales: dict[int, float] = (
        {int(k): float(v) for k, v in alpha_scales.items()} if alpha_scales else {}
    )

    original_remove = getattr(contour_set, "remove", None)
    original_set_clip_path = getattr(contour_set, "set_clip_path", None)
    original_set_clip_on = getattr(contour_set, "set_clip_on", None)
    original_set_visible = getattr(contour_set, "set_visible", None)
    original_set_alpha = getattr(contour_set, "set_alpha", None)
    original_set_zorder = getattr(contour_set, "set_zorder", None)
    original_set_norm = getattr(contour_set, "set_norm", None)
    original_set_cmap = getattr(contour_set, "set_cmap", None)
    original_set_clim = getattr(contour_set, "set_clim", None)
    original_changed = getattr(contour_set, "changed", None)

    syncing = False
    callback_id: Any = None

    def _run_color_sync(target: Any) -> None:
        if on_color_change is not None and proxy_artists:
            on_color_change(target)

    def _on_mappable_callback(mappable: Any) -> None:
        nonlocal syncing
        if syncing:
            return
        syncing = True
        try:
            _run_color_sync(mappable)
        finally:
            syncing = False

    callbacks = getattr(contour_set, "callbacks", None)
    if on_color_change is not None and callbacks is not None and hasattr(callbacks, "connect"):
        callback_id = callbacks.connect("changed", _on_mappable_callback)

    def _remove(self: Any) -> Any:
        nonlocal callback_id
        if callback_id is not None and callbacks is not None and hasattr(callbacks, "disconnect"):
            try:
                callbacks.disconnect(callback_id)
            except (KeyError, ValueError):
                pass
            callback_id = None
        for artist in list(proxy_artists):
            if artist is None:
                continue
            _clear_artist_agg_filter_cache(artist)
            if hasattr(artist, "remove"):
                try:
                    artist.remove()
                except (ValueError, NotImplementedError):
                    pass
        proxy_artists.clear()
        if callable(original_remove):
            return original_remove()
        return None

    def _set_clip_path(self: Any, path: Any, transform: Any = None) -> None:
        if callable(original_set_clip_path):
            original_set_clip_path(path, transform)
        for artist in proxy_artists:
            if artist is not None and hasattr(artist, "set_clip_path"):
                artist.set_clip_path(path, transform)

    def _set_clip_on(self: Any, b: bool) -> None:
        if callable(original_set_clip_on):
            original_set_clip_on(b)
        for artist in proxy_artists:
            if artist is not None and hasattr(artist, "set_clip_on"):
                artist.set_clip_on(b)

    def _set_visible(self: Any, b: bool) -> None:
        flag = bool(b)
        # Keep the backing contour set hidden so it never double-renders over proxies.
        if callable(original_set_visible):
            original_set_visible(False)
        if not isinstance(self, Collection):
            for collection in getattr(self, "collections", ()):
                if hasattr(collection, "set_visible"):
                    collection.set_visible(False)
        for artist in proxy_artists:
            if artist is not None and hasattr(artist, "set_visible"):
                artist.set_visible(flag)

    def _set_alpha(self: Any, alpha: Any) -> None:
        if callable(original_set_alpha):
            original_set_alpha(alpha)
        for artist in proxy_artists:
            if artist is None or not hasattr(artist, "set_alpha"):
                continue
            scale = resolved_alpha_scales.get(id(artist))
            if scale is not None:
                _clear_artist_agg_filter_cache(artist)
                artist.set_alpha(_scale_proxy_alpha(alpha, scale))
            else:
                artist.set_alpha(alpha)

    def _set_zorder(self: Any, level: Any) -> None:
        if callable(original_set_zorder):
            original_set_zorder(level)
        if level is None:
            get_zorder = getattr(self, "get_zorder", None)
            z_val = float(get_zorder()) if callable(get_zorder) else 0.0
        else:
            z_val = float(level)
        for artist in proxy_artists:
            if artist is not None and hasattr(artist, "set_zorder"):
                offset = zorder_offsets.get(id(artist), 0.0)
                artist.set_zorder(z_val + offset)

    def _set_norm(self: Any, norm: Any) -> None:
        nonlocal syncing
        was_syncing = syncing
        syncing = True
        try:
            if callable(original_set_norm):
                original_set_norm(norm)
            if not was_syncing:
                _run_color_sync(self)
        finally:
            syncing = was_syncing

    def _set_cmap(self: Any, cmap: Any) -> None:
        nonlocal syncing
        was_syncing = syncing
        syncing = True
        try:
            if callable(original_set_cmap):
                original_set_cmap(cmap)
            if not was_syncing:
                _run_color_sync(self)
        finally:
            syncing = was_syncing

    def _set_clim(self: Any, vmin: Any = None, vmax: Any = None) -> None:
        nonlocal syncing
        was_syncing = syncing
        syncing = True
        try:
            if callable(original_set_clim):
                original_set_clim(vmin, vmax)
            if not was_syncing:
                _run_color_sync(self)
        finally:
            syncing = was_syncing

    def _changed(self: Any) -> None:
        nonlocal syncing
        was_syncing = syncing
        syncing = True
        try:
            if callable(original_changed):
                original_changed()
            if not was_syncing:
                _run_color_sync(self)
        finally:
            syncing = was_syncing

    def _iter_obstacle_artists(self: Any) -> Iterable[Any]:
        return tuple(artist for artist in proxy_artists if artist is not None)

    contour_set.remove = types.MethodType(_remove, contour_set)
    contour_set.set_clip_path = types.MethodType(_set_clip_path, contour_set)
    contour_set.set_clip_on = types.MethodType(_set_clip_on, contour_set)
    contour_set.set_visible = types.MethodType(_set_visible, contour_set)
    contour_set.set_alpha = types.MethodType(_set_alpha, contour_set)
    contour_set.set_zorder = types.MethodType(_set_zorder, contour_set)
    contour_set.set_norm = types.MethodType(_set_norm, contour_set)
    contour_set.set_cmap = types.MethodType(_set_cmap, contour_set)
    contour_set.set_clim = types.MethodType(_set_clim, contour_set)
    contour_set.changed = types.MethodType(_changed, contour_set)
    contour_set._iter_obstacle_artists = types.MethodType(_iter_obstacle_artists, contour_set)
