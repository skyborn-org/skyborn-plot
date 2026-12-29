"""Tests for pure-NumPy Gaussian blur fallback and optional-dependency error hints."""

from __future__ import annotations

import builtins
import io
import sys
import types
from types import SimpleNamespace
from unittest.mock import Mock, patch

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from skybornplot._adapters.cartopy_vector import _regrid_cartopy_vectors
from skybornplot._adapters.geo_grid import _compute_lonlat_grid_cartopy
from skybornplot._adapters.grid_prepare import _rcm2rgrid_fields
from skybornplot._shared.optional import (
    GEO_INSTALL_COMMAND,
    SKYBORN_INSTALL_COMMAND,
    format_optional_dependency_error,
    import_optional_dependency,
)
from skybornplot.contour import (
    _blur_filter_factory,
    _gaussian_blur_2d_fallback,
    shadow_contourf,
)
from skybornplot.vector import _regrid_non_uniform_vectors_to_uniform


def _block_import(prefixes: tuple[str, ...]):
    real_import = builtins.__import__

    def _guarded_import(name, *args, **kwargs):
        if any(name == p or name.startswith(f"{p}.") for p in prefixes):
            raise ModuleNotFoundError(f"No module named '{name}'", name=name)
        return real_import(name, *args, **kwargs)

    return _guarded_import


def test_default_shadow_contourf_renders_and_saves_png_without_scipy(tmp_path):
    x = np.linspace(-2.0, 2.0, 20)
    y = np.linspace(-1.5, 1.5, 16)
    xx, yy = np.meshgrid(x, y)
    z = np.sin(xx * 2.0) + np.cos(yy * 2.5)

    out_png = tmp_path / "shadow_no_scipy.png"
    with patch("builtins.__import__", side_effect=_block_import(("scipy",))):
        fig, ax = plt.subplots(figsize=(4, 3), dpi=100)
        cs = shadow_contourf(x, y, z, ax=ax)
        assert len(cs._skyborn_shadow_artists) > 0
        fig.savefig(out_png, format="png")
        buf = io.BytesIO()
        fig.savefig(buf, format="png")
        plt.close(fig)

    assert out_png.is_file()
    assert out_png.stat().st_size > 0
    assert buf.getvalue().startswith(b"\x89PNG\r\n\x1a\n")


@pytest.mark.parametrize("dpi", [72.0, 100.0, 150.0, 300.0])
def test_blur_fallback_matches_scipy_gaussian_filter_across_dpis(dpi: float):
    scipy_ndimage = pytest.importorskip("scipy.ndimage")

    img = np.zeros((90, 110, 4), dtype=np.float64)
    img[25:55, 30:75, 0] = 0.2
    img[25:55, 30:75, 1] = 0.3
    img[25:55, 30:75, 2] = 0.4
    img[25:55, 30:75, 3] = 0.6

    scipy_blur = _blur_filter_factory(1.2, color="black")
    assert scipy_blur is not None
    expected_out, expected_ox, expected_oy = scipy_blur(img, dpi)

    with patch("builtins.__import__", side_effect=_block_import(("scipy",))):
        fallback_blur = _blur_filter_factory(1.2, color="black")
        assert fallback_blur is not None
        actual_out, actual_ox, actual_oy = fallback_blur(img, dpi)

    assert actual_ox == expected_ox
    assert actual_oy == expected_oy
    assert actual_out.dtype == np.float32
    assert actual_out.shape == expected_out.shape
    assert float(actual_out[..., 3].max()) > 0.0
    assert float(actual_out[..., 3].min()) >= 0.0
    assert float(actual_out[..., 3].max()) <= 1.0
    # Verify non-zero halo extends outside the original opaque rectangle.
    assert float(actual_out[0:2, :, 3].max()) > 0.0 or float(actual_out[:, 0:2, 3].max()) > 0.0

    np.testing.assert_allclose(actual_out, expected_out, rtol=1e-4, atol=1e-5)

    # Also verify direct helper parity against scipy.ndimage.gaussian_filter.
    sigma_px = 1.2 * dpi / 72.0
    alpha_crop = img[20:60, 25:80, 3].astype(np.float32)
    ref = scipy_ndimage.gaussian_filter(alpha_crop, sigma=sigma_px, mode="constant", cval=0.0)
    got = _gaussian_blur_2d_fallback(alpha_crop, sigma=sigma_px, mode="constant", cval=0.0)
    assert got.dtype == np.float32
    np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-5)


def test_blur_fallback_edge_cases():
    empty = np.zeros((0, 0), dtype=np.float32)
    assert _gaussian_blur_2d_fallback(empty, sigma=1.5).shape == (0, 0)

    sample = np.array([[0.0, 0.5], [0.25, 1.0]], dtype=np.float32)
    # Very small sigma -> radius == 0 returns an unchanged float32 copy.
    tiny = _gaussian_blur_2d_fallback(sample, sigma=0.05)
    assert tiny.dtype == np.float32
    np.testing.assert_array_equal(tiny, sample)
    assert tiny is not sample

    # Zero sigma returns unchanged float32 copy.
    zero = _gaussian_blur_2d_fallback(sample, sigma=0.0)
    np.testing.assert_array_equal(zero, sample)


def test_blur_filter_prefers_scipy_when_installed():
    pytest.importorskip("scipy.ndimage")
    calls = {"count": 0}

    from scipy.ndimage import gaussian_filter as real_gaussian_filter

    def _spy_gaussian_filter(*args, **kwargs):
        calls["count"] += 1
        return real_gaussian_filter(*args, **kwargs)

    blur_fn = _blur_filter_factory(1.2, color="black")
    assert blur_fn is not None
    img = np.zeros((40, 40, 4), dtype=np.float64)
    img[15:25, 15:25, 3] = 0.5

    with patch("scipy.ndimage.gaussian_filter", side_effect=_spy_gaussian_filter):
        blur_fn(img, 72.0)

    assert calls["count"] == 1


def test_compute_lonlat_grid_cartopy_missing_cartopy_hint():
    with patch("builtins.__import__", side_effect=_block_import(("cartopy",))):
        with pytest.raises(ImportError) as exc_info:
            _compute_lonlat_grid_cartopy(
                axes=SimpleNamespace(projection=None),
                extent=(-180.0, -90.0, 180.0, 90.0),
                width=4,
                height=2,
            )

    msg = str(exc_info.value)
    assert "cartopy" in msg
    assert GEO_INSTALL_COMMAND in msg


def test_regrid_non_uniform_vectors_missing_scipy_hint():
    x = np.array([0.0, 1.0, 3.0])
    y = np.array([0.0, 2.0])
    u = np.ones((2, 3))
    v = np.ones((2, 3))

    with patch("builtins.__import__", side_effect=_block_import(("scipy",))):
        with pytest.raises(ImportError) as exc_info:
            _regrid_non_uniform_vectors_to_uniform(x, y, u, v)

    msg = str(exc_info.value)
    assert "scipy" in msg
    assert GEO_INSTALL_COMMAND in msg


def test_regrid_cartopy_vectors_missing_scipy_hint():
    with patch("builtins.__import__", side_effect=_block_import(("scipy",))):
        with pytest.raises(ImportError) as exc_info:
            _regrid_cartopy_vectors(
                src_crs=Mock(),
                target_proj=SimpleNamespace(x_limits=(0.0, 1.0), y_limits=(0.0, 1.0)),
                regrid_shape=(2, 2),
                x=np.array([0.0, 1.0]),
                y=np.array([0.0, 1.0]),
                u=np.ones((2, 2)),
                v=np.ones((2, 2)),
            )

    msg = str(exc_info.value)
    assert "scipy" in msg
    assert GEO_INSTALL_COMMAND in msg


def test_rcm2rgrid_fields_missing_skyborn_hint():
    with patch("builtins.__import__", side_effect=_block_import(("skyborn",))):
        with pytest.raises(ImportError) as exc_info:
            _rcm2rgrid_fields(
                np.zeros((2, 2)),
                np.zeros((2, 2)),
                (np.zeros((2, 2)),),
                np.array([0.0, 1.0]),
                np.array([0.0, 1.0]),
            )

    msg = str(exc_info.value)
    assert "skyborn.interp.rcm2rgrid" in msg
    assert SKYBORN_INSTALL_COMMAND in msg


def test_optional_dependency_helper_formatting_and_missing_attr():
    msg = format_optional_dependency_error(
        "scipy",
        install_command=GEO_INSTALL_COMMAND,
    )
    assert msg == f"scipy is required. Install it with: {GEO_INSTALL_COMMAND}"

    fake_mod = types.ModuleType("fake_optional_pkg")
    with patch.dict(sys.modules, {"fake_optional_pkg": fake_mod}):
        with pytest.raises(ImportError, match="fake_optional_pkg is required"):
            import_optional_dependency(
                "fake_optional_pkg",
                attr="missing_symbol",
                install_command="pip install fake-pkg",
            )
