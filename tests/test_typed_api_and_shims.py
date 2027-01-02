"""Tests for explicit public signatures, typed overloads, and additive API shims."""

from __future__ import annotations

import inspect
import warnings

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest

import skybornplot as splt
from skybornplot.contour import arrow_contour, arrow_contour_clabel, shadow_contourf
from skybornplot.lic import lic_plot
from skybornplot.plotting import createFigure, create_figure, gradient_fill_between
from skybornplot.scatter import scatter
from skybornplot.streamline import streamline
from skybornplot.vector import curly_vector, curly_vector_key

matplotlib.use("Agg")


def _sample_grid(nx: int = 16, ny: int = 12):
    x = np.linspace(-2.0, 2.0, nx)
    y = np.linspace(-1.5, 1.5, ny)
    xx, yy = np.meshgrid(x, y)
    u = -yy
    v = xx
    z = np.exp(-(xx**2 + yy**2))
    return x, y, xx, yy, u, v, z


class TestExplicitSignatures:
    """Verify runtime inspect.signature exposes explicit keyword params and return annotations."""

    @pytest.mark.parametrize(
        ("func", "expected_params", "expected_return"),
        [
            (
                streamline,
                {
                    "ds",
                    "x",
                    "y",
                    "u",
                    "v",
                    "ax",
                    "density",
                    "hue",
                    "arrowstyle",
                    "arrowsize",
                    "interpolation",
                    "cyclic",
                    "taper",
                    "style",
                    "isel",
                },
                "StreamlinePlotSet",
            ),
            (
                curly_vector,
                {
                    "ds",
                    "x",
                    "y",
                    "u",
                    "v",
                    "ax",
                    "density",
                    "hue",
                    "arrowstyle",
                    "arrowsize",
                    "anchor",
                    "pivot",
                    "ref_magnitude",
                    "ref_length",
                    "avoid_overlap",
                    "color_along_curve",
                    "isel",
                },
                "CurlyVectorPlotSet",
            ),
            (
                curly_vector_key,
                {
                    "ax",
                    "curly_vector_set",
                    "U",
                    "units",
                    "label",
                    "description",
                    "width",
                    "height",
                    "loc",
                    "x",
                    "y",
                    "coordinates",
                    "labelpos",
                    "labelsep",
                    "color",
                    "labelcolor",
                    "fontproperties",
                    "angle",
                    "zorder",
                    "frameon",
                    "kwargs",
                },
                "CurlyVectorKey",
            ),
            (
                scatter,
                {
                    "ax",
                    "s",
                    "c",
                    "color",
                    "where",
                    "mask",
                    "density",
                    "distance",
                    "min_distance",
                    "placement",
                    "pattern",
                    "thin_method",
                    "priority",
                    "seed",
                    "transform",
                    "zorder",
                },
                "PathCollection",
            ),
            (
                arrow_contour,
                {
                    "ax",
                    "arrows",
                    "arrow_count",
                    "arrow_size",
                    "arrow_length_fraction",
                    "arrow_length_points",
                    "arrow_max_length",
                    "positive_direction",
                    "arrow_color",
                    "arrow_linewidth",
                    "arrow_zorder",
                    "arrowstyle",
                    "arrow_style",
                    "arrow_angle",
                    "arrow_min_spacing",
                    "arrow_min_path_length",
                },
                "QuadContourSet",
            ),
            (
                arrow_contour_clabel,
                {
                    "contour_set",
                    "fontsize",
                    "inline",
                    "inline_spacing",
                    "fmt",
                    "colors",
                    "use_clabeltext",
                    "manual",
                    "rightside_up",
                    "zorder",
                },
                "list[Text]",
            ),
            (
                shadow_contourf,
                {
                    "ax",
                    "shadow",
                    "shadow_offset",
                    "shadow_alpha",
                    "shadow_color",
                    "shadow_blur",
                    "shadow_boundary_margin",
                    "shadow_backend",
                    "shadow_engine",
                },
                "QuadContourSet",
            ),
            (
                lic_plot,
                {
                    "ax",
                    "scalar",
                    "cmap",
                    "kernel_length",
                    "blend_mode",
                    "interpolation",
                    "cyclic",
                    "resolution",
                    "dynamic",
                },
                "LicPlotSet",
            ),
            (
                gradient_fill_between,
                {
                    "ax",
                    "y2",
                    "cmap",
                    "alpha",
                    "resolution",
                    "interpolation",
                    "zorder",
                    "edge_mode",
                },
                "GradientFillBetween",
            ),
            (
                create_figure,
                {"figsize", "dpi", "subplot_adj"},
                "Figure",
            ),
            (
                createFigure,
                {"figsize", "dpi", "subplotAdj"},
                "Figure",
            ),
        ],
    )
    def test_public_signature_and_return_annotation(
        self,
        func,
        expected_params: set[str],
        expected_return: str,
    ) -> None:
        sig = inspect.signature(func)
        assert expected_params.issubset(sig.parameters.keys())
        assert sig.return_annotation == expected_return


class TestOptionalAxesFallback:
    """Verify lic_plot and gradient_fill_between accept optional ax with plt.gca() fallback."""

    def test_lic_plot_optional_ax_call_styles(self) -> None:
        x, y, _, _, u, v, _ = _sample_grid()
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(6, 2), dpi=60)

        res_pos = lic_plot(ax1, x, y, u, v, resolution=(32, 24), dynamic=False)
        res_kw = lic_plot(x, y, u, v, ax=ax2, resolution=(32, 24), dynamic=False)

        plt.sca(ax3)
        res_gca = lic_plot(x, y, u, v, resolution=(32, 24), dynamic=False)

        assert res_pos.image.axes is ax1
        assert res_kw.image.axes is ax2
        assert res_gca.image.axes is ax3

        with pytest.raises(TypeError, match="both positionally and via ax="):
            lic_plot(ax1, x, y, u, v, ax=ax2, resolution=(16, 12), dynamic=False)

        plt.close(fig)

    def test_gradient_fill_between_optional_ax_call_styles(self) -> None:
        x = np.linspace(0.0, 2.0, 12)
        y1 = x + 1.0
        y2 = x + 2.5

        fig, (ax1, ax2, ax3, ax4) = plt.subplots(1, 4, figsize=(8, 2), dpi=60)

        res_pos = gradient_fill_between(ax1, x, y1, y2, resolution=8)
        res_kw = gradient_fill_between(x, y1, y2, ax=ax2, resolution=8)
        res_kw_y2 = gradient_fill_between(x, y1, y2=y2, ax=ax3, resolution=8)

        plt.sca(ax4)
        res_gca = gradient_fill_between(x, y1, resolution=8)

        assert res_pos.images[0].axes is ax1
        assert res_kw.images[0].axes is ax2
        assert res_kw_y2.images[0].axes is ax3
        assert res_gca.images[0].axes is ax4

        with pytest.raises(TypeError, match="both positionally and via ax="):
            gradient_fill_between(ax1, x, y1, y2, ax=ax2, resolution=8)

        with pytest.raises(TypeError, match="Axes"):
            gradient_fill_between(x, y1, y2, ax="not_an_axes", resolution=8)  # type: ignore[arg-type]

        plt.close(fig)


class TestCreateFigureShim:
    """Verify create_figure scoping and deprecated createFigure wrapper."""

    def test_create_figure_export_and_figure_scoped_subplots_adjust(self) -> None:
        assert splt.create_figure is create_figure
        assert "create_figure" in splt.__all__

        other_fig = plt.figure(figsize=(5, 4), dpi=80)
        other_fig.subplots_adjust(left=0.11, right=0.89, top=0.88, bottom=0.12)
        before_other = (
            other_fig.subplotpars.left,
            other_fig.subplotpars.right,
            other_fig.subplotpars.top,
            other_fig.subplotpars.bottom,
        )

        # Ensure other_fig is current when create_figure is called, and verify
        # figure.subplots_adjust mutates only the newly created figure.
        plt.figure(other_fig.number)
        fig = create_figure(
            figsize=(9, 6),
            dpi=120,
            subplot_adj={"left": 0.22, "right": 0.78, "top": 0.81, "bottom": 0.19},
        )

        assert fig.get_figwidth() == pytest.approx(9.0)
        assert fig.get_figheight() == pytest.approx(6.0)
        assert fig.dpi == 120
        assert fig.subplotpars.left == pytest.approx(0.22)
        assert fig.subplotpars.right == pytest.approx(0.78)
        assert fig.subplotpars.top == pytest.approx(0.81)
        assert fig.subplotpars.bottom == pytest.approx(0.19)

        after_other = (
            other_fig.subplotpars.left,
            other_fig.subplotpars.right,
            other_fig.subplotpars.top,
            other_fig.subplotpars.bottom,
        )
        assert after_other == pytest.approx(before_other)

        plt.close(fig)
        plt.close(other_fig)

    def test_createFigure_emits_deprecation_warning_and_forwards(self) -> None:
        with pytest.warns(DeprecationWarning, match="create_figure"):
            fig = createFigure(
                figsize=(7, 5),
                dpi=100,
                subplotAdj={"left": 0.25, "right": 0.75},
            )

        assert fig.get_figwidth() == pytest.approx(7.0)
        assert fig.get_figheight() == pytest.approx(5.0)
        assert fig.dpi == 100
        assert fig.subplotpars.left == pytest.approx(0.25)
        assert fig.subplotpars.right == pytest.approx(0.75)
        plt.close(fig)


class TestArrowContourStyleShim:
    """Verify arrow_contour accepts arrowstyle, deprecates arrow_style, and rejects both."""

    @pytest.mark.parametrize("style", ["swept", "line", "filled"])
    def test_arrowstyle_accepted_without_warning(self, style: str) -> None:
        _, _, xx, yy, _, _, z = _sample_grid()
        fig, ax = plt.subplots(figsize=(3, 3), dpi=60)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", DeprecationWarning)
            cs = arrow_contour(ax, xx, yy, z, levels=[0.3, 0.6], arrowstyle=style)

        assert cs is not None
        assert not [w for w in caught if issubclass(w.category, DeprecationWarning)]
        plt.close(fig)

    def test_arrow_style_alias_emits_deprecation_warning(self) -> None:
        _, _, xx, yy, _, _, z = _sample_grid()
        fig, ax = plt.subplots(figsize=(3, 3), dpi=60)

        with pytest.warns(DeprecationWarning, match="arrowstyle"):
            cs = arrow_contour(ax, xx, yy, z, levels=[0.4], arrow_style="line")

        assert cs is not None
        plt.close(fig)

    def test_both_arrowstyle_and_arrow_style_raise_type_error(self) -> None:
        _, _, xx, yy, _, _, z = _sample_grid()
        fig, ax = plt.subplots(figsize=(3, 3), dpi=60)

        with pytest.raises(TypeError, match="both arrowstyle and arrow_style"):
            arrow_contour(ax, xx, yy, z, levels=[0.4], arrowstyle="swept", arrow_style="line")

        plt.close(fig)

    def test_invalid_arrowstyle_raises_value_error_with_parameter_name(self) -> None:
        _, _, xx, yy, _, _, z = _sample_grid()
        fig, ax = plt.subplots(figsize=(3, 3), dpi=60)

        with pytest.raises(ValueError, match="arrowstyle"):
            arrow_contour(ax, xx, yy, z, levels=[0.4], arrowstyle="bogus")  # type: ignore[arg-type]

        plt.close(fig)


class TestUnexpectedKeywordRejection:
    """Verify public and refactored private plotting wrappers reject unknown kwargs with TypeError."""

    def test_unknown_kwargs_raise_type_error(self) -> None:
        from skybornplot._core.streamline_engine import _streamline_ncl_impl
        from skybornplot.vector import (
            _curly_vector_from_arrays,
            _curly_vector_from_dataset,
            _curly_vector_ncl,
        )

        x, y, _, _, u, v, _ = _sample_grid()
        fig, ax = plt.subplots(figsize=(3, 3), dpi=60)
        try:
            with pytest.raises(TypeError, match="unexpected keyword argument"):
                curly_vector(ax, x, y, u, v, unknown_option=1)  # type: ignore[call-overload]
            with pytest.raises(TypeError, match="unexpected keyword argument"):
                streamline(ax, x, y, u, v, unknown_option=1)  # type: ignore[call-overload]
            with pytest.raises(TypeError, match="unexpected keyword argument"):
                _curly_vector_ncl(ax, x, y, u, v, unknown_option=1)
            with pytest.raises(TypeError, match="unexpected keyword argument"):
                _curly_vector_from_arrays(ax, x, y, u, v, unknown_option=1)
            with pytest.raises(TypeError, match="unexpected keyword argument"):
                _curly_vector_from_dataset(None, ax=ax, unknown_option=1)  # type: ignore[arg-type]
            with pytest.raises(TypeError, match="unexpected keyword argument"):
                _streamline_ncl_impl(ax, x, y, u, v, unknown_option=1)
        finally:
            plt.close(fig)

    def test_figure_pickling_with_dynamic_rebuild_partials(self) -> None:
        import pickle

        x, y, _, _, u, v, _ = _sample_grid()
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5, 2.5), dpi=60)
        try:
            curly_vector(ax1, x, y, u, v, density=0.8)
            streamline(ax2, x, y, u, v, density=0.8)
            payload = pickle.dumps(fig)
            restored = pickle.loads(payload)
            assert len(restored.axes) == 2
            plt.close(restored)
        finally:
            plt.close(fig)
