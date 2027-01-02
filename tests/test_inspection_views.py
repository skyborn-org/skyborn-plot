"""Tests for unified plain-text __repr__() and escaped _repr_html_() inspection views."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from skybornplot._core.result import (
    CurlyVectorPlotSet,
    LicPlotSet,
    ProjectedRasterPlotSet,
    RepelLabelSet,
    StreamlinePlotSet,
)
from skybornplot._split_axes import SplitVerticalAxes
from skybornplot.plotting import GradientFillBetween


def test_curly_vector_plot_set_repr_and_html() -> None:
    fig, ax = plt.subplots()
    try:
        ps = CurlyVectorPlotSet(
            lines=None,
            arrows=[object(), object(), object()],
            resolution=0.05,
            magnitude=np.array([[1.0, 5.0]]),
            zorder=2.0,
            transform=None,
            axes=ax,
            linewidth=1.0,
            color="k",
            cmap="viridis",
            arrowsize=1.2,
            arrowstyle="-|>",
            start_points=None,
            integration_direction="forward",
            grains=15,
            broken_streamlines=True,
            density=1.5,
            anchor="tail",
            ncl_preset="default",
            rasterized=False,
        )
        text = repr(ps)
        html_out = ps._repr_html_()

        assert "skybornplot.CurlyVectorPlotSet" in text
        assert "ncl_curly" in text
        assert "arrows=3" in text
        assert "0.05" in text
        assert "0x" not in text

        assert "sbp-card" in html_out
        assert "skybornplot.CurlyVectorPlotSet" in html_out
        assert "ncl_curly" in html_out
        assert "viridis" in html_out
    finally:
        plt.close(fig)


def test_streamline_plot_set_repr_and_html() -> None:
    fig, ax = plt.subplots()
    try:
        ps = StreamlinePlotSet(
            lines=None,
            arrows=[object()],
            resolution=0.1,
            magnitude=np.array([[2.0, 4.0]]),
            zorder=2.0,
            transform=None,
            axes=ax,
            linewidth=1.0,
            color="b",
            cmap="plasma",
            norm=None,
            arrowsize=1.0,
            arrowstyle="-|>",
            start_points=None,
            integration_direction="both",
            density=(1.0, 2.0),
            interpolation="bessel",
            cyclic=True,
        )
        text = repr(ps)
        html_out = ps._repr_html_()

        assert "skybornplot.StreamlinePlotSet" in text
        assert "ncl_stream" in text
        assert "bessel" in text
        assert "sbp-card" in html_out
        assert "plasma" in html_out
    finally:
        plt.close(fig)


def test_repel_label_set_repr_and_html() -> None:
    fig, ax = plt.subplots()
    try:
        texts = [ax.text(0.1, 0.2, "A"), ax.text(0.5, 0.6, "B")]
        ps = RepelLabelSet(
            axes=ax,
            texts=texts,
            leaders=object(),
            overlaps=1,
            point_overlaps=0,
            iterations=14,
            positions=np.array([[0.1, 0.2], [0.5, 0.6]]),
            active_mask=[True, False],
        )
        text = repr(ps)
        html_out = ps._repr_html_()

        assert "skybornplot.RepelLabelSet" in text
        assert "labels=2" in text
        assert "overlaps=1" in text
        assert "14" in text
        assert "sbp-card" in html_out
        assert "active_labels" in html_out
    finally:
        plt.close(fig)


def test_projected_raster_and_lic_plot_set_repr_and_html_escaping() -> None:
    fig, ax = plt.subplots()
    try:
        img = ax.imshow(np.zeros((4, 4)), cmap="coolwarm")
        malicious_proj = "<script>alert('xss')</script>"
        raster = ProjectedRasterPlotSet(
            axes=ax,
            image=img,
            grid_kind="healpix",
            sampling="nearest",
            resolution=(512, 256),
            uses_builtin_projection=True,
            projection_name=malicious_proj,
        )
        text_r = repr(raster)
        html_r = raster._repr_html_()
        assert "skybornplot.ProjectedRasterPlotSet" in text_r
        assert "healpix" in text_r
        assert "(512, 256)" in text_r
        assert "<script>" not in html_r
        assert "&lt;script&gt;alert(&#x27;xss&#x27;)&lt;/script&gt;" in html_r

        lic = LicPlotSet(
            axes=ax,
            image=img,
            scalar_mappable=img,
            lic_field=np.zeros((4, 4)),
            scalar_field=np.ones((4, 4)),
            grayscale=False,
            blend_mode="multiply<img src=x>",
            blend_strength=0.65,
            contrast=(0.1, 0.9),
            alpha=0.8,
            resolution=(320, 180),
            uses_builtin_projection=False,
            projection_name="PlateCarree",
            reblend_fn=None,
        )
        text_l = repr(lic)
        html_l = lic._repr_html_()
        assert "skybornplot.LicPlotSet" in text_l
        assert "0.65" in text_l
        assert "<img src=x>" not in html_l
        assert "&lt;img src=x&gt;" in html_l
    finally:
        plt.close(fig)


def test_split_vertical_axes_repr_and_html_truncation() -> None:
    fig, axes_arr = plt.subplots(15, 1)
    try:
        axes_tuple = tuple(axes_arr)
        for idx, ax in enumerate(axes_tuple):
            ax.set_ylim(idx * 10.0, (idx + 1) * 10.0)
        sva = SplitVerticalAxes(
            axes_tuple,
            seam_levels=(100.0, 200.0),
            share_x=True,
        )
        text = repr(sva)
        html_out = sva._repr_html_()

        assert "skybornplot.SplitVerticalAxes" in text
        assert "panels=15" in text
        assert "seams=2" in text
        assert "... (3 more)" in text

        assert "sbp-card" in html_out
        assert "... (3 more)" in html_out
        assert "100" in html_out
    finally:
        plt.close(fig)


def test_gradient_fill_between_repr_and_html() -> None:
    fig, ax = plt.subplots()
    try:
        img = ax.imshow(np.zeros((2, 2)), cmap="magma", alpha=0.7)
        empty = GradientFillBetween(images=[], clip_paths=[])
        filled = GradientFillBetween(images=[img], clip_paths=[])

        assert "skybornplot.GradientFillBetween" in repr(empty)
        assert "images=0" in repr(empty)
        assert "AxesImage" not in repr(filled)
        assert "images=1" in repr(filled)
        assert "magma" in repr(filled)

        html_out = filled._repr_html_()
        assert "sbp-card" in html_out
        assert "magma" in html_out
    finally:
        plt.close(fig)


def test_repr_html_contrast_tokens_and_scroll_wrapper() -> None:
    from skybornplot._repr import render_html_card

    html_out = render_html_card(
        "skybornplot.SplitVerticalAxes",
        badges=["panels=2"],
        fields=[("share_x", True)],
        table=("Panels (2)", ("panel", "ylim", "yscale"), [[0, (0.0, 10.0), "linear"]], 1),
    )
    assert "color-scheme: light dark;" in html_out
    assert "rgba(128, 128, 128, 0.9)" not in html_out
    assert "rgba(128, 128, 128, 0.85)" not in html_out
    assert "light-dark(#525252, #b8b8b8)" in html_out
    assert "@media (prefers-color-scheme: dark)" in html_out
    assert ".sbp-table-wrap:focus-visible" in html_out
    assert (
        "<div class='sbp-table-wrap' tabindex='0' role='region' aria-label='Panels (2)'>"
        "<table class='sbp-table'><thead><tr>"
        "<th scope='col'>panel</th><th scope='col'>ylim</th><th scope='col'>yscale</th>"
        "</tr></thead>"
    ) in html_out
