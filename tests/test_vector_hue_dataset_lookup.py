"""Tests for hue and Dataset variable lookup in curly_vector, streamline, and lic_plot."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
import xarray as xr

import skybornplot as splt


def _build_vector_dataset(
    *,
    with_time: bool = False,
    transposed_style: bool = False,
    descending: bool = False,
) -> xr.Dataset:
    lon = np.linspace(0.0, 20.0, 12)
    lat = np.linspace(-10.0, 10.0, 9)
    if descending:
        lon = lon[::-1].copy()
        lat = lat[::-1].copy()

    llon, llat = np.meshgrid(lon, lat)
    u2d = 2.0 + 0.1 * llon - 0.05 * llat
    v2d = 1.0 - 0.05 * llon + 0.1 * llat
    speed2d = np.hypot(u2d, v2d)
    lw2d = 0.8 + 0.25 * speed2d

    if with_time:
        u_arr = np.stack([u2d, u2d * 1.5], axis=0)
        v_arr = np.stack([v2d, v2d * 0.5], axis=0)
        speed_arr = np.stack([speed2d, speed2d * 2.0], axis=0)
        lw_arr = np.stack([lw2d, lw2d * 1.2], axis=0)
        if transposed_style:
            speed_data = (["time", "lon", "lat"], np.transpose(speed_arr, (0, 2, 1)))
            lw_data = (["time", "lon", "lat"], np.transpose(lw_arr, (0, 2, 1)))
        else:
            speed_data = (["time", "lat", "lon"], speed_arr)
            lw_data = (["time", "lat", "lon"], lw_arr)
        return xr.Dataset(
            {
                "u": (["time", "lat", "lon"], u_arr),
                "v": (["time", "lat", "lon"], v_arr),
                "speed": speed_data,
                "lw": lw_data,
                "red": (["time", "lat", "lon"], speed_arr * 3.0),
                "magnitude": (["time", "lat", "lon"], np.full_like(speed_arr, 42.0)),
            },
            coords={"time": [0, 1], "lat": lat, "lon": lon},
        )

    if transposed_style:
        speed_data = (["lon", "lat"], speed2d.T)
        lw_data = (["lon", "lat"], lw2d.T)
    else:
        speed_data = (["lat", "lon"], speed2d)
        lw_data = (["lat", "lon"], lw2d)
    return xr.Dataset(
        {
            "u": (["lat", "lon"], u2d),
            "v": (["lat", "lon"], v2d),
            "speed": speed_data,
            "lw": lw_data,
            ("wind", "speed"): speed_data,
            ("wind", "lw"): lw_data,
            "red": (["lat", "lon"], speed2d * 3.0),
            "magnitude": (["lat", "lon"], np.full_like(speed2d, 42.0)),
        },
        coords={"lat": lat, "lon": lon},
    )


@pytest.mark.parametrize(
    ("with_time", "transposed_style", "descending"),
    [
        (False, False, False),
        (True, False, False),
        (True, True, True),
    ],
)
def test_curly_vector_hue_matches_explicit_dataarray_color(
    with_time: bool, transposed_style: bool, descending: bool
) -> None:
    ds = _build_vector_dataset(
        with_time=with_time,
        transposed_style=transposed_style,
        descending=descending,
    )
    isel = {"time": 1} if with_time else None

    fig1, ax1 = plt.subplots(figsize=(5, 4), dpi=80)
    fig2, ax2 = plt.subplots(figsize=(5, 4), dpi=80)
    try:
        res_hue = splt.curly_vector(
            ds,
            u="u",
            v="v",
            hue="speed",
            cmap="viridis",
            isel=isel,
            ax=ax1,
        )
        res_ref = splt.curly_vector(
            ds,
            u="u",
            v="v",
            color=ds["speed"],
            cmap="viridis",
            isel=isel,
            ax=ax2,
        )
        assert res_hue.lines.get_array() is not None
        assert res_ref.lines.get_array() is not None
        np.testing.assert_allclose(
            np.asarray(res_hue.lines.get_array()),
            np.asarray(res_ref.lines.get_array()),
        )
    finally:
        plt.close(fig1)
        plt.close(fig2)


@pytest.mark.parametrize(
    ("with_time", "transposed_style", "descending"),
    [
        (False, False, False),
        (True, False, False),
        (True, True, True),
    ],
)
def test_streamline_hue_matches_explicit_dataarray_color(
    with_time: bool, transposed_style: bool, descending: bool
) -> None:
    ds = _build_vector_dataset(
        with_time=with_time,
        transposed_style=transposed_style,
        descending=descending,
    )
    isel = {"time": 1} if with_time else None

    fig1, ax1 = plt.subplots(figsize=(5, 4), dpi=80)
    fig2, ax2 = plt.subplots(figsize=(5, 4), dpi=80)
    try:
        res_hue = splt.streamline(
            ds,
            u="u",
            v="v",
            hue="speed",
            cmap="plasma",
            isel=isel,
            ax=ax1,
        )
        res_ref = splt.streamline(
            ds,
            u="u",
            v="v",
            color=ds["speed"],
            cmap="plasma",
            isel=isel,
            ax=ax2,
        )
        assert res_hue.lines.get_array() is not None
        assert res_ref.lines.get_array() is not None
        np.testing.assert_allclose(
            np.asarray(res_hue.lines.get_array()),
            np.asarray(res_ref.lines.get_array()),
        )
    finally:
        plt.close(fig1)
        plt.close(fig2)


@pytest.mark.parametrize("func_name", ["curly_vector", "streamline"])
def test_dataset_color_and_linewidth_variable_name_lookup(func_name: str) -> None:
    plot_fn = getattr(splt, func_name)
    ds = _build_vector_dataset(transposed_style=True, descending=True)

    fig1, ax1 = plt.subplots(figsize=(5, 4), dpi=80)
    fig2, ax2 = plt.subplots(figsize=(5, 4), dpi=80)
    fig3, ax3 = plt.subplots(figsize=(5, 4), dpi=80)
    try:
        res_str = plot_fn(ds, u="u", v="v", color="speed", linewidth="lw", cmap="viridis", ax=ax1)
        res_ref = plot_fn(ds, u="u", v="v", color=ds["speed"], linewidth=ds["lw"], cmap="viridis", ax=ax2)
        res_alias = plot_fn(
            ds,
            u="u",
            v="v",
            c=("wind", "speed"),
            linewidths=("wind", "lw"),
            cmap="viridis",
            ax=ax3,
        )

        np.testing.assert_allclose(
            np.asarray(res_str.lines.get_array()),
            np.asarray(res_ref.lines.get_array()),
        )
        np.testing.assert_allclose(
            np.asarray(res_str.lines.get_linewidths()),
            np.asarray(res_ref.lines.get_linewidths()),
        )
        np.testing.assert_allclose(
            np.asarray(res_alias.lines.get_array()),
            np.asarray(res_ref.lines.get_array()),
        )
        np.testing.assert_allclose(
            np.asarray(res_alias.lines.get_linewidths()),
            np.asarray(res_ref.lines.get_linewidths()),
        )
    finally:
        plt.close(fig1)
        plt.close(fig2)
        plt.close(fig3)


def test_literal_color_and_streamline_magnitude_sentinel_precedence() -> None:
    ds = _build_vector_dataset()

    fig1, ax1 = plt.subplots(figsize=(5, 4), dpi=80)
    fig2, ax2 = plt.subplots(figsize=(5, 4), dpi=80)
    fig3, ax3 = plt.subplots(figsize=(5, 4), dpi=80)
    fig4, ax4 = plt.subplots(figsize=(5, 4), dpi=80)
    try:
        # color="red" stays a literal color even though ds contains a variable named "red"
        res_lit = splt.curly_vector(ds, u="u", v="v", color="red", ax=ax1)
        assert res_lit.color == "red"
        assert res_lit.lines.get_array() is None

        # hue="red" explicitly selects ds["red"]
        res_hue_red = splt.curly_vector(ds, u="u", v="v", hue="red", cmap="viridis", ax=ax2)
        assert res_hue_red.lines.get_array() is not None
        assert float(np.nanmax(res_hue_red.lines.get_array())) > 5.0

        # streamline color="magnitude" keeps sentinel behavior even when ds has "magnitude"=42
        res_mag_sentinel = splt.streamline(ds, u="u", v="v", color="magnitude", cmap="viridis", ax=ax3)
        mag_vals = np.asarray(res_mag_sentinel.lines.get_array())
        assert mag_vals.size > 0
        assert float(np.nanmax(mag_vals)) < 20.0

        # streamline hue="magnitude" selects ds["magnitude"] (=42)
        res_mag_var = splt.streamline(ds, u="u", v="v", hue="magnitude", cmap="viridis", ax=ax4)
        var_vals = np.asarray(res_mag_var.lines.get_array())
        assert var_vals.size > 0
        np.testing.assert_allclose(var_vals, 42.0)
    finally:
        plt.close(fig1)
        plt.close(fig2)
        plt.close(fig3)
        plt.close(fig4)


@pytest.mark.parametrize("func_name", ["curly_vector", "streamline"])
def test_hue_validation_and_error_handling(func_name: str) -> None:
    plot_fn = getattr(splt, func_name)
    ds = _build_vector_dataset()

    fig, ax = plt.subplots(figsize=(5, 4), dpi=80)
    try:
        # Conflicting hue + color / c
        with pytest.raises(ValueError, match="hue"):
            plot_fn(ds, u="u", v="v", hue="speed", color="red", ax=ax)
        with pytest.raises(ValueError, match="hue"):
            plot_fn(ds, u="u", v="v", hue="speed", c="red", ax=ax)

        # Missing variable in hue or linewidth
        with pytest.raises(KeyError, match="missing_var"):
            plot_fn(ds, u="u", v="v", hue="missing_var", ax=ax)
        with pytest.raises(KeyError, match="missing_lw"):
            plot_fn(ds, u="u", v="v", linewidth="missing_lw", ax=ax)

        # Non-Dataset calls reject hue with ValueError
        x = ds["lon"].values
        y = ds["lat"].values
        u = ds["u"].values
        v = ds["v"].values
        with pytest.raises(ValueError, match="Dataset"):
            plot_fn(ax, x, y, u, v, hue="speed")
        with pytest.raises(ValueError, match="Dataset"):
            plot_fn(ds["u"], ds["v"], hue="speed", ax=ax)
    finally:
        plt.close(fig)


def test_lic_plot_reuses_dataset_style_field_lookup() -> None:
    ds = _build_vector_dataset(transposed_style=True, descending=True)
    fig, ax = plt.subplots(figsize=(4, 3), dpi=80)
    try:
        res_name = splt.lic_plot(ds, u="u", v="v", scalar="speed", ax=ax, resolution=(32, 24), dynamic=False)
        assert res_name.scalar_field is not None
        assert res_name.scalar_field.shape == (24, 32)

        with pytest.raises(KeyError, match="missing_scalar"):
            splt.lic_plot(
                ds, u="u", v="v", scalar="missing_scalar", ax=ax, resolution=(32, 24), dynamic=False
            )
    finally:
        plt.close(fig)
