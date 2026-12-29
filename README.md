<h1 align="center">skyborn-plot (<code>skybornplot</code>)</h1>

<p align="center">
  <strong>NCL-style atmospheric &amp; climate streamline, curly-vector, directional-contour, and stippling visualization for Matplotlib &amp; Cartopy, powered by Pure-Rust native kernels</strong>
</p>

<p align="center">
  <a href="https://pypi.org/project/skyborn-plot/"><img src="https://img.shields.io/pypi/v/skyborn-plot?style=flat-square" alt="PyPI version"/></a>
  <a href="https://pypi.org/project/skyborn-plot/"><img src="https://img.shields.io/pypi/pyversions/skyborn-plot?style=flat-square" alt="Python versions"/></a>
  <a href="https://github.com/skyborn-org/skyborn-plot/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/skyborn-org/skyborn-plot/ci.yml?branch=main&amp;style=flat-square&amp;label=CI" alt="CI"/></a>
  <a href="https://github.com/skyborn-org/skyborn-plot/actions/workflows/build-wheels.yml"><img src="https://img.shields.io/github/actions/workflow/status/skyborn-org/skyborn-plot/build-wheels.yml?branch=main&amp;style=flat-square&amp;label=wheels" alt="Build Wheels"/></a>
  <a href="https://skyborn.readthedocs.io/"><img src="https://img.shields.io/readthedocs/skyborn?style=flat-square&amp;label=docs" alt="Documentation"/></a>
  <img src="https://img.shields.io/badge/platforms-macOS%20%C2%B7%20Linux%20%C2%B7%20Windows-blue?style=flat-square" alt="Platforms"/>
  <a href="https://github.com/skyborn-org/skyborn-plot/blob/main/LICENSE"><img src="https://img.shields.io/github/license/skyborn-org/skyborn-plot?style=flat-square" alt="License"/></a>
</p>

<p align="center">
  <a href="#visual-gallery">Visual Gallery</a> &middot;
  <a href="#api-overview">API Overview</a> &middot;
  <a href="#quick-start">Quick Start</a> &middot;
  <a href="#pure-rust-architecture--cross-subplot-scaling">Architecture</a> &middot;
  <a href="#pure-rust-vs-legacy-c--python-benchmarks">Benchmarks</a> &middot;
  <a href="#installation">Installation</a> &middot;
  <a href="#skyborn-ecosystem">Ecosystem</a>
</p>

<p align="center">
  Part of the <a href="https://github.com/skyborn-org"><strong>Skyborn</strong> (<code>skyborn-org</code>)</a> ecosystem.
</p>

---

## Visual Gallery

### NCL-Style Streamlines on Projected Maps &amp; Non-Uniform Vertical Cross-Sections

<p align="center">
  <img src="https://raw.githubusercontent.com/skyborn-org/skyborn-plot/main/assets/showcase_streamline_gallery.png" alt="Real ERA5 850 hPa horizontal streamlines around the masked Tibetan Plateau and 85-95E meridional overturning streamlines" width="900"/>
</p>

*Real ERA5 January 2020 monthly mean rendered with `skybornplot.streamline`: **(a)** 850 hPa Asian flow deflecting cleanly around the native `NaN`-masked Tibetan Plateau (`p_sfc < 850 hPa`) with zero mask bleed; **(b)** 85–95°E meridional overturning cross-section (`1000–100 hPa`) traced natively on non-uniform pressure levels (`ncl_preset="profile"`, `map_direction=False`) without uniform regridding.*

### `skybornplot.streamline` vs. Matplotlib `ax.streamplot`

| Capability | `skybornplot.streamline` | Matplotlib `ax.streamplot` |
| --- | --- | --- |
| Non-uniform 1D axes (pressure / sigma / depth) | Native tracing on arbitrary monotonic 1D axes (ascending or descending), zero resampling | Requires strictly equally spaced `(x, y)` grids |
| Missing data &amp; terrain masking (`NaN`) | Stops cleanly at valid-cell boundaries with zero vertex bleed into masked terrain | Coarse occupancy grid can bleed or truncate unevenly near masks |
| Vertical `(lat, p)` cross-sections | Built-in `ncl_preset="profile"` (`map_direction=False`) preserving overturning angles | Distorts tangent angles across aspect-ratio / inverted pressure axes |
| Map projections &amp; cyclic longitude | Native Cartopy CRS support, `1/cos(lat)` scaling, and `cyclic=True` wrapping | No built-in cyclic wrap or display-Jacobian projection tracing |
| Interpolation &amp; spacing | 16-point Bessel (with bilinear fallback) and resolution-independent NCL viewport spacing | Bilinear grid-index integration |
| Arrowheads &amp; dynamic redraw | Open `"->"`, filled `"-|>"`, and `"swept"` heads; automatic recompute on zoom / resize | Static `FancyArrowPatch` per segment |
| Native acceleration | Pure-Rust `ncl_stream` kernel (`_plot_rs`), zero-copy buffers, GIL release | Pure Python integration loop |

### Full Plotting Suite on Real ERA5 Atmospheric Fields

<p align="center">
  <img src="https://raw.githubusercontent.com/skyborn-org/skyborn-plot/main/assets/showcase_suite_gallery.png" alt="2x2 real ERA5 gallery showing curly_vector, arrow_contour, hex-pattern scatter with shadow_contourf, and gradient_fill_between" width="900"/>
</p>

*Real ERA5 January 2020 fields showcasing **(a)** `curly_vector` + `curly_vector_key` with display-calibrated `ref_length_px`, **(b)** `arrow_contour` + `arrow_contour_clabel` on zonal-mean Hadley mass streamfunction (`1000–1 hPa`), **(c)** isotropic `scatter(..., placement="pattern", pattern="hex")` stippling (zero polar clumping on Robinson projection) with `shadow_contourf` jet overlay, and **(d)** `gradient_fill_between` on the 200 hPa zonal-mean jet.*

---

## Why `skyborn-plot`?

- **Pure-Rust `_plot_rs` Core**: Unified PyO3 native extension (`rust/skybornplot-core` + `rust/skybornplot-py`) covering `ncl_stream`, `ncl_curly`, `contour_arrows`, and `scatter` spatial hashing, backed by `rayon` multithreading with zero C, Cython, or Fortran runtime dependencies.
- **Zero-Copy C-Order Buffers &amp; GIL Release**: Borrows contiguous `float64`/`bool` slices directly across the PyO3 boundary and automatically releases the Python GIL (`py.detach`) for workloads with `>= 2,048` elements.
- **Cross-Subplot `ref_length_px` &amp; `plt.quiver` Compatibility**: Calibrate curved vector glyph lengths in absolute display pixels across panels of different widths or aspect ratios, with automatic `CurlyVectorKey` synchronization and `plt.quiver`-style aliases (`ax=`, `c=`, `linewidths=`, `facecolors=`, `edgecolors=`, `pivot=`, `vmin`/`vmax`).
- **Swept &amp; Straight Contour Arrowheads**: `O(log N)` cumulative arc-length `PathProfile` queries, local straightness scoring, and automatic label-avoiding placement via `arrow_contour` and `arrow_contour_clabel`.
- **Broad Platform &amp; Python Support**: **Python 3.10+** and NumPy, with prebuilt wheels for Linux (`manylinux2014_x86_64` &amp; `manylinux2014_aarch64`), macOS (`arm64` &amp; `x86_64`), and Windows (`win_amd64`).

---

## API Overview

| Public Export | Category | Summary |
| --- | --- | --- |
| `streamline` | Streamlines | NCL-faithful streamlines on regular, non-uniform (`ncl_preset="profile"`), curvilinear, and Cartopy grids with Bessel interpolation and `"->"` / `"-|>"` / `"swept"` heads |
| `StreamlinePlotSet` | Streamlines | Artist container returned by `streamline` (`.lines`, `.arrows`, `.zero_field_text`, `.remove()`) |
| `curly_vector` | Vectors | Adaptive NCL-style curved vector glyphs with `ref_length_px`, `plt.quiver` aliases, and `xarray.Dataset` support |
| `curly_vector_key` | Vectors | Reference-vector key artist synchronized with `curly_vector` scaling |
| `arrow_contour` | Contours | Directional contour lines with `"swept"`, `"line"`, or `"filled"` arrowheads aligned to circulation sense |
| `arrow_contour_clabel` | Contours | `Axes.clabel` wrapper that routes contour labels away from `arrow_contour` arrowheads |
| `shadow_contourf` | Contours | Filled or hatched contour overlays with configurable drop-shadow blur and offset (`"standard"`, `"fast"`, `"auto"` backends) |
| `scatter` | Stippling | Isotropic display-space-thinned stippling (`placement="pattern"` with `"hex"`, `"ncl"`, `"poisson"` / `"blue_noise"`, `thin_method="hexbin"`, and `priority=` station thinning) |
| `gradient_fill_between` | Profiles | Smooth clipped relative-gradient fill between two curves (numeric or datetime x-axes) |
| `GradientFillBetween` | Profiles | Artist container returned by `gradient_fill_between` (`.images`, `.clip_paths`, `.remove()`) |
| `createFigure` | Layout | Convenience figure factory for publication multi-panel grids |
| `add_equal_axes` | Layout | Attach a companion axes (e.g., colorbar) matching the exact height or width of one or more axes |
| `add_centered_axes` | Layout | Attach an axes centered across the combined outer span of two axes |
| `split_vertical_axes` | Layout | Stack vertical profile segments with independent linear/log scales, common plot helpers and a full-height colorbar |
| `SplitVerticalAxes` | Layout | Container with `.upper`, `.lower`, `.axes`, `.plot_both()` and shared plotting helpers |

---

## Quick Start

### 1. NCL Streamlines on Maps &amp; Vertical Pressure Cross-Sections

```python
import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import skybornplot as splt

# Horizontal map with Cartopy projection and native NaN terrain masking
fig = plt.figure(figsize=(10, 4))
ax_map = fig.add_subplot(1, 2, 1, projection=ccrs.PlateCarree())
ax_map.coastlines()
splt.streamline(
    ax_map,
    lon,
    lat,
    u850,
    v850,
    transform=ccrs.PlateCarree(),
    density=1.5,
    arrowstyle="->",
)

# Vertical (lat, pressure) cross-section traced natively on non-uniform pressure levels
ax_prof = fig.add_subplot(1, 2, 2)
ax_prof.set_ylim(1000.0, 100.0)
splt.streamline(
    ax_prof,
    lat,
    pressure_hpa,
    v_meridional,
    neg_omega_scaled,
    ncl_preset="profile",
    density=1.4,
)
```

### 2. Cross-Subplot `curly_vector` with `ref_length_px` &amp; `curly_vector_key`

```python
import matplotlib.pyplot as plt
import skybornplot as splt

fig, (ax_wide, ax_narrow) = plt.subplots(
    1, 2, figsize=(10, 4), gridspec_kw={"width_ratios": [2, 1]}
)

# Identical physical wind speed renders at the exact same 24 px length in both panels
shared = dict(
    density=1.1,
    arrowstyle="->",
    ref_magnitude=10.0,
    ref_length_px=24.0,
    cmap="viridis",
)

cv_wide = splt.curly_vector(ax_wide, lon_g, lat_g, u_g, v_g, c=speed_g, **shared)
splt.curly_vector_key(ax_wide, cv_wide, U=10.0, label="10 m s⁻¹")

cv_narrow = splt.curly_vector(ax_narrow, lon_r, lat_r, u_r, v_r, c=speed_r, **shared)
splt.curly_vector_key(ax_narrow, cv_narrow, U=10.0, label="10 m s⁻¹")
```

### 3. Directional Contours &amp; Isotropic Display-Space Stippling

```python
import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import skybornplot as splt

# Hadley-cell streamfunction with swept directional arrowheads and label avoidance
fig, ax = plt.subplots()
ax.set_ylim(1000.0, 1.0)
cs = splt.arrow_contour(
    ax,
    lat,
    pressure_hpa,
    psi,
    levels=[4, 8, 12, 16],
    positive_direction="clockwise",
    arrow_style="swept",
)
splt.arrow_contour_clabel(cs, fmt="%g")

# Isotropic hexagonal stippling with zero polar clumping on a projected map
fig, ax_map = plt.subplots(subplot_kw={"projection": ccrs.Robinson()})
ax_map.coastlines()
splt.scatter(
    ax_map,
    lon,
    lat,
    where=significant_mask,
    placement="pattern",
    pattern="hex",
    transform=ccrs.PlateCarree(),
)
```

### 4. Split-Scale Vertical Profiles

Use a split layout when a single y scale hides important structure in one
layer. The following synthetic pressure profile gives the troposphere 65%
of the panel height and uses a logarithmic stratosphere.

```python
import matplotlib.pyplot as plt
import numpy as np
import skybornplot as splt

lat = np.linspace(-90, 90, 61)
pressure = np.geomspace(10, 1000, 81)
temperature = 280 - 25 * np.log10(1000 / pressure[:, None]) - 20 * np.sin(
    np.deg2rad(lat)
)**2

fig = plt.figure(figsize=(7, 6))
fig.subplots_adjust(left=0.21, right=0.79)  # Reserve room for labels and colorbar.
profile = splt.split_vertical_axes(fig, upper_scale="log")
profile.contourf(lat, pressure, temperature, levels=15, cmap="viridis")
profile.set_xlabel("Latitude (degrees)")
fig.supylabel("Pressure (hPa)")
profile.colorbar(label="Temperature (K)")
plt.show()
```

The plotting helpers draw the same data on each segment and share their scalar
color mapping. Use `profile.plot_both(fn, ...)` for additional plotting
functions accepting an axes as their first argument. The results and
`profile.axes` are ordered visually from top to bottom. Limits and height
ratios are specified from bottom to top. For depth (metres), set
`split_level=200, lower_lim=(5000, 200), upper_lim=(200, 0)`.
For more than two panels, pass `levels=(1000, 200, 100, 10)`,
`height_ratios=(0.5, 0.2, 0.3)` and
`scales=("linear", "linear", "log")`. A Figure, SubFigure or GridSpec
slot can own the stack. Use the default figure layout for a gap-free stack;
constrained layout may reserve additional padding.

---

## Pure-Rust Architecture &amp; Cross-Subplot Scaling

### 1. Streamline, Curly-Vector &amp; Contour Kernel Pipeline

<p align="center"><img src="https://raw.githubusercontent.com/skyborn-org/skyborn-plot/main/assets/skyborn_plot_pipeline.svg" alt="Pure-Rust Streamline, Curly-Vector and Contour Kernel Architecture" width="880"/></p>

`streamline` (`ncl_stream::trace_ncl_streamlines`) and `curly_vector` (`ncl_curly::trace_ncl_glyphs_batch`) normalize regular, non-uniform (`ncl_preset="profile"`), curvilinear, and Cartopy-projected grids into display-space coordinates, apply `O(1)` spatial-hash thinning (`thin_display_candidates`) and NCL crossover/stagnation checks in Rust, integrate trajectories with Bessel or bilinear interpolation across `rayon` threads, and emit batched Matplotlib `LineCollection` (closed-apex open `"->"` heads) and `PolyCollection` (`"-|>"` / `"swept"` filled heads) artists. Display-thinned `scatter` stippling and `arrow_contour` / `arrow_contour_clabel` reuse the same Pure-Rust spatial-hashing and `PathProfile` kernels.

### 2. Cross-Subplot `ref_length_px` &amp; `plt.quiver`-Compatible Key Scaling

<p align="center"><img src="https://raw.githubusercontent.com/skyborn-org/skyborn-plot/main/assets/skyborn_plot_ref_length_px.svg" alt="ref_length_px Cross-Subplot and plt.quiver-Compatible Key Scaling" width="880"/></p>

---

## Pure-Rust vs. Legacy C / Python Benchmarks

<p align="center"><img src="https://raw.githubusercontent.com/skyborn-org/skyborn-plot/main/assets/skyborn_plot_benchmark.svg" alt="skyborn-plot Pure-Rust vs. Legacy Benchmarks" width="880"/></p>

*Measured on Apple Silicon (`Apple M5`, `arm64`, 10 CPU, 32 GB RAM) comparing Pure-Rust `_plot_rs` against legacy C/Python kernels and full Matplotlib `Agg` rendering (`24.80×` contour arrows, `5.92×` 400-glyph Rust batch vs. Python loop, `2.63×` candidate thinning, and `1.46×` end-to-end `curly_vector` Agg draw).*

---

## Installation

```bash
pip install skyborn-plot
```

Optional geospatial &amp; `xarray` support:

```bash
pip install "skyborn-plot[geo]"
```

Or install the full Skyborn suite:

```bash
pip install skyborn
```

### Verifying Release Artifacts

Official release wheels and `SHA256SUMS.txt` published by [`.github/workflows/build-wheels.yml`](.github/workflows/build-wheels.yml) include SLSA build provenance attestations. You can verify any downloaded wheel or checksum file using the [GitHub CLI](https://cli.github.com/):

```bash
gh attestation verify <wheel-file>.whl --repo skyborn-org/skyborn-plot
gh attestation verify SHA256SUMS.txt --repo skyborn-org/skyborn-plot
```

To also verify local checksums against the attested `SHA256SUMS.txt`:

```bash
sha256sum -c SHA256SUMS.txt --ignore-missing
```

---

## Skyborn Ecosystem

`skyborn-plot` is the standalone visualization engine of the [Skyborn (`skyborn-org`)](https://github.com/skyborn-org) climate and atmospheric science ecosystem. When using the umbrella `skyborn` package, `skyborn.plot` seamlessly re-exports the entire `skybornplot` public API.

---

## License

BSD 3-Clause License. See [LICENSE](LICENSE).
