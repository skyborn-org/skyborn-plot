<h1 align="center">skyborn-plot (<code>skybornplot</code>)</h1>

<p align="center">
  <strong>NCL-style atmospheric &amp; climate vector, contour, and stippling visualization for Matplotlib &amp; Cartopy, powered by Pure-Rust native kernels</strong>
</p>

<p align="center">
  Part of the <a href="https://github.com/skyborn-org"><strong>Skyborn</strong> (<code>skyborn-org</code>)</a> ecosystem.
</p>

---

## Why `skyborn-plot`?

- **Pure-Rust `_plot_rs` Core (v0.2.0)**: Unified PyO3 native extension (`rust/skybornplot-core` + `rust/skybornplot-py`) backed by `rayon` multithreading, with zero C, Cython, or Fortran runtime dependencies.
- **Zero-Copy C-Order Buffers &amp; GIL Release**: Borrows contiguous `float64`/`bool` slices directly across the PyO3 boundary and automatically releases the Python GIL (`py.detach`) for workloads with `>= 2,048` elements.
- **Cross-Subplot `ref_length_px` &amp; `plt.quiver` Compatibility**: Calibrate vector glyph lengths in absolute display pixels across panels of different widths or aspect ratios, with automatic `CurlyVectorKey` synchronization and `plt.quiver`-style aliases (`ax=`, `c=`, `linewidths=`, `facecolors=`, `edgecolors=`, `pivot=`, `vmin`/`vmax`).
- **Swept &amp; Straight Contour Arrowheads**: `O(log N)` cumulative arc-length `PathProfile` queries, local straightness scoring, and label-avoiding placement via `arrow_contour` and `arrow_contour_clabel`.
- **Broad Platform &amp; Python Support**: Python 3.9–3.15 (`cp39`–`cp315`) and NumPy 1.24–2.x, with prebuilt wheels for Linux (`manylinux2014_x86_64`), macOS (`arm64` &amp; `x86_64`), and Windows (`win_amd64`).

---

## Pure-Rust Architecture &amp; Cross-Subplot Scaling

### 1. Streamline Integration &amp; Contour Kernel Pipeline

<p align="center"><img src="assets/skyborn_plot_pipeline.svg" alt="Pure-Rust Curly-Vector and Contour Kernel Architecture" width="880"/></p>

`curly_vector` normalizes regular, non-uniform (`ncl_preset="profile"`), curvilinear, and Cartopy-projected grids into display-space coordinates, applies `O(1)` spatial-hash thinning (`thin_display_candidates`), integrates curved glyphs in parallel across `rayon` threads (`trace_ncl_glyphs_batch`), and builds batched Matplotlib `LineCollection` (closed-apex open `"->"` heads) and `PolyCollection` (`"-|>"` filled heads) artists. Display-thinned `scatter` stippling and `arrow_contour` / `arrow_contour_clabel` reuse the same Pure-Rust spatial-hashing and `PathProfile` kernels.

### 2. Cross-Subplot `ref_length_px` &amp; `plt.quiver`-Compatible Key Scaling

<p align="center"><img src="assets/skyborn_plot_ref_length_px.svg" alt="ref_length_px Cross-Subplot and plt.quiver-Compatible Key Scaling" width="880"/></p>

---

## Pure-Rust (`v0.2.0`) vs. Legacy C / Python (`v0.1.0`) Benchmarks

All benchmarks below were measured on Apple Silicon (`Apple M5`, `arm64`, 10 CPU, 32 GB RAM; `skyborn-plot==0.2.0` on Python 3.13.18 vs. `skyborn-plot==0.1.0` on Python 3.12.16; `numpy==2.5.5`, `matplotlib==3.11.2`).

<p align="center"><img src="assets/skyborn_plot_benchmark.svg" alt="skyborn-plot v0.2.0 Pure-Rust vs. v0.1.0 Legacy Benchmarks" width="880"/></p>

| Benchmark | `v0.2.0` Median | `v0.1.0` Median | Speedup | Numerical Parity |
| :--- | :---: | :---: | :---: | :--- |
| `contour.build_arrow_segments` (200 paths) | **0.0105 ms** | 0.2594 ms | **24.80×** | `0.0` max diff |
| `trace_ncl_glyphs_batch` (400 glyphs vs. Py loop) | **0.43 ms** | 2.57 ms | **5.92×** | `≤ 2.8e-14` px |
| `thin_display_candidates` (5,000 pts) | **0.61 ms** | 1.61 ms | **2.63×** | Exact index match |
| `curly_vector` Agg E2E (`73×144`) | **39.02 ms** | 56.99 ms | **1.46×** | Full Matplotlib render |
| `curly_vector` Agg E2E (`36×72`) | **42.53 ms** | 55.98 ms | **1.32×** | Full Matplotlib render |
| `curly_vector` Agg E2E (`181×360`) | **40.68 ms** | 52.17 ms | **1.28×** | Full Matplotlib render |
| `build_filled_arrow_polygons` (300 curves) | **0.0193 ms** | 0.0223 ms | **1.15×** | `≤ 3.4e-13` px |
| `sample_display_grid` (5,000 pts + J) | 0.055 ms | 0.046 ms | 0.83× *(sub-0.06 ms)* | `≤ 1.1e-13` px |
| `build_open_arrow_segments` (300 curves) | 0.021 ms | 0.013 ms | 0.61× *(sub-0.03 ms)* | `≤ 2.3e-13` px |
| `contour.build_swept_arrow_segments` (200 paths) | **0.0093 ms** | *(new in v0.2)* | — | p95 `0.0095 ms` |
| `ref_length_px` 2-panel Agg (`36×72`) | **66.84 ms** | *(new in v0.2)* | — | Exact `[24.0, 24.0] px` |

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

---

## Quick Start

### Cross-Subplot Comparison with `ref_length_px` &amp; `plt.quiver`-Style Key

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

### Contours, Stippling &amp; Layout Helpers

- `arrow_contour` &amp; `arrow_contour_clabel`: Streamline-aligned directional contour arrows with swept heads and automatic label avoidance.
- `shadow_contourf`: Shaded and hatched significance or terrain overlays.
- `scatter`: Display-space-thinned stippling that adapts to map projections and panel aspect ratios.
- `gradient_fill_between` / `GradientFillBetween`, `createFigure`, `add_equal_axes`, `add_centered_axes`.

Note: `skyborn.plot` in the `skyborn` package seamlessly re-exports `skybornplot`.

---

## License

BSD 3-Clause License. See [LICENSE](LICENSE).
