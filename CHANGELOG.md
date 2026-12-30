# Changelog

All notable changes to `skyborn-plot` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.4.1] - 2026-12-30

### Added
- **Shared CF-aware coordinate resolver & `xarray` input parity**: added `_shared/coords.py` to unify `xarray.DataArray` and `xarray.Dataset` coordinate discovery, `isel` slicing, singleton squeezing, curvilinear auxiliary coordinate lookup, and automatic `(y, x)` transposition across `contour`, `lic_plot`, `raster_pcolormesh`, `geo_raster`, `scatter`, `streamline`, and `curly_vector`.
- **`plt.quiverkey` kwargs & coordinate transforms on `curly_vector_key`**: added `x`, `y`, `coordinates` (`"axes"`, `"figure"`, `"data"`, `"inches"`), `labelpos`, `labelsep`, `color`, `labelcolor`, `fontproperties`, `angle`, `zorder`, `transform`, `clip_on`, and arrow style keyword forwarding to `curly_vector_key` and `CurlyVectorKey`.
- **Shared `GeoAxes` missing-`transform` guardrail**: emits a clear `UserWarning` when degree-like coordinates are supplied to a projected Cartopy `GeoAxes` without an explicit `transform=` argument.
- **`ScalarMappable` method forwarding on vector & streamline plot sets**: `CurlyVectorPlotSet` and `StreamlinePlotSet` now forward `cmap`, `norm`, `colorbar`, `callbacks`, `get_array`/`set_array`, `get_cmap`/`set_cmap`, `get_clim`/`set_clim`, `get_norm`/`set_norm`, `to_rgba`, `autoscale`, `autoscale_None`, and `changed` directly to their underlying mappable.
- **Unified plain-text & escaped HTML inspection views**: added `_repr.py` providing structured `__repr__` text cards and theme-aware, HTML-escaped `_repr_html_` cards for Jupyter notebooks across plot containers and `SplitVerticalAxes`.
- **Pure-NumPy shadow blur fallback & optional dependency helper**: `shadow_contourf` now falls back to a separable 2D NumPy Gaussian blur when `scipy` is not installed, paired with a shared `_shared/optional.py` lazy-import helper for actionable install hints.
- **PEP 561 static typing & snake_case `create_figure`**: added typed `@overload` call signatures, explicit `TypedDict` keyword options, Mypy validation across `src/skybornplot` and `tools`, and `create_figure` alongside the deprecated `createFigure` alias.

### Changed
- **Workspace hygiene, CI & supply-chain hardening**: removed the obsolete C `legacy/` directory and dead Python helpers, pinned CI actions/containers/linters, enabled SLSA build provenance attestations in `build-wheels.yml`, consolidated macOS verification, and updated README SVG diagrams for theme-aware WCAG AA contrast.

### Performance
- **Spatial-hash acceleration in `ncl_stream` & `contour_arrows`**: added flat spatial-hash indexing for pending streamline points (`ncl_stream::trace`) and cyclic contour stitching/orientation probes (`common::spatial_hash` and `contour_arrows`), avoiding quadratic scans on dense grids.

## [0.4.0] - 2026-12-27

### Added
- **Pure-Rust parallel LIC & comet-tail streamlines**: added `lic_plot` and `LicPlotSet` for parallel Line Integral Convolution texture synthesis, scalar blending, and live re-blending on colormap/limit/alpha updates.
- **Pure-Rust inverse screen-space projected rasterizers**: added `geo_raster`, `raster_pcolormesh`, `reduced_gg_plot`, `healpix_plot`, and `ProjectedRasterPlotSet` for rectilinear, ECMWF reduced/octahedral Gaussian, and ring/nested HEALPix grids.
- **Pure-Rust force-directed label repulsion**: added `repel_labels` and `RepelLabelSet` operating in display pixel space across Cartesian, log/symlog, polar, and Cartopy `GeoAxes` plots with leader lines and dynamic redraw support.
- **Split-scale vertical profile axes helper**: added `split_vertical_axes` and `SplitVerticalAxes` supporting independent linear/log vertical segments, deduplicated seam tick labels, shared scalar color mapping, and `lic_plot` integration.

### Fixed
- **Post-release raster, LIC, Rust/PyO3 & validator fixes**: fixed per-axis Cartesian auto-limit initialization, non-linear symlog/logit pixel coordinates, 1D/2D shape checks in `raster_py.rs` and `_plot_rs.pyi`, viewport bound validation in `ncl_curly`, open-wrap indexing in `ncl_stream`, comet-tail arrowhead alpha preservation, and boolean input guards in `scatter` and `contour_arrows`.

## [0.3.0] - 2026-12-26

### Added
- **NCL-faithful streamlines**: added `streamline` and `StreamlinePlotSet` backed by Pure-Rust `ncl_stream` with native non-uniform 1D pressure cross-sections (`ncl_preset="profile"`, `map_direction=False`), 16-point Bessel interpolation, `cyclic=True` wrapping, Cartopy CRS support, and `"->"` / `"-|>"` / `"swept"` arrowheads.
- **ERA5 showcase galleries**: updated `README.md` with real ERA5 horizontal and meridional overturning streamline and plotting-suite galleries.

### Fixed
- **Streamline, curly-vector, Cartopy & PyO3 correctness fixes**: resolved trajectory seeding, terrain-mask boundary handling, nonlinear axes geometry baking, and PyO3 buffer validation bugs, and aligned CI, wheel builds, security auditing, and Clippy lints.

[Unreleased]: https://github.com/skyborn-org/skyborn-plot/compare/v0.4.1...HEAD
[0.4.1]: https://github.com/skyborn-org/skyborn-plot/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/skyborn-org/skyborn-plot/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/skyborn-org/skyborn-plot/compare/v0.2.7...v0.3.0
