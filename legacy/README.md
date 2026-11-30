# Legacy C99 / Meson Reference Archive (`legacy/`)

This directory preserves a read-only archival copy of the original `skyborn-plot` `0.1.0` C99 extension modules, Meson build definitions, and `setup.py` build script (with full git history preserved at tag `v0.1.0`).

It is excluded from Pure-Rust binary wheels and source distributions via `[tool.maturin] exclude` in `pyproject.toml`.

## Archived Modules to Pure-Rust Crate Mapping

| Legacy Archive Path (`legacy/`) | Pure-Rust Module (`rust/skybornplot-core/src/`) | Python Shim (`src/skybornplot/`) |
| :--- | :--- | :--- |
| `_core/contour_arrows_core.c`, `_core/meson.build` | `contour_arrows.rs` | `_core/contour_arrows_core.py` |
| `contour_core/_contour_core.c`, `contour_core/meson.build` | `contour.rs` | `contour_core/_contour_core.py` |
| `nclcurly_core/_ncl_curly_core.c`, `nclcurly_core/meson.build` | `ncl_curly/` | `nclcurly_core/_ncl_curly_core.py` |
| `setup.py` | Workspace `Cargo.toml` + `rust/skybornplot-py` | `pyproject.toml` (`maturin`) |
