# skyborn-plot Agent & Developer Guide (`AGENTS.md`)

**skyborn-plot** (`skybornplot`) provides NCL-style atmospheric and climate streamline, curly-vector, directional-contour, stippling, and multi-panel layout visualization for Matplotlib & Cartopy, backed by a Pure-Rust 2-crate workspace (`rust/skybornplot-core`, `rust/skybornplot-py`) compiled into `skybornplot._plot_rs`.

## 1. Core Engineering Invariants

1. **Zero C/Fortran runtime linkage**: `skybornplot._plot_rs` must never link against `libgfortran`, `libopenblas`, `libgomp`, `libomp`, `libcairo`, `libpng`, `libfreetype`, `libgeos`, `libproj`, `libeccodes`, `libnetcdf`, or `libhdf5`.
2. **Single-source versioning**: `[workspace.package].version` in `Cargo.toml` is the single source of truth; `rust/*/Cargo.toml` inherit `version.workspace = true` and `pyproject.toml` keeps `dynamic = ["version"]`.
3. **PEP 562 lazy startup boundary**: `src/skybornplot/__init__.py` must not eagerly import `numpy` or `matplotlib`; optional dependencies (`xarray`, `cartopy`, `scipy`) must remain lazy behind function-scoped imports (enforced by `tools/check_ci_guardrails.py`).
4. **Packaging & zero bytecode clutter**:
   - Release wheels must stay `<= 4.0 MiB` (`4,194,304` bytes) and ship `skybornplot/py.typed` and `skybornplot/_plot_rs.pyi`.
   - Always run Python with `PYTHONDONTWRITEBYTECODE=1` and `python3 -B`, and never leave `__pycache__`, `.pyc`, `.mypy_cache`, `.ruff_cache`, `.pytest_cache`, or `target/` artifacts in the workspace.
5. **Safety & lint hygiene**: Never add `#[allow(dead_code)]` or bare `#[allow(clippy::...)]` for safety lints (use `#[expect(clippy::..., reason = "...")]` or fix the site), never call raw `py.detach(` outside `rust/skybornplot-py/src/lib.rs`, and never commit local paths or private hostnames.

## 2. Local Setup & Single-Gate Verification

`tools/fast_verify.py` is the single source of truth shared by `.pre-commit-config.yaml`, `.github/workflows/ci.yml` (`hygiene-check` and `rust-quality`), and local verification. Install the git hooks once per clone:

```bash
pre-commit install
pre-commit run --all-files
```

Before opening a pull request, run the canonical verification gates with bytecode disabled and no on-disk caches:

```bash
# 1. Diff-aware local verification (auto-selects Python/Rust checks from git diff)
PYTHONDONTWRITEBYTECODE=1 python3 -B tools/fast_verify.py

# 2. Full CI-parity hygiene gate (Ruff on src tests tools, Mypy 3.10 & 3.12 on tools,
#    actionlint, check_ci_guardrails.py --self-test, guardrails & CPD <= 1.5%)
PYTHONDONTWRITEBYTECODE=1 python3 -B tools/fast_verify.py --hygiene

# 3. Full CI-parity Rust quality gate (cargo fmt --all -- --check,
#    RUSTDOCFLAGS="-D warnings" cargo doc --workspace --exclude skybornplot-py --all-features --no-deps,
#    and Clippy Tier 1 & 2 across default, --all-features, and --no-default-features)
PYTHONDONTWRITEBYTECODE=1 python3 -B tools/fast_verify.py --rust-quality

# 4. Rust workspace tests & Python pytest suite (zero bytecode, no cacheprovider)
RUSTFLAGS="-D warnings" cargo test --profile fast-test --workspace --exclude skybornplot-py
PYTHONDONTWRITEBYTECODE=1 python3 -B -m pytest -o addopts= -p no:cacheprovider -q
```

On macOS, pass `--ramdisk` to `tools/fast_verify.py` or use `./tools/with_ramdisk.sh` to avoid SSD write amplification.
