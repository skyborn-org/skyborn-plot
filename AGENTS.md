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
# 1. Diff-aware local static verification (auto-selects Python/Rust/tools/check_contrast.py checks from git diff without local pytest/SSD builds)
PYTHONDONTWRITEBYTECODE=1 python3 -B tools/fast_verify.py --skip-rust --no-pytest

# 2. Full CI-parity hygiene gate (direct ruff check & format --check --no-cache on src tests tools,
#    mypy --cache-dir=/dev/null on Python 3.10 & 3.12 for src/skybornplot & tools, actionlint,
#    tools/check_contrast.py, guardrails & CPD <= 1.5%)
PYTHONDONTWRITEBYTECODE=1 python3 -B tools/fast_verify.py --hygiene
ruff check --no-cache src tests tools
ruff format --check --no-cache src tests tools
ruff format --no-cache src tests tools  # auto-format Python files
mypy --config-file pyproject.toml --python-version 3.12 --no-incremental --cache-dir /dev/null src/skybornplot tools
PYTHONDONTWRITEBYTECODE=1 python3 -B tools/generate_themed_svgs.py  # regenerate/sync themed SVG assets before running tools/check_contrast.py

# 3. Rust quality & tests (use --ramdisk / ./tools/with_ramdisk.sh on macOS, or run on Linux/CI/compute-node)
PYTHONDONTWRITEBYTECODE=1 python3 -B tools/fast_verify.py --rust-quality --ramdisk
./tools/with_ramdisk.sh env RUSTFLAGS="-D warnings" cargo test --profile fast-test --workspace --exclude skybornplot-py

# 4. Full pytest / numerical validation: run in Linux CI or on a remote compute node (avoid local SSD wheel/test caches)
#    Install the declared `geo` extra (cartopy, xarray, scipy) alongside pytest to match the primary Linux CI lane:
PYTHONDONTWRITEBYTECODE=1 python3 -B -m pip install --no-cache-dir ".[geo]" pytest
PYTHONDONTWRITEBYTECODE=1 python3 -B -m pytest -o addopts= -p no:cacheprovider -q

# 5. Source distribution (sdist) build & unpacked rebuild smoke test (mirrors CI build_sdist;
#    run on Linux/CI/compute node, or on macOS strictly via RAM disk)
./tools/with_ramdisk.sh sh -c '
  set -euo pipefail
  PYTHONDONTWRITEBYTECODE=1 maturin sdist --out "$TMPDIR/sdist-out"
  mkdir -p "$TMPDIR/sdist-verify/src" "$TMPDIR/sdist-verify/target"
  tar -xzf "$TMPDIR/sdist-out"/skyborn_plot-*.tar.gz -C "$TMPDIR/sdist-verify/src"
  UNPACKED=$(find "$TMPDIR/sdist-verify/src" -mindepth 1 -maxdepth 1 -type d | head -n 1)
  cd "$TMPDIR/sdist-verify"
  python3 -B -m venv "$TMPDIR/sdist-verify/venv"
  "$TMPDIR/sdist-verify/venv/bin/python" -B -m pip install --no-cache-dir "maturin>=1.0,<2.0" numpy matplotlib
  CARGO_TARGET_DIR="$TMPDIR/sdist-verify/target" PYTHONDONTWRITEBYTECODE=1 \
    "$TMPDIR/sdist-verify/venv/bin/python" -B -m pip install --no-cache-dir --no-build-isolation --no-deps "$UNPACKED"
  PYTHONDONTWRITEBYTECODE=1 "$TMPDIR/sdist-verify/venv/bin/python" -B -c "import skybornplot; print(skybornplot.__version__)"
'
```

On macOS, pass `--ramdisk` to `tools/fast_verify.py` or wrap Rust commands with `./tools/with_ramdisk.sh` (and use `$TMPDIR/wheels` or the ramdisk for temporary wheels) to prevent SSD write amplification.
