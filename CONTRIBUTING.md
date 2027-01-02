# Contributing to skyborn-plot

Thank you for contributing to **skyborn-plot** (`skybornplot`) — NCL-style atmospheric and climate visualization for Matplotlib and Cartopy backed by a Pure-Rust native workspace (`rust/skybornplot-core` and `rust/skybornplot-py`).

## Core Engineering Invariants

1. **Zero C/Fortran runtime linkage**: `skybornplot._plot_rs` must never link against `libgfortran`, `libopenblas`, `libgomp`, `libomp`, `libcairo`, `libpng`, `libfreetype`, `libgeos`, `libproj`, `libeccodes`, `libnetcdf`, or `libhdf5`.
2. **Single-source versioning**: `[workspace.package].version` in [`Cargo.toml`](Cargo.toml) is the single source of truth; `rust/*/Cargo.toml` inherit `version.workspace = true` and [`pyproject.toml`](pyproject.toml) keeps `dynamic = ["version"]`.
3. **PEP 562 lazy startup boundary**: `src/skybornplot/__init__.py` must not eagerly import `numpy` or `matplotlib`; optional dependencies (`xarray`, `cartopy`, `scipy`) must remain lazy behind function-scoped imports.
4. **Compact wheels & zero bytecode clutter**: Release wheels must stay `<= 4.0 MiB` and ship `py.typed` and `_plot_rs.pyi`. Always run Python with `PYTHONDONTWRITEBYTECODE=1` and `python3 -B`, and never commit `__pycache__`, `.pyc`, `.mypy_cache`, `.ruff_cache`, `.pytest_cache`, or `target/` directories.
5. **Privacy & lint hygiene**: Never commit personal filesystem paths, private hostnames, or credentials.

## Local Setup & Verification

Install pre-commit hooks once per clone:

```bash
pre-commit install
pre-commit run --all-files
```

Before opening a pull request, run the verification gates with bytecode disabled and no on-disk caches:

```bash
# 1. Diff-aware static verification
PYTHONDONTWRITEBYTECODE=1 python3 -B tools/fast_verify.py --skip-rust --no-pytest

# 2. Full CI-parity hygiene gate (Ruff, Mypy, guardrails)
PYTHONDONTWRITEBYTECODE=1 python3 -B tools/fast_verify.py --hygiene
ruff check --no-cache src tests tools
ruff format --check --no-cache src tests tools
mypy --config-file pyproject.toml --python-version 3.12 --no-incremental --cache-dir /dev/null src/skybornplot tools

# 3. Rust quality & unit tests
PYTHONDONTWRITEBYTECODE=1 python3 -B tools/fast_verify.py --rust-quality
RUSTFLAGS="-D warnings" cargo test --profile fast-test --workspace --exclude skybornplot-py

# 4. Python test suite (inside a virtualenv with maturin build/develop)
PYTHONDONTWRITEBYTECODE=1 python3 -B -m pytest -o addopts= -p no:cacheprovider -q
```

## AI & Coding Agent Policy

AI coding assistants are welcome under active human supervision. Contributors are responsible for reviewing, understanding, and verifying every line in a pull request before submission.

## Security

Please **do not** open public issues for security vulnerabilities. Follow [`SECURITY.md`](SECURITY.md) to submit a private report via GitHub Security Advisories.
