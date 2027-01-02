"""Offline unit tests for tools/check_ci_guardrails.py and tools/fast_verify.py."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import sys

import pytest

sys.dont_write_bytecode = True

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def _load_tool(name: str, rel_path: str):
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


guardrails = _load_tool("check_ci_guardrails", "tools/check_ci_guardrails.py")
fast_verify = _load_tool("fast_verify", "tools/fast_verify.py")


def test_lazy_imports_guard_enforces_optional_and_init_boundaries() -> None:
    assert guardrails.check_lazy_imports_source(
        "import xarray as xr\n",
        "src/skybornplot/vector.py",
    )
    assert guardrails.check_lazy_imports_source(
        "import cartopy.crs as ccrs\n",
        "src/skybornplot/contour.py",
    )
    assert guardrails.check_lazy_imports_source(
        "import numpy as np\n",
        "src/skybornplot/__init__.py",
    )
    assert guardrails.check_lazy_imports_source(
        "import matplotlib.pyplot as plt\n",
        "src/skybornplot/__init__.py",
    )
    assert not guardrails.check_lazy_imports_source(
        "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import xarray as xr\n",
        "src/skybornplot/vector.py",
    )
    assert not guardrails.check_lazy_imports_source(
        "def f():\n    import cartopy.crs as ccrs\n    return ccrs\n",
        "src/skybornplot/_adapters/cartopy_vector.py",
    )
    assert not guardrails.check_lazy_imports_source(
        "import numpy as np\n",
        "src/skybornplot/vector.py",
    )


def test_internal_lib_helper_name_guard() -> None:
    errs = guardrails.check_internal_lib_helper_names_source(
        "def _to_numpy_array(): pass\ndef _xr_helper(): pass\ndef _build_dask_graph(): pass\n",
        "src/skybornplot/vector.py",
    )
    assert len(errs) == 3

    clean = guardrails.check_internal_lib_helper_names_source(
        ("def _is_xarray_dataarray(): pass\ndef _extract_grid_values(): pass\n"),
        "src/skybornplot/_shared/coords.py",
    )
    assert clean == []


def test_privacy_scan_and_ramdisk_exemption(tmp_path: pathlib.Path) -> None:
    (tmp_path / "src" / "skybornplot").mkdir(parents=True)
    (tmp_path / "tools").mkdir(parents=True)
    (tmp_path / "assets").mkdir(parents=True)

    leaked = "/" + "Users/alice/work"
    (tmp_path / "src" / "skybornplot" / "leak.py").write_text(f'PATH = "{leaked}"\n', encoding="utf-8")
    (tmp_path / "tools" / "with_ramdisk.sh").write_text(
        'VOLUME_PATH="' + "/" + 'Volumes/CargoRAM"\n', encoding="utf-8"
    )
    (tmp_path / "assets" / "logo.png").write_bytes(b"\x89PNG" + leaked.encode("utf-8"))

    errs = guardrails.scan_privacy_and_local_paths(tmp_path)
    assert len(errs) == 1
    assert "src/skybornplot/leak.py" in errs[0]


def test_filename_and_pr_diff_guards() -> None:
    assert guardrails.check_test_filename_issue_suffix("test_contour_42.py") is not None
    assert guardrails.check_test_filename_issue_suffix("test_ci_guardrails.py") is None

    assert guardrails.check_roadmap_stage_filename("phase2_codec.py") is not None
    assert guardrails.check_roadmap_stage_filename("test_stage_1a.py") is not None
    assert guardrails.check_roadmap_stage_filename("ci_guardrails.py") is None

    assert guardrails.check_diff_added_line("rust/skybornplot-core/src/lib.rs", "10", "#[allow(dead_code)]")
    assert guardrails.check_diff_added_line(
        "rust/skybornplot-core/src/contour.rs", "10", "#[allow(clippy::unwrap_used)]"
    )
    assert (
        guardrails.check_diff_added_line(
            "rust/skybornplot-core/src/contour.rs",
            "10",
            '#[expect(clippy::arithmetic_side_effects, reason = "bounded by while guard")]',
        )
        is None
    )
    assert guardrails.check_diff_added_line(
        "rust/skybornplot-py/src/contour_py.rs", "20", "py.detach(|| work())"
    )
    assert (
        guardrails.check_diff_added_line("rust/skybornplot-py/src/lib.rs", "20", "py.detach(|| work())")
        is None
    )
    assert (
        guardrails.check_diff_added_line(
            "rust/skybornplot-py/src/contour_py.rs", "20", "// py.detach(|| work())"
        )
        is None
    )
    assert guardrails.check_diff_added_line("tests/test_contour.py", "5", "def test_" + "phase2_roundtrip():")
    assert guardrails.check_diff_added_line(
        "rust/skybornplot-core/src/lib.rs", "5", "fn test_" + "audit_layout() {}"
    )

    assert guardrails.check_oversized_file_growth("src/skybornplot/vector.py", 3050, 3100) is not None
    assert guardrails.check_oversized_file_growth("src/skybornplot/vector.py", 3100, 3050) is None


def test_cpd_detects_clones_and_repo_passes(tmp_path: pathlib.Path) -> None:
    src_dir = tmp_path / "src" / "pkg"
    src_dir.mkdir(parents=True)
    block = "\n".join(f"    val_{i} = (alpha + beta * {i}) // 3 + len(items)" for i in range(34))
    (src_dir / "a.py").write_text(
        f"def compute_a(alpha, beta, items):\n{block}\n    return val_33\n",
        encoding="utf-8",
    )
    (src_dir / "b.py").write_text(
        f"def compute_b(alpha, beta, items):\n{block}\n    return val_33\n",
        encoding="utf-8",
    )
    ok, errs = guardrails.run_cpd(tmp_path, min_lines=30, min_tokens=120, threshold=2.0, workers=1)
    assert not ok
    assert errs


def test_fast_verify_docs_only_and_python_only_plans() -> None:
    docs_plan = fast_verify.build_verification_plan(
        [
            "docs/index.md",
            "README.md",
            "LICENSE",
            "assets/skyborn_plot_pipeline.svg",
            ".github/PULL_REQUEST_TEMPLATE.md",
        ],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
        pr_has_full_ci_label=False,
    )
    assert docs_plan.tier == "docs"
    assert not docs_plan.rust_quality
    assert not docs_plan.rust_test
    assert not docs_plan.type_check
    assert not docs_plan.python_test

    for script_path in ("tools/check_contrast.py", "tools/generate_themed_svgs.py"):
        for event_name in ("pull_request", "push"):
            script_plan = fast_verify.build_verification_plan(
                [script_path],
                event_name=event_name,
                repo_private=False,
                input_full_matrix=False,
                pr_has_full_ci_label=False,
            )
            assert script_plan.tier == "docs"
            assert not script_plan.rust_quality
            assert not script_plan.rust_test
            assert not script_plan.type_check
            assert not script_plan.python_test

    py_plan = fast_verify.build_verification_plan(
        [
            "src/skybornplot/contour.py",
            "tests/test_ci_guardrails.py",
            "tools/check_ci_guardrails.py",
        ],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
        pr_has_full_ci_label=False,
    )
    assert py_plan.tier == "L1"
    assert not py_plan.rust_quality
    assert not py_plan.rust_test
    assert py_plan.type_check
    assert py_plan.python_test
    assert py_plan.rust_os_matrix == fast_verify.FAST_RUST_OS_MATRIX
    assert py_plan.python_matrix == fast_verify.FAST_PYTHON_MATRIX


def test_ci_workflow_gates_macos_verify_and_cancels_stale_pushes() -> None:
    ci_text = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert 'cron: "59 5 * * *"' in ci_text
    assert (
        "cancel-in-progress: ${{ github.event_name == 'pull_request' || github.event_name == 'push' }}"
        in (ci_text)
    )
    macos_section = ci_text.split("  macos-verify:\n", 1)[1].split("  hygiene-check:\n", 1)[0]
    assert "github.event_name == 'schedule'" in macos_section
    assert "github.event_name == 'workflow_dispatch' && inputs.full_matrix" in macos_section
    assert (
        "github.event_name == 'pull_request' && contains(github.event.pull_request.labels.*.name, 'full-ci')"
        in (macos_section)
    )
    assert "continue-on-error" not in macos_section
    assert 'check_job "macos-verify" "conditional" "$RESULT_MACOS_VERIFY"' in ci_text


def test_fast_verify_rust_crate_dag_and_full_ci_triggers() -> None:
    core_plan = fast_verify.build_verification_plan(
        ["rust/skybornplot-core/src/lib.rs"],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
    )
    assert core_plan.tier == "L2"
    assert core_plan.rust_quality
    assert core_plan.rust_test
    assert core_plan.rust_crates == ("skybornplot-core",)
    assert core_plan.rust_test_args == "--workspace --exclude skybornplot-py"
    assert core_plan.python_test
    assert not core_plan.type_check

    py_ext_plan = fast_verify.build_verification_plan(
        ["rust/skybornplot-py/src/lib.rs"],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
    )
    assert py_ext_plan.tier == "L2"
    assert py_ext_plan.rust_quality
    assert not py_ext_plan.rust_test
    assert py_ext_plan.rust_crates == ()
    assert py_ext_plan.clippy_targets == ("skybornplot-py",)
    assert py_ext_plan.type_check
    assert py_ext_plan.python_test

    labeled_plan = fast_verify.build_verification_plan(
        ["src/skybornplot/contour.py"],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
        pr_has_full_ci_label=True,
    )
    assert labeled_plan.full_ci
    assert labeled_plan.use_full_matrix
    assert labeled_plan.rust_quality
    assert labeled_plan.rust_test
    assert labeled_plan.rust_os_matrix == fast_verify.FULL_RUST_OS_MATRIX
    assert labeled_plan.python_matrix == fast_verify.FULL_PYTHON_MATRIX
    assert labeled_plan.rust_os_matrix == ("ubuntu-24.04", "ubuntu-24.04-arm", "windows-latest")
    assert {entry["os"] for entry in labeled_plan.python_matrix} == {
        "ubuntu-24.04",
        "ubuntu-24.04-arm",
        "windows-latest",
    }

    sched_plan = fast_verify.build_verification_plan(
        [],
        event_name="schedule",
        repo_private=False,
        input_full_matrix=False,
    )
    assert sched_plan.full_ci
    assert sched_plan.use_full_matrix
    assert sched_plan.rust_test
    assert sched_plan.rust_os_matrix == fast_verify.FULL_RUST_OS_MATRIX
    assert sched_plan.rust_os_matrix == ("ubuntu-24.04", "ubuntu-24.04-arm", "windows-latest")
    assert sched_plan.python_matrix == fast_verify.FULL_PYTHON_MATRIX

    private_push = fast_verify.build_verification_plan(
        ["rust/skybornplot-py/src/lib.rs"],
        event_name="push",
        repo_private=True,
        input_full_matrix=False,
    )
    assert private_push.full_ci
    assert not private_push.use_full_matrix
    assert private_push.rust_os_matrix == fast_verify.FAST_RUST_OS_MATRIX
    assert private_push.python_matrix == fast_verify.FAST_PYTHON_MATRIX

    private_dispatch = fast_verify.build_verification_plan(
        [],
        event_name="workflow_dispatch",
        repo_private=True,
        input_full_matrix=True,
    )
    assert private_dispatch.full_ci
    assert private_dispatch.use_full_matrix
    assert private_dispatch.rust_os_matrix == fast_verify.FULL_RUST_OS_MATRIX
    assert private_dispatch.python_matrix == fast_verify.FULL_PYTHON_MATRIX


def test_fast_verify_ci_plan_writes_github_outputs(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_file = tmp_path / "github_output.txt"
    monkeypatch.setenv("EVENT_NAME", "pull_request")
    monkeypatch.setenv("REPO_PRIVATE", "false")
    monkeypatch.setenv("INPUT_FULL_MATRIX", "false")
    monkeypatch.setenv("PR_HAS_FULL_CI_LABEL", "false")

    rc = fast_verify.main(
        [
            "--ci-plan",
            "--github-output",
            str(out_file),
            "--files",
            "src/skybornplot/contour.py",
        ]
    )
    assert rc == 0
    raw = dict(line.split("=", 1) for line in out_file.read_text(encoding="utf-8").splitlines())
    assert set(raw) >= {
        "rust_quality",
        "rust_test",
        "rust_crates",
        "rust_test_args",
        "type_check",
        "python_test",
        "full_ci",
        "use_full_matrix",
        "rust_os_matrix",
        "python_matrix",
    }
    assert raw["rust_quality"] == "false"
    assert raw["python_test"] == "true"
    assert raw["use_full_matrix"] == "false"
    assert json.loads(raw["rust_os_matrix"]) == ["ubuntu-24.04"]


def test_fast_verify_local_commands_include_ruff_format_and_package_mypy() -> None:
    py_plan = fast_verify.build_verification_plan(
        ["src/skybornplot/plotting.py"],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
        pr_has_full_ci_label=False,
    )
    cmds = fast_verify.build_local_commands(py_plan, base_ref="origin/main")
    assert ["ruff", "check", "--no-cache", "src", "tests", "tools"] in cmds
    assert ["ruff", "format", "--check", "--no-cache", "src", "tests", "tools"] in cmds
    mypy_cmds = [cmd for cmd in cmds if "mypy" in cmd]
    assert len(mypy_cmds) == 2
    assert {cmd[cmd.index("--python-version") + 1] for cmd in mypy_cmds} == {"3.10", "3.12"}
    for cmd in mypy_cmds:
        assert cmd[-2:] == ["src/skybornplot", "tools"]


def test_fast_verify_hygiene_and_rust_quality_match_ci() -> None:
    hygiene_cmds = [
        spec.format_display()
        for spec in fast_verify.build_hygiene_commands(
            base_ref="",
            include_actionlint=True,
            require_actionlint=True,
        )
    ]
    assert any("ruff check --no-cache src tests tools" in cmd for cmd in hygiene_cmds)
    assert any("ruff format --check --no-cache src tests tools" in cmd for cmd in hygiene_cmds)
    assert any(
        "--python-version 3.10" in cmd and cmd.endswith(" src/skybornplot tools") for cmd in hygiene_cmds
    )
    assert any(
        "--python-version 3.12" in cmd and cmd.endswith(" src/skybornplot tools") for cmd in hygiene_cmds
    )
    assert any(cmd == "actionlint" for cmd in hygiene_cmds)
    assert any("tools/check_ci_guardrails.py --self-test" in cmd for cmd in hygiene_cmds)
    assert any(
        "tools/check_ci_guardrails.py" in cmd and "--cpd --cpd-threshold 1.5" in cmd for cmd in hygiene_cmds
    )
    assert all("--base-ref" not in cmd for cmd in hygiene_cmds)

    rust_cmds = [spec.format_display() for spec in fast_verify.build_rust_quality_commands()]
    assert any(cmd == "cargo fmt --all -- --check" for cmd in rust_cmds)
    assert any(
        "RUSTDOCFLAGS='-D warnings'" in cmd
        and "cargo doc --workspace --exclude skybornplot-py --all-features --no-deps" in cmd
        for cmd in rust_cmds
    )
    assert any("--all-features --all-targets" in cmd for cmd in rust_cmds)
    assert any("--no-default-features --lib --bins" in cmd for cmd in rust_cmds)


def test_hygiene_base_ref_forwarding_and_ci_non_pr_fallback() -> None:
    def _guardrail_argv(base_ref: str) -> tuple[str, ...]:
        specs = fast_verify.build_hygiene_commands(base_ref=base_ref, include_actionlint=False)
        return next(
            spec.argv
            for spec in specs
            if "tools/check_ci_guardrails.py" in spec.argv and "--cpd" in spec.argv
        )

    head_argv = _guardrail_argv("HEAD")
    assert head_argv[head_argv.index("--base-ref") + 1] == "HEAD"
    assert "--base-ref" not in _guardrail_argv("")
    assert "--base-ref" not in _guardrail_argv("refs/heads/nonexistent-base-ref-check")

    ci_text = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    hygiene_block = ci_text.split("\n  hygiene-check:\n", 1)[1].split("\n  ci-gate:\n", 1)[0]
    assert "BEFORE_SHA: ${{ github.event.before }}" in hygiene_block
    assert 'BASE="origin/${BASE_REF}"' in hygiene_block
    assert 'BASE="${BEFORE_SHA}"' in hygiene_block
    assert 'BASE="HEAD~1"' in hygiene_block
    assert 'git rev-parse --verify --quiet "${BASE}"' in hygiene_block
    assert 'ARGS+=(--base-ref "${BASE}")' in hygiene_block


def test_pyproject_sdist_readme_exclusion_guardrail() -> None:
    assert guardrails.scan_pyproject_sdist(REPO_ROOT) == []

    wildcard_conflict = (
        '[project]\nname = "skyborn-plot"\nreadme = "README.md"\n'
        '[tool.maturin]\nexclude = ["docs/**", "*.md"]\n'
    )
    errs = guardrails.check_pyproject_sdist_source(wildcard_conflict)
    assert len(errs) == 1 and "*.md" in errs[0] and "README.md" in errs[0]

    direct_conflict = (
        '[project]\nname = "skyborn-plot"\nreadme = { file = "README.md", content-type = "text/markdown" }\n'
        '[tool.maturin]\nexclude = ["README.md", "**/*.md"]\n'
    )
    errs_direct = guardrails.check_pyproject_sdist_source(direct_conflict)
    assert len(errs_direct) == 2

    clean = (
        '[project]\nname = "skyborn-plot"\nreadme = "README.md"\n'
        '[tool.maturin]\nexclude = ["tools/**", "benchmarks/**", "assets/**"]\n'
    )
    assert guardrails.check_pyproject_sdist_source(clean) == []


def test_build_wheels_sdist_workflow_guardrail() -> None:
    assert guardrails.scan_sdist_workflow(REPO_ROOT) == []

    missing_sdist = (
        "jobs:\n"
        "  publish:\n"
        "    needs: [preflight, build_linux]\n"
        "    steps:\n"
        "      - uses: actions/attest-build-provenance@4d101475d8b20a2381f78447822ac1eab6504dd8\n"
        "        with:\n"
        "          subject-path: |\n"
        "            artifacts/*.whl\n"
        "            SHA256SUMS.txt\n"
    )
    errs = guardrails.check_sdist_workflow_source(missing_sdist)
    assert any("missing required 'build_sdist' job" in e for e in errs)
    assert any("include 'build_sdist' in 'needs'" in e for e in errs)
    assert any("artifacts/*.tar.gz" in e for e in errs)

    valid_wf = (
        "jobs:\n"
        "  build_sdist:\n"
        "    needs: [preflight]\n"
        "    steps:\n"
        "      - run: maturin sdist --out dist\n"
        "      - uses: actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9\n"
        "        with:\n"
        "          name: sdist\n"
        "          path: dist/*.tar.gz\n"
        "  publish:\n"
        "    needs: [preflight, build_linux, build_sdist]\n"
        "    steps:\n"
        "      - uses: actions/attest-build-provenance@4d101475d8b20a2381f78447822ac1eab6504dd8\n"
        "        with:\n"
        "          subject-path: |\n"
        "            artifacts/*.whl\n"
        "            artifacts/*.tar.gz\n"
        "            SHA256SUMS.txt\n"
    )
    assert guardrails.check_sdist_workflow_source(valid_wf) == []


def test_workflow_hardening_guardrails() -> None:
    assert guardrails.scan_workflow_pinning(REPO_ROOT) == []

    missing_timeout = guardrails.check_workflow_pinning_source(
        "jobs:\n  publish:\n    runs-on: ubuntu-24.04\n    steps:\n      - run: echo ok\n",
        ".github/workflows/build-wheels.yml",
    )
    assert any("timeout-minutes" in e and "publish" in e for e in missing_timeout)

    step_only_timeout = guardrails.check_workflow_pinning_source(
        "jobs:\n"
        "  publish:\n"
        "    runs-on: ubuntu-24.04\n"
        "    steps:\n"
        "      - run: echo ok\n"
        "        timeout-minutes: 5\n",
        ".github/workflows/build-wheels.yml",
    )
    assert any("timeout-minutes" in e and "publish" in e for e in step_only_timeout)

    floating_ubuntu = guardrails.check_workflow_pinning_source(
        "jobs:\n  build:\n    runs-on: ubuntu-latest\n    timeout-minutes: 10\n",
        ".github/workflows/build-wheels.yml",
    )
    assert any("ubuntu-latest" in e for e in floating_ubuntu)

    bare_docker_pull = guardrails.check_workflow_pinning_source(
        "jobs:\n"
        "  build:\n"
        "    runs-on: ubuntu-24.04\n"
        "    timeout-minutes: 10\n"
        "    steps:\n"
        "      - run: |\n"
        '          docker pull "$IMAGE"\n',
        ".github/workflows/build-wheels.yml",
    )
    assert any("docker pull" in e for e in bare_docker_pull)

    missing_labeled = guardrails.check_workflow_pinning_source(
        "on:\n"
        "  pull_request:\n"
        "    branches: [main]\n"
        "jobs:\n"
        "  build_macos:\n"
        "    if: contains(github.event.pull_request.labels.*.name, 'full-ci')\n"
        "    runs-on: macos-15\n"
        "    timeout-minutes: 45\n",
        ".github/workflows/build-wheels.yml",
    )
    assert any("labeled" in e for e in missing_labeled)

    valid_flow = (
        "on:\n"
        "  pull_request:\n"
        "    branches: [main]\n"
        "    types: [opened, synchronize, reopened, labeled]\n"
        "jobs:\n"
        "  build_linux:\n"
        "    if: contains(github.event.pull_request.labels.*.name, 'full-ci')\n"
        "    runs-on: ubuntu-24.04\n"
        "    timeout-minutes: 45\n"
        "    steps:\n"
        "      - run: |\n"
        "          for attempt in 1 2 3; do\n"
        '            if docker pull "$IMAGE"; then\n'
        "              break\n"
        "            fi\n"
        "            sleep $((attempt * 5))\n"
        "          done\n"
        "  build_windows:\n"
        "    runs-on: windows-latest\n"
        "    timeout-minutes: 45\n"
    )
    assert guardrails.check_workflow_pinning_source(valid_flow, ".github/workflows/build-wheels.yml") == []

    valid_block = (
        "on:\n"
        "  pull_request:\n"
        "    types:\n"
        "      - opened\n"
        "      - labeled\n"
        "jobs:\n"
        "  build_macos:\n"
        "    if: contains(github.event.pull_request.labels.*.name, 'full-ci')\n"
        "    runs-on: macos-15\n"
        "    timeout-minutes: 45\n"
    )
    assert guardrails.check_workflow_pinning_source(valid_block, ".github/workflows/build-wheels.yml") == []


def test_bare_rayon_guard_blocks_outside_dispatcher_and_ignores_cfg_test() -> None:
    assert guardrails.check_bare_rayon_source(
        "use rayon::prelude::*;\nfn f(buf: &mut [f64]) { buf.par_chunks_mut(8); }\n",
        "rust/skybornplot-core/src/contour.rs",
    )
    assert (
        guardrails.check_bare_rayon_source(
            "rayon::join(|| {}, || {});\n",
            "rust/skybornplot-core/src/common/parallel.rs",
        )
        == []
    )
    assert (
        guardrails.check_bare_rayon_source(
            "#[cfg(test)]\nmod tests {\n    use rayon::prelude::*;\n}\n"
            "fn bad(v: &[f64]) { let _ = v.par_iter(); }\n",
            "rust/skybornplot-core/src/contour.rs",
        )
        != []
    )
    assert guardrails.scan_bare_rayon_usage(REPO_ROOT) == []


def test_profile_rust_symbols_formatter_and_prefix_extraction() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "skybornplot_profile_rust_symbols", REPO_ROOT / "tools" / "profile_rust_symbols.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    assert (
        mod._extract_prefix("_RNvMs8_NtCsl9rkzLBbpYl_10rayon_core8registryNtB5_12WorkerThread")
        == "rayon_core"
    )
    assert mod._extract_prefix("rayon_core::registry::WorkerThread") == "rayon_core::registry"
    report = mod.format_report(
        so_path=None,
        wheel_path=None,
        sections={".text": 1_250_000, ".eh_frame": 95_000},
        total_syms=1690,
        rayon_syms=72,
        rayon_bytes=32768,
        top=[("skybornplot_core", 380_000, 300)],
        max_wheel_bytes=3_145_728,
        max_rayon_syms=120,
    )
    assert "Rayon: **72**" in report
    assert "`.text`=1,250,000 B" in report
    assert "skybornplot_core" in report


def test_profile_rust_symbols_fails_loudly_without_symbols(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import subprocess

    profiler = _load_tool("skybornplot_profile_rust_symbols_cli", "tools/profile_rust_symbols.py")
    fake_so = tmp_path / "lib_plot_rs.so"
    fake_so.write_bytes(b"placeholder")

    monkeypatch.setattr(profiler.shutil, "which", lambda name: "/usr/bin/nm" if name == "nm" else None)
    monkeypatch.setattr(
        profiler.subprocess,
        "run",
        lambda cmd, **_kwargs: subprocess.CompletedProcess(
            cmd,
            0,
            stdout="",
            stderr="nm: no symbols\n",
        ),
    )
    assert profiler.main(["--so", str(fake_so), "--require-symbols"]) == 1
    assert "0 defined symbols" in capsys.readouterr().err

    assert profiler.main(["--so", str(fake_so), "--max-rayon-syms", "120"]) == 1
    assert "0 defined symbols" in capsys.readouterr().err

    assert profiler.main(["--so", str(tmp_path / "missing.so"), "--max-rayon-syms", "120"]) == 1
    assert "extension library not found" in capsys.readouterr().err

    assert profiler.main(["--max-rayon-syms", "120"]) == 1
    assert "--so is required" in capsys.readouterr().err

    monkeypatch.setattr(
        profiler.subprocess,
        "run",
        lambda cmd, **_kwargs: subprocess.CompletedProcess(
            cmd,
            1,
            stdout="",
            stderr="file format not recognized\n",
        ),
    )
    assert profiler.main(["--so", str(fake_so), "--max-rayon-syms", "120"]) == 1
    assert "exit=1" in capsys.readouterr().err

    monkeypatch.setattr(profiler.shutil, "which", lambda _name: None)
    assert profiler.main(["--so", str(fake_so), "--require-symbols"]) == 1
    assert "neither 'nm' nor 'llvm-nm'" in capsys.readouterr().err

    monkeypatch.setattr(
        profiler.shutil,
        "which",
        lambda name: "/usr/bin/llvm-nm" if name == "llvm-nm" else None,
    )
    monkeypatch.setattr(
        profiler.subprocess,
        "run",
        lambda cmd, **_kwargs: subprocess.CompletedProcess(
            cmd,
            0,
            stdout=("128 T skybornplot_core::contour::render\n64 T rayon_core::registry::WorkerThread\n"),
            stderr="",
        ),
    )
    assert profiler.main(["--so", str(fake_so), "--max-rayon-syms", "1", "--require-symbols"]) == 0
    assert "Symbols: **2** defined, Rayon: **1**" in capsys.readouterr().out

    assert profiler.main(["--so", str(fake_so), "--max-rayon-syms", "0", "--require-symbols"]) == 1
    assert "exceeds cap 0" in capsys.readouterr().err


def test_strip_wheel_updates_shared_lib_and_record_digest(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import base64
    import csv
    import hashlib
    import io
    import subprocess
    import zipfile

    stripper = _load_tool("skybornplot_strip_wheel", "tools/strip_wheel.py")
    wheel_path = tmp_path / "skyborn_plot-0.4.1-cp312-cp312-manylinux2014_x86_64.whl"
    raw_so = b"ELF-unstripped-symbol-table-payload"
    stripped_so = b"ELF-stripped"
    record_name = "skyborn_plot-0.4.1.dist-info/RECORD"
    py_bytes = b"x = 1\n"

    def _sha(data: bytes) -> str:
        return "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()

    with zipfile.ZipFile(wheel_path, "w") as zf:
        zf.writestr("skybornplot/__init__.py", py_bytes)
        zf.writestr("skybornplot/_plot_rs.cpython-312-x86_64-linux-gnu.so", raw_so)
        rec_buf = io.StringIO()
        csv.writer(rec_buf, lineterminator="\n").writerows(
            [
                ["skybornplot/__init__.py", _sha(py_bytes), str(len(py_bytes))],
                [
                    "skybornplot/_plot_rs.cpython-312-x86_64-linux-gnu.so",
                    _sha(raw_so),
                    str(len(raw_so)),
                ],
                [record_name, "", ""],
            ]
        )
        zf.writestr(record_name, rec_buf.getvalue().encode("utf-8"))

    monkeypatch.setattr(stripper.shutil, "which", lambda name: "/usr/bin/strip" if name == "strip" else None)

    def fake_strip(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        assert cmd[1] == "--strip-unneeded"
        pathlib.Path(cmd[2]).write_bytes(stripped_so)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(stripper.subprocess, "run", fake_strip)
    assert stripper.main([str(wheel_path)]) == 0

    with zipfile.ZipFile(wheel_path, "r") as zf:
        assert zf.read("skybornplot/_plot_rs.cpython-312-x86_64-linux-gnu.so") == stripped_so
        rows = {row[0]: row for row in csv.reader(io.StringIO(zf.read(record_name).decode("utf-8"))) if row}
        assert rows["skybornplot/_plot_rs.cpython-312-x86_64-linux-gnu.so"] == [
            "skybornplot/_plot_rs.cpython-312-x86_64-linux-gnu.so",
            _sha(stripped_so),
            str(len(stripped_so)),
        ]
        assert rows[record_name] == [record_name, "", ""]


def _load_optional_dependencies() -> dict[str, list[str]]:
    import re

    raw = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    if sys.version_info >= (3, 11):
        import tomllib

        return dict(tomllib.loads(raw)["project"]["optional-dependencies"])
    try:
        import tomli  # type: ignore[import-not-found]

        return dict(tomli.loads(raw)["project"]["optional-dependencies"])
    except ImportError:
        pass

    extras: dict[str, list[str]] = {}
    in_section = False
    current_key: str | None = None
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("[") and stripped.endswith("]"):
            in_section = stripped[1:-1].strip() == "project.optional-dependencies"
            current_key = None
            continue
        if not in_section:
            continue
        if "=" in stripped and "[" in stripped:
            current_key = stripped.split("=", 1)[0].strip()
            extras[current_key] = []
            continue
        if current_key is not None:
            if stripped == "]":
                current_key = None
                continue
            match = re.match(r'^"([^"]+)"', stripped)
            if match:
                extras[current_key].append(match.group(1))
    return extras


def test_python_matrix_and_ci_install_geospatial_extras() -> None:
    import re

    for matrix in (fast_verify.FAST_PYTHON_MATRIX, fast_verify.FULL_PYTHON_MATRIX):
        assert any(row.get("full-optional") == "true" for row in matrix)
        for row in matrix:
            expected = "true" if row["os"] == "ubuntu-24.04" and row["python-version"] == "3.12" else "false"
            assert row.get("full-optional") == expected

    extras = _load_optional_dependencies()
    geo_packages = {re.split(r"[<>=!~;\[\s]", spec, maxsplit=1)[0].strip().lower() for spec in extras["geo"]}
    assert geo_packages == {"cartopy", "xarray", "scipy"}

    ci_text = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    py_section = ci_text.split("  python-test:\n", 1)[1].split("  macos-verify:\n", 1)[0]
    assert 'if [ "${{ matrix.full-optional }}" = "true" ]; then' in py_section
    assert "if: matrix.full-optional == 'true'" in py_section
    for pkg in sorted(geo_packages):
        assert re.search(rf"\b{re.escape(pkg)}\b", py_section), (
            f"Expected {pkg!r} from pyproject.toml [project.optional-dependencies].geo in python-test"
        )
    assert "import cartopy" in py_section
