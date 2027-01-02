"""Offline unit tests for tools/fast_verify.py diff-aware CI and local routing."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import sys

import pytest

sys.dont_write_bytecode = True

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def _load_fast_verify():
    path = REPO_ROOT / "tools" / "fast_verify.py"
    spec = importlib.util.spec_from_file_location("skybornplot_fast_verify", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["skybornplot_fast_verify"] = mod
    spec.loader.exec_module(mod)
    return mod


fast_verify = _load_fast_verify()


@pytest.mark.parametrize(
    "trigger_path", ["tools/fast_verify.py", "pyproject.toml", "clippy.toml", "deny.toml"]
)
def test_global_trigger_files_route_to_full_rust_verification(trigger_path: str) -> None:
    assert trigger_path in fast_verify.GLOBAL_TRIGGER_GLOBS

    plan = fast_verify.build_verification_plan(
        [trigger_path],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
        pr_has_full_ci_label=False,
    )
    expected_crates = tuple(sorted(fast_verify.PURE_RUST_CRATES))
    assert plan.tier == "L2"
    assert plan.rust_quality
    assert plan.rust_test
    assert plan.rust_crates == expected_crates
    assert plan.clippy_targets == expected_crates
    assert plan.rust_test_args == "--workspace --exclude skybornplot-py"
    assert plan.type_check
    assert plan.python_test
    assert plan.contrast_check
    assert not plan.full_ci
    assert plan.rust_os_matrix == fast_verify.FAST_RUST_OS_MATRIX
    assert plan.python_matrix == fast_verify.FAST_PYTHON_MATRIX


def test_docs_and_asset_files_skip_heavy_jobs() -> None:
    plan = fast_verify.build_verification_plan(
        [
            "assets/skyborn_plot_pipeline.svg",
            "docs/index.md",
            "README.md",
            "AGENTS.md",
            "LICENSE",
            "NOTICE",
            "CITATION.cff",
            ".readthedocs.yaml",
            ".github/PULL_REQUEST_TEMPLATE.md",
            ".github/ISSUE_TEMPLATE/bug_report.yml",
        ],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
        pr_has_full_ci_label=False,
    )
    assert plan.tier == "docs"
    assert not plan.rust_quality
    assert not plan.rust_test
    assert plan.rust_crates == ()
    assert plan.rust_test_args == ""
    assert not plan.type_check
    assert not plan.python_test
    assert plan.contrast_check


def test_python_only_edits_route_to_linux_fast_tier() -> None:
    plan = fast_verify.build_verification_plan(
        [
            "src/skybornplot/__init__.py",
            "tests/test_fast_verify.py",
            "tools/check_ci_guardrails.py",
            ".github/workflows/release.yml",
        ],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
        pr_has_full_ci_label=False,
    )
    assert plan.tier == "L1"
    assert not plan.rust_quality
    assert not plan.rust_test
    assert plan.rust_crates == ()
    assert plan.rust_test_args == ""
    assert plan.type_check
    assert plan.python_test
    assert not plan.contrast_check
    assert plan.rust_os_matrix == fast_verify.FAST_RUST_OS_MATRIX
    assert plan.python_matrix == fast_verify.FAST_PYTHON_MATRIX


def test_crate_dependency_closure_routes_downstream_crates_and_python() -> None:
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
    assert not core_plan.type_check
    assert core_plan.python_test
    assert not core_plan.contrast_check

    py_binding_plan = fast_verify.build_verification_plan(
        ["rust/skybornplot-py/src/lib.rs"],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
    )
    assert py_binding_plan.tier == "L2"
    assert py_binding_plan.rust_quality
    assert not py_binding_plan.rust_test
    assert py_binding_plan.rust_crates == ()
    assert py_binding_plan.clippy_targets == ("skybornplot-py",)
    assert py_binding_plan.type_check
    assert py_binding_plan.python_test
    assert not py_binding_plan.contrast_check


@pytest.mark.parametrize(
    ("changed_path", "expect_contrast", "expect_tier"),
    [
        ("assets/skyborn_plot_pipeline.svg", True, "docs"),
        ("docs/tokens.css", True, "docs"),
        ("docs/index.html", True, "docs"),
        ("tools/check_contrast.py", True, "docs"),
        ("tools/check_wcag_contrast.py", True, "L1"),
        ("tools/generate_themed_svgs.py", True, "docs"),
        ("src/skybornplot/plotting.py", True, "L1"),
        ("src/skybornplot/_core/result.py", True, "L1"),
        ("src/skybornplot/_split_axes.py", True, "L1"),
        ("tools/fast_verify.py", True, "L2"),
        ("README.md", False, "docs"),
        ("src/skybornplot/__init__.py", False, "L1"),
        ("rust/skybornplot-core/src/lib.rs", False, "L2"),
    ],
)
def test_contrast_check_routing_and_local_commands(
    changed_path: str,
    expect_contrast: bool,
    expect_tier: str,
) -> None:
    plan = fast_verify.build_verification_plan(
        [changed_path],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
        pr_has_full_ci_label=False,
    )
    assert plan.tier == expect_tier
    assert plan.contrast_check is expect_contrast
    assert plan.to_dict()["contrast_check"] is expect_contrast
    assert "contrast_check" not in plan.to_github_outputs()

    commands = fast_verify.build_local_commands(
        plan,
        base_ref="",
        skip_rust=True,
        run_pytest=False,
    )
    contrast_cmd = [sys.executable, "-B", "tools/check_contrast.py"]
    assert (contrast_cmd in commands) is expect_contrast
    if expect_tier == "docs":
        assert commands == ([contrast_cmd] if expect_contrast else [])


def test_empty_changed_files_fallback_enables_contrast_check() -> None:
    plan = fast_verify.build_verification_plan(
        [],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
        pr_has_full_ci_label=False,
    )
    assert plan.tier == "L2"
    assert plan.contrast_check is True
    commands = fast_verify.build_local_commands(plan, base_ref="", skip_rust=True, run_pytest=False)
    assert [sys.executable, "-B", "tools/check_contrast.py"] in commands


def test_ci_plan_writes_expected_github_outputs(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EVENT_NAME", "pull_request")
    monkeypatch.setenv("REPO_PRIVATE", "false")
    monkeypatch.setenv("INPUT_FULL_MATRIX", "false")
    monkeypatch.setenv("PR_HAS_FULL_CI_LABEL", "false")

    py_out = tmp_path / "github_output_py.txt"
    rc = fast_verify.main(
        [
            "--ci-plan",
            "--github-output",
            str(py_out),
            "--files",
            "src/skybornplot/plotting.py",
        ]
    )
    assert rc == 0
    py_raw = dict(line.split("=", 1) for line in py_out.read_text(encoding="utf-8").splitlines())
    assert py_raw["tier"] == "L1"
    assert py_raw["rust_quality"] == "false"
    assert py_raw["rust_test"] == "false"
    assert py_raw["type_check"] == "true"
    assert py_raw["python_test"] == "true"
    assert py_raw["full_ci"] == "false"
    assert py_raw["use_full_matrix"] == "false"
    assert "contrast_check" not in py_raw
    assert json.loads(py_raw["rust_os_matrix"]) == ["ubuntu-24.04"]
    assert json.loads(py_raw["python_matrix"]) == [
        {"os": "ubuntu-24.04", "python-version": "3.12", "full-optional": "true"}
    ]


def test_hygiene_and_rust_quality_commands_match_ci() -> None:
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
    assert any("--python-version 3.10" in cmd and "src/skybornplot tools" in cmd for cmd in hygiene_cmds)
    assert any("--python-version 3.12" in cmd and "src/skybornplot tools" in cmd for cmd in hygiene_cmds)
    assert any(cmd == "actionlint" for cmd in hygiene_cmds)
    assert any("tools/check_contrast.py" in cmd for cmd in hygiene_cmds)
    assert any(
        "tools/check_ci_guardrails.py" in cmd and "--cpd --cpd-threshold 1.5" in cmd for cmd in hygiene_cmds
    )

    rust_cmds = [spec.format_display() for spec in fast_verify.build_rust_quality_commands()]
    assert any("cargo fmt --all -- --check" in cmd for cmd in rust_cmds)
    assert any(
        "cargo doc --workspace --exclude skybornplot-py --all-features --no-deps" in cmd for cmd in rust_cmds
    )
    assert any("cargo clippy --workspace --all-features --lib --bins" in cmd for cmd in rust_cmds)
