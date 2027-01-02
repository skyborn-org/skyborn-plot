#!/usr/bin/env python3
"""Zero-rebuild ELF section, symbol-prefix, and wheel-size profiler for skyborn-plot."""

from __future__ import annotations

import argparse
from collections import Counter
import pathlib
import re
import shutil
import subprocess
import sys

sys.dont_write_bytecode = True

RUST_V0_CRATE_RE = re.compile(r"Cs[0-9A-Za-z]+_(\d+)([A-Za-z0-9_]+)")
KEY_SECTIONS = (".text", ".rodata", ".eh_frame", ".gcc_except_table", ".data.rel.ro")


def _extract_prefix(sym: str) -> str:
    """Extract a stable crate/module prefix from demangled or Rust v0 symbols."""
    m = RUST_V0_CRATE_RE.search(sym)
    if m:
        ln = int(m.group(1))
        name = m.group(2)[:ln]
        return name
    if "::" in sym:
        return "::".join(sym.split("<", 1)[0].split("::")[:2])
    if sym.startswith("_RNv"):
        return "rust_other"
    return sym[:32]


def measure_sections(so_path: pathlib.Path) -> dict[str, int]:
    """Read ELF section byte sizes via `size -A` when available."""
    size_bin = shutil.which("size")
    if size_bin is None:
        return {}
    proc = subprocess.run(
        [size_bin, "-A", str(so_path)],
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        return {}
    sections: dict[str, int] = {}
    for line in proc.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].startswith("."):
            try:
                sections[parts[0]] = int(parts[1])
            except ValueError:
                continue
    return sections


def _find_nm_binary() -> str | None:
    """Locate `nm` or fall back to `llvm-nm`."""
    return shutil.which("nm") or shutil.which("llvm-nm")


def _measure_symbols_checked(
    so_path: pathlib.Path, top_n: int = 15
) -> tuple[int, int, int, list[tuple[str, int, int]], str | None]:
    """Summarize defined ELF symbols and return an optional diagnostic error string."""
    nm_bin = _find_nm_binary()
    if nm_bin is None:
        return 0, 0, 0, [], "neither 'nm' nor 'llvm-nm' is available, cannot verify symbol counts"
    nm_name = pathlib.Path(nm_bin).name
    proc = subprocess.run(
        [nm_bin, "--defined-only", "--demangle", "--size-sort", "-t", "d", str(so_path)],
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        detail = proc.stderr.strip() or "command failed"
        return 0, 0, 0, [], f"{nm_name} failed for {so_path} (exit={proc.returncode}: {detail})"

    totals: Counter[str] = Counter()
    counts: Counter[str] = Counter()
    total_syms = 0
    rayon_syms = 0
    rayon_bytes = 0
    for line in proc.stdout.splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) < 3:
            continue
        try:
            sz = int(parts[0])
        except ValueError:
            continue
        sym = parts[2]
        total_syms += 1
        if "rayon" in sym:
            rayon_syms += 1
            rayon_bytes += sz
        prefix = _extract_prefix(sym)
        totals[prefix] += sz
        counts[prefix] += 1

    if total_syms == 0:
        detail = proc.stderr.strip() or "no defined symbols"
        return (
            0,
            0,
            0,
            [],
            f"{nm_name} returned 0 defined symbols for {so_path} ({detail})",
        )

    top = [(k, v, counts[k]) for k, v in totals.most_common(top_n)]
    return total_syms, rayon_syms, rayon_bytes, top, None


def measure_symbols(
    so_path: pathlib.Path, top_n: int = 15
) -> tuple[int, int, int, list[tuple[str, int, int]]]:
    """Summarize defined ELF symbols, Rayon symbol count/bytes, and top prefixes."""
    total_syms, rayon_syms, rayon_bytes, top, _error = _measure_symbols_checked(so_path, top_n=top_n)
    return total_syms, rayon_syms, rayon_bytes, top


def format_report(
    *,
    so_path: pathlib.Path | None,
    wheel_path: pathlib.Path | None,
    sections: dict[str, int],
    total_syms: int,
    rayon_syms: int,
    rayon_bytes: int,
    top: list[tuple[str, int, int]],
    max_wheel_bytes: int | None,
    max_rayon_syms: int | None,
) -> str:
    """Format a compact Markdown summary suitable for stdout or GITHUB_STEP_SUMMARY."""
    lines = ["### Rust Binary & Symbol Profile", ""]
    if wheel_path is not None and wheel_path.is_file():
        wsize = wheel_path.stat().st_size
        cap = f" (cap `<= {max_wheel_bytes}`)" if max_wheel_bytes is not None else ""
        lines.append(f"- Wheel: `{wheel_path.name}` — **{wsize:,}** bytes ({wsize / 1048576:.2f} MiB){cap}")
    if so_path is not None and so_path.is_file():
        ssize = so_path.stat().st_size
        lines.append(f"- Extension: `{so_path.name}` — **{ssize:,}** bytes ({ssize / 1048576:.2f} MiB)")
    if sections:
        parts = [f"`{sec}`={sections[sec]:,} B" for sec in KEY_SECTIONS if sec in sections]
        if parts:
            lines.append("- Sections: " + ", ".join(parts))
    if total_syms > 0:
        cap = f" (cap `<= {max_rayon_syms}`)" if max_rayon_syms is not None else ""
        lines.append(
            f"- Symbols: **{total_syms}** defined, Rayon: **{rayon_syms}** ({rayon_bytes / 1024:.1f} KiB){cap}"
        )
    if top:
        lines.extend(
            [
                "",
                "| Prefix | Bytes | Symbols |",
                "| :--- | ---: | ---: |",
            ]
        )
        for prefix, nbytes, cnt in top:
            lines.append(f"| `{prefix}` | {nbytes / 1024:.1f} KiB | {cnt} |")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--so", type=pathlib.Path, default=None, help="Path to built .so extension.")
    parser.add_argument("--wheel", type=pathlib.Path, default=None, help="Path to built .whl file.")
    parser.add_argument("--summary", type=pathlib.Path, default=None, help="Optional Markdown summary file.")
    parser.add_argument("--top", type=int, default=15, help="Number of top symbol prefixes to print.")
    parser.add_argument("--max-wheel-bytes", type=int, default=None, help="Fail if wheel exceeds this size.")
    parser.add_argument(
        "--max-rayon-syms",
        type=int,
        default=None,
        help="Fail if Rayon symbol count exceeds this cap or no defined symbols can be read.",
    )
    parser.add_argument(
        "--require-symbols",
        action="store_true",
        help="Fail if nm/llvm-nm is unavailable, exits non-zero, or returns zero defined symbols.",
    )
    args = parser.parse_args(argv)

    require_symbols = args.require_symbols or args.max_rayon_syms is not None
    sections = measure_sections(args.so) if args.so and args.so.is_file() else {}
    sym_error: str | None = None
    if args.so is not None and args.so.is_file():
        total_syms, rayon_syms, rayon_bytes, top, sym_error = _measure_symbols_checked(
            args.so, top_n=args.top
        )
    else:
        total_syms, rayon_syms, rayon_bytes, top = 0, 0, 0, []
        if require_symbols:
            if args.so is None:
                sym_error = "--so is required to verify symbol counts"
            else:
                sym_error = f"extension library not found: {args.so}"
    report = format_report(
        so_path=args.so,
        wheel_path=args.wheel,
        sections=sections,
        total_syms=total_syms,
        rayon_syms=rayon_syms,
        rayon_bytes=rayon_bytes,
        top=top,
        max_wheel_bytes=args.max_wheel_bytes,
        max_rayon_syms=args.max_rayon_syms,
    )
    print(report)
    if args.summary is not None:
        with args.summary.open("a", encoding="utf-8") as fh:
            fh.write(report)

    errors: list[str] = []
    if args.max_wheel_bytes is not None and args.wheel is not None and args.wheel.is_file():
        wsize = args.wheel.stat().st_size
        if wsize > args.max_wheel_bytes:
            errors.append(f"wheel size {wsize} exceeds cap {args.max_wheel_bytes}")
    if require_symbols and sym_error is not None:
        errors.append(sym_error)
    elif args.max_rayon_syms is not None and rayon_syms > args.max_rayon_syms:
        errors.append(f"Rayon symbol count {rayon_syms} exceeds cap {args.max_rayon_syms}")
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
