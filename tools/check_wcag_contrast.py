#!/usr/bin/env python3
"""Verify WCAG contrast ratios and theme CSS for skyborn-plot SVG diagrams."""

from __future__ import annotations

import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = REPO_ROOT / "assets"
GENERATOR_PATH = Path(__file__).resolve().parent / "generate_themed_svgs.py"
TARGET_SVGS = (
    "skyborn_plot_benchmark.svg",
    "skyborn_plot_pipeline.svg",
    "skyborn_plot_ref_length_px.svg",
)

RGB = tuple[float, float, float]

_HEX_RE = re.compile(r"^#([0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")
_DECL_RE = re.compile(r"(--svg-[a-z0-9-]+)\s*:\s*(#[0-9a-fA-F]{3,6})\s*;")
_FORBIDDEN_TEXT_FILLS = {"#1b9e77", "#d95f02", "#2e86ab"}


def _parse_hex(color: str) -> RGB:
    m = _HEX_RE.match(color.strip())
    if not m:
        raise ValueError(f"Invalid hex color: {color!r}")
    h = m.group(1)
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0)


def _linearize(channel: float) -> float:
    return channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4


def _luminance(rgb: RGB) -> float:
    return 0.2126 * _linearize(rgb[0]) + 0.7152 * _linearize(rgb[1]) + 0.0722 * _linearize(rgb[2])


def contrast_ratio(fg_hex: str, bg_hex: str) -> float:
    """Compute WCAG 2.2 contrast ratio between two opaque hex colors."""
    l1 = _luminance(_parse_hex(fg_hex))
    l2 = _luminance(_parse_hex(bg_hex))
    hi, lo = (l1, l2) if l1 >= l2 else (l2, l1)
    return (hi + 0.05) / (lo + 0.05)


def _parse_svg_palettes(css_text: str) -> dict[str, dict[str, str]]:
    """Extract light, dark, hc_light, and hc_dark token maps from embedded SVG CSS."""
    palettes: dict[str, dict[str, str]] = {
        "light": {},
        "dark": {},
        "hc_light": {},
        "hc_dark": {},
    }

    def _extract_vars(block: str) -> dict[str, str]:
        return {m.group(1): m.group(2) for m in _DECL_RE.finditer(block)}

    # Base :root block appears before the first @media query.
    first_media = css_text.find("@media")
    base_css = css_text[:first_media] if first_media != -1 else css_text
    palettes["light"] = _extract_vars(base_css)

    media_re = re.compile(r"@media\s*([^{]+)\{([^{}]*\{[^{}]*\}[^{}]*)\}", re.DOTALL)
    for m in media_re.finditer(css_text):
        cond = " ".join(m.group(1).split())
        body = m.group(2)
        if "prefers-color-scheme: dark" in cond and "prefers-contrast: more" in cond:
            palettes["hc_dark"] = _extract_vars(body)
        elif "prefers-color-scheme: dark" in cond:
            palettes["dark"] = _extract_vars(body)
        elif "prefers-contrast: more" in cond:
            palettes["hc_light"] = _extract_vars(body)
    return palettes


def _check_palette_contrast(svg_name: str, mode: str, tokens: dict[str, str], min_ratio: float) -> list[str]:
    failures: list[str] = []
    if not tokens:
        return [f"{svg_name}: missing CSS palette block for mode {mode!r}"]

    pairs: list[tuple[str, str]] = [
        ("--svg-ink", "--svg-bg"),
        ("--svg-ink", "--svg-surface"),
        ("--svg-ink", "--svg-card"),
        ("--svg-ink-strong", "--svg-surface"),
        ("--svg-muted", "--svg-surface"),
        ("--svg-muted", "--svg-card"),
        ("--svg-subtle", "--svg-surface"),
        ("--svg-subtle", "--svg-card"),
        ("--svg-primary", "--svg-surface"),
        ("--svg-primary", "--svg-card"),
        ("--svg-primary", "--svg-info-bg"),
        ("--svg-info", "--svg-surface"),
        ("--svg-info", "--svg-card"),
        ("--svg-info", "--svg-info-bg"),
        ("--svg-success", "--svg-surface"),
        ("--svg-success", "--svg-card"),
        ("--svg-success", "--svg-success-bg"),
        ("--svg-warn", "--svg-surface"),
        ("--svg-warn", "--svg-card"),
        ("--svg-warn", "--svg-warn-bg"),
        ("--svg-on-accent", "--svg-primary"),
        ("--svg-on-accent", "--svg-info"),
        ("--svg-on-accent", "--svg-success"),
        ("--svg-on-accent", "--svg-warn"),
    ]
    for fg_key, bg_key in pairs:
        ratio = contrast_ratio(tokens[fg_key], tokens[bg_key])
        if ratio < min_ratio:
            failures.append(
                f"{svg_name} [{mode}]: {fg_key} ({tokens[fg_key]}) on {bg_key} ({tokens[bg_key]}) = "
                f"{ratio:.2f}:1 < {min_ratio:.1f}:1"
            )
    return failures


def _check_svg_file(svg_path: Path) -> list[str]:
    failures: list[str] = []
    svg_text = svg_path.read_text(encoding="utf-8")
    name = svg_path.name

    root = ET.fromstring(svg_text)

    # 1. Verify no forbidden legacy low-contrast text fills remain.
    style_text = ""
    for elem in root.iter():
        tag = elem.tag.rsplit("}", 1)[-1]
        if tag == "style" and elem.get("id") == "skyborn-theme":
            style_text = elem.text or ""
        if tag in {"text", "tspan"}:
            fill = (elem.get("fill") or "").lower()
            if fill in _FORBIDDEN_TEXT_FILLS:
                failures.append(f"{name}: forbidden low-contrast fallback text fill {fill!r}")

    if not style_text:
        return [*failures, f"{name}: missing <style id='skyborn-theme'> block"]

    # 3. Verify all 4 CSS palettes meet WCAG AA (>= 4.5:1) / AAA (>= 7.0:1).
    palettes = _parse_svg_palettes(style_text)
    failures.extend(_check_palette_contrast(name, "light", palettes["light"], 4.5))
    failures.extend(_check_palette_contrast(name, "dark", palettes["dark"], 4.5))
    failures.extend(_check_palette_contrast(name, "hc_light", palettes["hc_light"], 7.0))
    failures.extend(_check_palette_contrast(name, "hc_dark", palettes["hc_dark"], 7.0))
    return failures


def main() -> int:
    failures: list[str] = []
    sync_proc = subprocess.run(
        [sys.executable, "-B", str(GENERATOR_PATH), "--check"],
        capture_output=True,
        text=True,
        check=False,
    )
    if sync_proc.returncode != 0:
        detail = (sync_proc.stderr or sync_proc.stdout).strip()
        failures.append(detail or "SVGs out of sync with tools/generate_themed_svgs.py")

    for name in TARGET_SVGS:
        svg_path = ASSETS_DIR / name
        if not svg_path.is_file():
            failures.append(f"missing {svg_path}")
            continue
        failures.extend(_check_svg_file(svg_path))

    if failures:
        for msg in failures:
            print(f"FAIL: {msg}", file=sys.stderr)
        return 1

    print(
        f"OK: verified {len(TARGET_SVGS)} skyborn-plot SVGs "
        "(light/dark >= 4.5:1, prefers-contrast: more >= 7.0:1, generator synced)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
