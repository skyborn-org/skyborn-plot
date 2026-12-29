#!/usr/bin/env python3
"""Generate theme-aware WCAG-compliant SVG palettes for skyborn-plot diagrams.

Injects embedded CSS custom properties supporting light default (>= 4.5:1 AA),
dark mode (``prefers-color-scheme: dark``, >= 4.5:1 AA), and high-contrast mode
(``prefers-contrast: more`` in light and dark, >= 7:1 AAA), while preserving
WCAG AA light-mode fallback ``fill`` / ``stroke`` attributes for static SVG
proxies that strip ``<style>`` blocks.
"""

from __future__ import annotations

import argparse
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = REPO_ROOT / "assets"
TARGET_SVGS = (
    "skyborn_plot_benchmark.svg",
    "skyborn_plot_pipeline.svg",
    "skyborn_plot_ref_length_px.svg",
)

SVG_NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", SVG_NS)

# Accessible light-mode fallback hex replacements (used when CSS is stripped).
FALLBACK_COLOR_MAP: dict[str, str] = {
    "#1B9E77": "#117A5C",
    "#1b9e77": "#117A5C",
    "#D95F02": "#B34D00",
    "#d95f02": "#B34D00",
    "#2E86AB": "#1F6B8C",
    "#2e86ab": "#1F6B8C",
}

# Map canonical lowercase hex -> semantic token suffix.
FILL_TOKEN_MAP: dict[str, str] = {
    "#ffffff": "card",
    "#f8fafc": "surface",
    "#0f172a": "ink",
    "#000000": "ink-strong",
    "#334155": "muted",
    "#475569": "subtle",
    "#64748b": "subtle",
    "#1d4e89": "primary",
    "#1f6b8c": "info",
    "#e0f2fe": "info-bg",
    "#117a5c": "success",
    "#ecfdf5": "success-bg",
    "#b34d00": "warn",
    "#fff7ed": "warn-bg",
}

STROKE_TOKEN_MAP: dict[str, str] = {
    "#cbd5e1": "border",
    "#e2e8f0": "border-subtle",
    "#94a3b8": "axis",
    "#64748b": "slate",
    "#334155": "muted",
    "#1d4e89": "primary",
    "#1f6b8c": "info",
    "#117a5c": "success",
    "#b34d00": "warn",
    "#fed7aa": "warn-border",
}

STOP_CLASS_MAP: dict[tuple[str, str], str] = {
    ("rust-plot-grad", "0%"): "s-grad-rust-0",
    ("rust-plot-grad", "100%"): "s-grad-rust-1",
    ("legacy-plot-grad", "0%"): "s-grad-legacy-0",
    ("legacy-plot-grad", "100%"): "s-grad-legacy-1",
}

EMBEDDED_CSS = """
:root {
  --svg-bg: #ffffff;
  --svg-surface: #f8fafc;
  --svg-card: #ffffff;
  --svg-ink: #0f172a;
  --svg-ink-strong: #000000;
  --svg-muted: #334155;
  --svg-subtle: #475569;
  --svg-border: #cbd5e1;
  --svg-border-subtle: #e2e8f0;
  --svg-axis: #94a3b8;
  --svg-slate: #64748b;
  --svg-primary: #1D4E89;
  --svg-info: #1F6B8C;
  --svg-info-bg: #e0f2fe;
  --svg-success: #117A5C;
  --svg-success-bg: #ecfdf5;
  --svg-warn: #B34D00;
  --svg-warn-bg: #fff7ed;
  --svg-warn-border: #fed7aa;
  --svg-on-accent: #ffffff;
  --svg-grad-rust-0: #1F6B8C;
  --svg-grad-rust-1: #1D4E89;
  --svg-grad-legacy-0: #cbd5e1;
  --svg-grad-legacy-1: #94a3b8;
}
@media (prefers-color-scheme: dark) {
  :root {
    --svg-bg: #0d1117;
    --svg-surface: #161b22;
    --svg-card: #1f2630;
    --svg-ink: #f0f6fc;
    --svg-ink-strong: #ffffff;
    --svg-muted: #d0d7de;
    --svg-subtle: #9fb0c4;
    --svg-border: #30363d;
    --svg-border-subtle: #30363d;
    --svg-axis: #8b949e;
    --svg-slate: #8b949e;
    --svg-primary: #79c0ff;
    --svg-info: #7dd3fc;
    --svg-info-bg: #0c2d48;
    --svg-success: #56d364;
    --svg-success-bg: #0d2b1d;
    --svg-warn: #ffa657;
    --svg-warn-bg: #311b08;
    --svg-warn-border: #7a3e0d;
    --svg-on-accent: #0d1117;
    --svg-grad-rust-0: #7dd3fc;
    --svg-grad-rust-1: #58a6ff;
    --svg-grad-legacy-0: #6e7681;
    --svg-grad-legacy-1: #484f58;
  }
}
@media (prefers-contrast: more) {
  :root {
    --svg-bg: #ffffff;
    --svg-surface: #ffffff;
    --svg-card: #ffffff;
    --svg-ink: #000000;
    --svg-ink-strong: #000000;
    --svg-muted: #1a1a1a;
    --svg-subtle: #333333;
    --svg-border: #000000;
    --svg-border-subtle: #000000;
    --svg-axis: #000000;
    --svg-slate: #1a1a1a;
    --svg-primary: #003366;
    --svg-info: #004466;
    --svg-info-bg: #e6f4fa;
    --svg-success: #005a3c;
    --svg-success-bg: #e6f4ef;
    --svg-warn: #7a3000;
    --svg-warn-bg: #fff2e6;
    --svg-warn-border: #7a3000;
    --svg-on-accent: #ffffff;
    --svg-grad-rust-0: #004466;
    --svg-grad-rust-1: #003366;
    --svg-grad-legacy-0: #595959;
    --svg-grad-legacy-1: #333333;
  }
}
@media (prefers-color-scheme: dark) and (prefers-contrast: more) {
  :root {
    --svg-bg: #000000;
    --svg-surface: #000000;
    --svg-card: #0a0a0a;
    --svg-ink: #ffffff;
    --svg-ink-strong: #ffffff;
    --svg-muted: #f0f0f0;
    --svg-subtle: #d4d4d8;
    --svg-border: #ffffff;
    --svg-border-subtle: #ffffff;
    --svg-axis: #ffffff;
    --svg-slate: #d4d4d8;
    --svg-primary: #93c5fd;
    --svg-info: #7dd3fc;
    --svg-info-bg: #062136;
    --svg-success: #6ee7b7;
    --svg-success-bg: #06281c;
    --svg-warn: #fdba74;
    --svg-warn-bg: #2e1500;
    --svg-warn-border: #fdba74;
    --svg-on-accent: #000000;
    --svg-grad-rust-0: #7dd3fc;
    --svg-grad-rust-1: #93c5fd;
    --svg-grad-legacy-0: #a1a1aa;
    --svg-grad-legacy-1: #71717a;
  }
}
.f-bg { fill: var(--svg-bg); }
.f-surface { fill: var(--svg-surface); }
.f-card { fill: var(--svg-card); }
.f-ink { fill: var(--svg-ink); }
.f-ink-strong { fill: var(--svg-ink-strong); }
.f-muted { fill: var(--svg-muted); }
.f-subtle { fill: var(--svg-subtle); }
.f-primary { fill: var(--svg-primary); }
.f-info { fill: var(--svg-info); }
.f-info-bg { fill: var(--svg-info-bg); }
.f-success { fill: var(--svg-success); }
.f-success-bg { fill: var(--svg-success-bg); }
.f-warn { fill: var(--svg-warn); }
.f-warn-bg { fill: var(--svg-warn-bg); }
.f-on-accent { fill: var(--svg-on-accent); }
.k-border { stroke: var(--svg-border); }
.k-border-subtle { stroke: var(--svg-border-subtle); }
.k-axis { stroke: var(--svg-axis); }
.k-slate { stroke: var(--svg-slate); }
.k-muted { stroke: var(--svg-muted); }
.k-primary { stroke: var(--svg-primary); }
.k-info { stroke: var(--svg-info); }
.k-success { stroke: var(--svg-success); }
.k-warn { stroke: var(--svg-warn); }
.k-warn-border { stroke: var(--svg-warn-border); }
.s-grad-rust-0 { stop-color: var(--svg-grad-rust-0); }
.s-grad-rust-1 { stop-color: var(--svg-grad-rust-1); }
.s-grad-legacy-0 { stop-color: var(--svg-grad-legacy-0); }
.s-grad-legacy-1 { stop-color: var(--svg-grad-legacy-1); }
""".strip()


def _local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _normalize_fallback(color: str) -> str:
    return FALLBACK_COLOR_MAP.get(color, color)


def _apply_theme_to_element(
    elem: ET.Element,
    *,
    is_root_bg: bool,
    parent_grad_id: str | None,
) -> None:
    tag = _local_tag(elem.tag)
    classes: list[str] = []

    if tag == "stop":
        stop_color = elem.get("stop-color")
        if stop_color:
            elem.set("stop-color", _normalize_fallback(stop_color))
        offset = elem.get("offset", "")
        if parent_grad_id and (parent_grad_id, offset) in STOP_CLASS_MAP:
            classes.append(STOP_CLASS_MAP[(parent_grad_id, offset)])
    else:
        fill = elem.get("fill")
        if fill and fill.startswith("#"):
            updated_fill = _normalize_fallback(fill)
            # Upgrade borderline #64748b text labels to #475569 for strong light contrast.
            if tag in {"text", "tspan"} and updated_fill.lower() == "#64748b":
                updated_fill = "#475569"
            elem.set("fill", updated_fill)
            lower_fill = updated_fill.lower()
            if is_root_bg and lower_fill == "#ffffff":
                classes.append("f-bg")
            elif tag in {"text", "tspan"} and lower_fill == "#ffffff":
                classes.append("f-on-accent")
            elif lower_fill in FILL_TOKEN_MAP:
                classes.append(f"f-{FILL_TOKEN_MAP[lower_fill]}")

        stroke = elem.get("stroke")
        if stroke and stroke.startswith("#"):
            updated_stroke = _normalize_fallback(stroke)
            elem.set("stroke", updated_stroke)
            lower_stroke = updated_stroke.lower()
            if lower_stroke in STROKE_TOKEN_MAP:
                classes.append(f"k-{STROKE_TOKEN_MAP[lower_stroke]}")

    if classes:
        elem.set("class", " ".join(classes))
    elif "class" in elem.attrib:
        del elem.attrib["class"]

    next_grad_id = elem.get("id") if tag == "linearGradient" else parent_grad_id
    for child in elem:
        _apply_theme_to_element(child, is_root_bg=False, parent_grad_id=next_grad_id)


def transform_svg_text(svg_text: str) -> str:
    """Return themed SVG XML text (idempotent)."""
    root = ET.fromstring(svg_text)

    # Remove any previously injected theme <style> block so runs are idempotent.
    for child in list(root):
        if _local_tag(child.tag) == "style" and child.get("id") == "skyborn-theme":
            root.remove(child)

    # Mark the full-bleed background rect as f-bg; theme all descendants.
    seen_bg_rect = False
    for child in root:
        tag = _local_tag(child.tag)
        is_bg = not seen_bg_rect and tag == "rect" and child.get("x") == "0" and child.get("y") == "0"
        if is_bg:
            seen_bg_rect = True
        _apply_theme_to_element(child, is_root_bg=is_bg, parent_grad_id=None)

    # Insert <style id="skyborn-theme"> right after <title> (or at index 0).
    style_elem = ET.Element(f"{{{SVG_NS}}}style", {"id": "skyborn-theme"})
    style_elem.text = "\n" + EMBEDDED_CSS + "\n  "
    insert_idx = 0
    for idx, child in enumerate(root):
        if _local_tag(child.tag) == "title":
            insert_idx = idx + 1
            break
    root.insert(insert_idx, style_elem)

    ET.indent(root, space="  ")
    serialized = ET.tostring(root, encoding="unicode")
    # Preserve clean CSS indentation inside <style> and XML declaration.
    serialized = re.sub(r" +(?=\n)", "", serialized)
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + serialized + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify SVGs match generated output without modifying files.",
    )
    args = parser.parse_args(argv)

    drifted: list[str] = []
    for name in TARGET_SVGS:
        svg_path = ASSETS_DIR / name
        original = svg_path.read_text(encoding="utf-8")
        updated = transform_svg_text(original)
        if original != updated:
            if args.check:
                drifted.append(name)
            else:
                svg_path.write_text(updated, encoding="utf-8")
                print(f"updated {svg_path.relative_to(REPO_ROOT)}")
        else:
            print(f"ok      {svg_path.relative_to(REPO_ROOT)}")

    if drifted:
        print(
            "ERROR: SVG files out of sync with generate_themed_svgs.py: " + ", ".join(drifted),
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
