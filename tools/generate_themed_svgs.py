#!/usr/bin/env python3
"""Generate theme-aware WCAG-compliant SVG palettes for skyborn-plot diagrams.

Injects a minimal, per-SVG ``<style id="skyborn-theme">`` stylesheet supporting
dark mode (``prefers-color-scheme: dark``, >= 4.5:1 AA) and high-contrast mode
(``prefers-contrast: more`` in light and dark, >= 7:1 AAA), while preserving
WCAG AA light-mode fallback ``fill`` / ``stroke`` / ``stop-color`` attributes
for static SVG proxies that strip ``<style>`` blocks.
"""

from __future__ import annotations

import argparse
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = REPO_ROOT / "assets"

SVG_NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", SVG_NS)

INLINE_TEXT_TAGS = frozenset({"text", "tspan", "style"})

NAMED_COLOR_HEX: dict[str, str] = {
    "black": "#000000",
    "white": "#ffffff",
}

# Accessible light-mode fallback hex replacements (used when CSS is stripped).
FALLBACK_COLOR_MAP: dict[str, str] = {
    "#1B9E77": "#117A5C",
    "#1b9e77": "#117A5C",
    "#D95F02": "#B34D00",
    "#d95f02": "#B34D00",
    "#2E86AB": "#1F6B8C",
    "#2e86ab": "#1F6B8C",
}

# Canonical lowercase hex -> (dark, hc_light, hc_dark) override colors for fill.
FILL_PALETTE: dict[str, tuple[str, str, str]] = {
    "#ffffff": ("#1f2630", "#fff", "#0a0a0a"),
    "#f8fafc": ("#161b22", "#fff", "#000"),
    "#0f172a": ("#f0f6fc", "#000", "#fff"),
    "#000000": ("#fff", "#000", "#fff"),
    "#334155": ("#d0d7de", "#1a1a1a", "#f0f0f0"),
    "#475569": ("#9fb0c4", "#333", "#d4d4d8"),
    "#64748b": ("#9fb0c4", "#333", "#d4d4d8"),
    "#1d4e89": ("#79c0ff", "#003366", "#93c5fd"),
    "#1f6b8c": ("#7dd3fc", "#004466", "#7dd3fc"),
    "#e0f2fe": ("#0c2d48", "#e6f4fa", "#062136"),
    "#117a5c": ("#56d364", "#005a3c", "#6ee7b7"),
    "#ecfdf5": ("#0d2b1d", "#e6f4ef", "#06281c"),
    "#b34d00": ("#ffa657", "#7a3000", "#fdba74"),
    "#fff7ed": ("#311b08", "#fff2e6", "#2e1500"),
}

ROOT_BG_PALETTE: tuple[str, str, str] = ("#0d1117", "#fff", "#000")
ON_ACCENT_PALETTE: tuple[str, str, str] = ("#0d1117", "#fff", "#000")

# Canonical lowercase hex -> (dark, hc_light, hc_dark) override colors for stroke.
STROKE_PALETTE: dict[str, tuple[str, str, str]] = {
    "#cbd5e1": ("#30363d", "#000", "#fff"),
    "#e2e8f0": ("#30363d", "#000", "#fff"),
    "#94a3b8": ("#8b949e", "#000", "#fff"),
    "#64748b": ("#8b949e", "#1a1a1a", "#d4d4d8"),
    "#334155": ("#d0d7de", "#1a1a1a", "#f0f0f0"),
    "#1d4e89": ("#79c0ff", "#003366", "#93c5fd"),
    "#1f6b8c": ("#7dd3fc", "#004466", "#7dd3fc"),
    "#117a5c": ("#56d364", "#005a3c", "#6ee7b7"),
    "#b34d00": ("#ffa657", "#7a3000", "#fdba74"),
    "#fed7aa": ("#7a3e0d", "#7a3000", "#fdba74"),
}

STOP_PALETTE: dict[tuple[str, str], tuple[str, str, str]] = {
    ("rust-plot-grad", "0%"): ("#7dd3fc", "#004466", "#7dd3fc"),
    ("rust-plot-grad", "100%"): ("#58a6ff", "#003366", "#93c5fd"),
    ("legacy-plot-grad", "0%"): ("#94a3b8", "#595959", "#a1a1aa"),
    ("legacy-plot-grad", "100%"): ("#7d8590", "#333", "#71717a"),
}


def discover_target_svgs(repo_root: Path = REPO_ROOT) -> list[Path]:
    """Return sorted list of tracked SVG diagram assets under ``assets/*.svg``."""
    assets_dir = repo_root / "assets"
    if not assets_dir.is_dir():
        return []
    return sorted(assets_dir.glob("*.svg"))


def _local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _normalize_fallback(color: str) -> str:
    return FALLBACK_COLOR_MAP.get(color, color)


def _canonical_hex(color: str) -> str | None:
    stripped = color.strip()
    lowered = stripped.lower()
    if lowered in NAMED_COLOR_HEX:
        return NAMED_COLOR_HEX[lowered]
    if re.fullmatch(r"#[0-9a-f]{3}", lowered):
        return "#" + "".join(ch * 2 for ch in lowered[1:])
    if re.fullmatch(r"#[0-9a-f]{6}", lowered):
        return lowered
    return None


def _group_rules(entries: list[tuple[str, str, str]]) -> str:
    """Group (selector, property, value) tuples sharing (property, value) into compact CSS."""
    grouped: dict[tuple[str, str], list[str]] = {}
    for selector, prop, val in entries:
        key = (prop, val)
        bucket = grouped.setdefault(key, [])
        if selector not in bucket:
            bucket.append(selector)
    return "".join(f"{','.join(sels)}{{{prop}:{val}}}" for (prop, val), sels in grouped.items())


def _build_minimal_css(
    *,
    has_root_bg: bool,
    used_fills: list[tuple[str, str]],
    used_white_text: list[tuple[str, str]],
    used_strokes: list[tuple[str, str]],
    used_stops: list[tuple[str, str]],
) -> str:
    """Build compact per-SVG CSS rules covering dark, hc_light, and hc_dark modes."""
    dark_rules: list[tuple[str, str, str]] = []
    hc_light_rules: list[tuple[str, str, str]] = []
    hc_dark_rules: list[tuple[str, str, str]] = []

    for raw_fill, canon in used_fills:
        palette = FILL_PALETTE.get(canon)
        if palette is None:
            continue
        dark_c, hc_l_c, hc_d_c = palette
        sel = f'[fill="{raw_fill}"]'
        dark_rules.append((sel, "fill", dark_c))
        if _canonical_hex(hc_l_c) != canon:
            hc_light_rules.append((sel, "fill", hc_l_c))
        hc_dark_rules.append((sel, "fill", hc_d_c))

    if has_root_bg:
        dark_c, hc_l_c, hc_d_c = ROOT_BG_PALETTE
        sel = 'rect[x="0"][y="0"]'
        dark_rules.append((sel, "fill", dark_c))
        if _canonical_hex(hc_l_c) != "#ffffff":
            hc_light_rules.append((sel, "fill", hc_l_c))
        hc_dark_rules.append((sel, "fill", hc_d_c))

    for tag, raw_fill in used_white_text:
        dark_c, hc_l_c, hc_d_c = ON_ACCENT_PALETTE
        sel = f'{tag}[fill="{raw_fill}"]'
        dark_rules.append((sel, "fill", dark_c))
        if _canonical_hex(hc_l_c) != "#ffffff":
            hc_light_rules.append((sel, "fill", hc_l_c))
        hc_dark_rules.append((sel, "fill", hc_d_c))

    for raw_stroke, canon in used_strokes:
        palette = STROKE_PALETTE.get(canon)
        if palette is None:
            continue
        dark_c, hc_l_c, hc_d_c = palette
        sel = f'[stroke="{raw_stroke}"]'
        dark_rules.append((sel, "stroke", dark_c))
        if _canonical_hex(hc_l_c) != canon:
            hc_light_rules.append((sel, "stroke", hc_l_c))
        hc_dark_rules.append((sel, "stroke", hc_d_c))

    for grad_id, offset in used_stops:
        palette = STOP_PALETTE.get((grad_id, offset))
        if palette is None:
            continue
        dark_c, hc_l_c, hc_d_c = palette
        sel = f'#{grad_id} stop[offset="{offset}"]'
        dark_rules.append((sel, "stop-color", dark_c))
        hc_light_rules.append((sel, "stop-color", hc_l_c))
        hc_dark_rules.append((sel, "stop-color", hc_d_c))

    return "\n".join(
        (
            f"@media (prefers-color-scheme:dark){{{_group_rules(dark_rules)}}}",
            f"@media (prefers-contrast:more){{{_group_rules(hc_light_rules)}}}",
            f"@media (prefers-color-scheme:dark) and (prefers-contrast:more){{{_group_rules(hc_dark_rules)}}}",
        )
    )


def _normalize_and_collect(
    elem: ET.Element,
    *,
    is_root_bg: bool,
    parent_grad_id: str | None,
    used_fills: list[tuple[str, str]],
    used_white_text: list[tuple[str, str]],
    used_strokes: list[tuple[str, str]],
    used_stops: list[tuple[str, str]],
) -> bool:
    """Normalize accessible light fallback colors and record used theme selectors."""
    tag = _local_tag(elem.tag)
    has_root_bg = False

    if tag == "stop":
        stop_color = elem.get("stop-color")
        if stop_color:
            updated_stop = _normalize_fallback(stop_color)
            if updated_stop != stop_color:
                elem.set("stop-color", updated_stop)
        offset = elem.get("offset", "")
        if parent_grad_id and (parent_grad_id, offset) in STOP_PALETTE:
            pair = (parent_grad_id, offset)
            if pair not in used_stops:
                used_stops.append(pair)
    else:
        fill = elem.get("fill")
        if fill:
            updated_fill = _normalize_fallback(fill)
            canon_fill = _canonical_hex(updated_fill)
            # Upgrade borderline #64748b text labels to #475569 for strong light contrast.
            if tag in {"text", "tspan"} and canon_fill == "#64748b":
                updated_fill = "#475569"
                canon_fill = "#475569"
            # Normalize named colors ("black"/"white") to canonical hex for consistent selectors.
            if updated_fill.strip().lower() in NAMED_COLOR_HEX and canon_fill is not None:
                updated_fill = canon_fill
            if updated_fill != fill:
                elem.set("fill", updated_fill)
            if canon_fill is not None:
                if is_root_bg and canon_fill == "#ffffff":
                    has_root_bg = True
                elif tag in {"text", "tspan"} and canon_fill == "#ffffff":
                    pair_wt = (tag, updated_fill)
                    if pair_wt not in used_white_text:
                        used_white_text.append(pair_wt)
                elif canon_fill in FILL_PALETTE:
                    pair_f = (updated_fill, canon_fill)
                    if pair_f not in used_fills:
                        used_fills.append(pair_f)

        stroke = elem.get("stroke")
        if stroke:
            updated_stroke = _normalize_fallback(stroke)
            canon_stroke = _canonical_hex(updated_stroke)
            if updated_stroke.strip().lower() in NAMED_COLOR_HEX and canon_stroke is not None:
                updated_stroke = canon_stroke
            if updated_stroke != stroke:
                elem.set("stroke", updated_stroke)
            if canon_stroke is not None and canon_stroke in STROKE_PALETTE:
                pair_s = (updated_stroke, canon_stroke)
                if pair_s not in used_strokes:
                    used_strokes.append(pair_s)

    next_grad_id = elem.get("id") if tag == "linearGradient" else parent_grad_id
    for child in elem:
        if _normalize_and_collect(
            child,
            is_root_bg=False,
            parent_grad_id=next_grad_id,
            used_fills=used_fills,
            used_white_text=used_white_text,
            used_strokes=used_strokes,
            used_stops=used_stops,
        ):
            has_root_bg = True
    return has_root_bg


def _indent_svg(elem: ET.Element, level: int = 0, space: str = "  ") -> None:
    """Indent container elements while preserving inline <text>/<tspan>/<style> verbatim."""
    if _local_tag(elem.tag) in INLINE_TEXT_TAGS:
        return
    children = list(elem)
    if not children:
        return

    indent = "\n" + space * level
    child_indent = "\n" + space * (level + 1)
    if not elem.text or not elem.text.strip():
        elem.text = child_indent
    for idx, child in enumerate(children):
        _indent_svg(child, level + 1, space)
        if not child.tail or not child.tail.strip():
            child.tail = child_indent if idx < len(children) - 1 else indent


def transform_svg_text(svg_text: str) -> str:
    """Return themed SVG XML text (idempotent, minimal CSS, lossless inline text)."""
    root = ET.fromstring(svg_text)

    # Remove any previously injected theme <style> block so runs are idempotent.
    for child in list(root):
        if _local_tag(child.tag) == "style" and child.get("id") == "skyborn-theme":
            root.remove(child)

    used_fills: list[tuple[str, str]] = []
    used_white_text: list[tuple[str, str]] = []
    used_strokes: list[tuple[str, str]] = []
    used_stops: list[tuple[str, str]] = []
    has_root_bg = False

    seen_bg_rect = False
    for child in root:
        tag = _local_tag(child.tag)
        is_bg = not seen_bg_rect and tag == "rect" and child.get("x") == "0" and child.get("y") == "0"
        if is_bg:
            seen_bg_rect = True
        if _normalize_and_collect(
            child,
            is_root_bg=is_bg,
            parent_grad_id=None,
            used_fills=used_fills,
            used_white_text=used_white_text,
            used_strokes=used_strokes,
            used_stops=used_stops,
        ):
            has_root_bg = True

    style_elem = ET.Element(f"{{{SVG_NS}}}style", {"id": "skyborn-theme"})
    style_elem.text = (
        "\n"
        + _build_minimal_css(
            has_root_bg=has_root_bg,
            used_fills=used_fills,
            used_white_text=used_white_text,
            used_strokes=used_strokes,
            used_stops=used_stops,
        )
        + "\n"
    )
    insert_idx = 0
    for idx, child in enumerate(root):
        if _local_tag(child.tag) in {"title", "desc"}:
            insert_idx = idx + 1
        elif insert_idx > 0:
            break
    root.insert(insert_idx, style_elem)

    _indent_svg(root, level=0, space="  ")
    serialized = ET.tostring(root, encoding="unicode")
    serialized = re.sub(r" +(?=\n)", "", serialized)
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + serialized + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify SVGs match generated output without modifying files.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=REPO_ROOT,
        help="Repository root directory (default: parent of tools/).",
    )
    args = parser.parse_args(argv)

    repo_root = args.root.resolve()
    drifted: list[str] = []
    for svg_path in discover_target_svgs(repo_root):
        original = svg_path.read_text(encoding="utf-8")
        updated = transform_svg_text(original)
        if original != updated:
            if args.check:
                drifted.append(svg_path.name)
            else:
                svg_path.write_text(updated, encoding="utf-8")
                print(f"updated {svg_path.relative_to(repo_root)}")
        else:
            print(f"ok      {svg_path.relative_to(repo_root)}")

    if drifted:
        print(
            "ERROR: SVG files out of sync with generate_themed_svgs.py: " + ", ".join(drifted),
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
