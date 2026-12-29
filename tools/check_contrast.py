#!/usr/bin/env python3
"""Verify WCAG 2.2 AA color contrast for SVG diagrams in ``assets/*.svg``.

Checks ``<text>`` and ``<tspan>`` fills against their enclosing SVG shape
backgrounds (normal text >= 4.5:1, large text >= 3.0:1).
"""

from __future__ import annotations

import argparse
import pathlib
import re
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

NORMAL_TEXT_MIN_RATIO = 4.5
LARGE_TEXT_MIN_RATIO = 3.0

RGBA = tuple[float, float, float, float]
RGB = tuple[float, float, float]

HEX_RE = re.compile(r"^#([0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")
RGBA_RE = re.compile(r"^rgba?\(\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)(?:\s*,\s*([0-9.]+))?\s*\)$")
TRANSLATE_RE = re.compile(r"translate\(\s*([-0-9.]+)(?:[\s,]+([-0-9.]+))?\s*\)")

NAMED_COLORS: dict[str, RGBA] = {
    "black": (0.0, 0.0, 0.0, 1.0),
    "white": (255.0, 255.0, 255.0, 1.0),
}


@dataclass(frozen=True)
class ContrastFailure:
    source: str
    label: str
    ratio: float
    minimum: float
    detail: str


@dataclass(frozen=True)
class SvgShape:
    kind: str  # "rect" | "circle"
    coords: tuple[float, float, float, float]
    color: RGBA


def parse_color(value: str) -> RGBA | None:
    """Parse an SVG hex, rgb()/rgba(), or supported named color string into (r, g, b, a)."""
    cleaned = value.strip()
    named = NAMED_COLORS.get(cleaned.lower())
    if named is not None:
        return named

    hex_match = HEX_RE.match(cleaned)
    if hex_match:
        digits = hex_match.group(1)
        if len(digits) == 3:
            r = int(digits[0] * 2, 16)
            g = int(digits[1] * 2, 16)
            b = int(digits[2] * 2, 16)
        else:
            r = int(digits[0:2], 16)
            g = int(digits[2:4], 16)
            b = int(digits[4:6], 16)
        return (float(r), float(g), float(b), 1.0)

    rgba_match = RGBA_RE.match(cleaned)
    if rgba_match:
        r_f = float(rgba_match.group(1))
        g_f = float(rgba_match.group(2))
        b_f = float(rgba_match.group(3))
        a_f = float(rgba_match.group(4)) if rgba_match.group(4) is not None else 1.0
        return (r_f, g_f, b_f, a_f)

    return None


def composite(fg: RGBA, bg: RGB) -> RGB:
    """Alpha-composite foreground RGBA over an opaque RGB background."""
    alpha = max(0.0, min(1.0, fg[3]))
    return (
        fg[0] * alpha + bg[0] * (1.0 - alpha),
        fg[1] * alpha + bg[1] * (1.0 - alpha),
        fg[2] * alpha + bg[2] * (1.0 - alpha),
    )


def relative_luminance(rgb: RGB) -> float:
    """Compute WCAG 2.2 relative luminance for an 8-bit sRGB color."""

    def linearize(channel: float) -> float:
        srgb = channel / 255.0
        if srgb <= 0.04045:
            return srgb / 12.92
        return float(((srgb + 0.055) / 1.055) ** 2.4)

    return 0.2126 * linearize(rgb[0]) + 0.7152 * linearize(rgb[1]) + 0.0722 * linearize(rgb[2])


def contrast_ratio(fg: RGB, bg: RGB) -> float:
    """Compute WCAG 2.2 contrast ratio between two opaque RGB colors."""
    lum1 = relative_luminance(fg)
    lum2 = relative_luminance(bg)
    hi = max(lum1, lum2)
    lo = min(lum1, lum2)
    return (hi + 0.05) / (lo + 0.05)


def _local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _parse_float(value: str | None, default: float = 0.0) -> float:
    if value is None:
        return default
    cleaned = value.strip().rstrip("pxpt%")
    try:
        return float(cleaned)
    except ValueError:
        return default


def _parse_translate(transform: str | None) -> tuple[float, float]:
    if not transform:
        return (0.0, 0.0)
    dx = 0.0
    dy = 0.0
    for match in TRANSLATE_RE.finditer(transform):
        dx += float(match.group(1))
        if match.group(2) is not None:
            dy += float(match.group(2))
    return (dx, dy)


def _background_at(x: float, y: float, shapes: list[SvgShape]) -> RGB:
    bg: RGB = (255.0, 255.0, 255.0)
    for shape in shapes:
        if shape.kind == "rect":
            rx, ry, rw, rh = shape.coords
            if rx <= x <= rx + rw and ry <= y <= ry + rh:
                bg = composite(shape.color, bg)
        elif shape.kind == "circle":
            cx, cy, r, _ = shape.coords
            if (x - cx) ** 2 + (y - cy) ** 2 <= r**2:
                bg = composite(shape.color, bg)
    return bg


def _min_ratio_for_font(font_size_px: float, font_weight: str | None) -> float:
    is_bold = font_weight in {"bold", "700", "800", "900"}
    if font_size_px >= 24.0 or (is_bold and font_size_px >= 18.66):
        return LARGE_TEXT_MIN_RATIO
    return NORMAL_TEXT_MIN_RATIO


def _format_rgb(rgb: RGB) -> str:
    return f"rgb({rgb[0]:.0f}, {rgb[1]:.0f}, {rgb[2]:.0f})"


def check_svg_text(source: str, svg_xml: str) -> list[ContrastFailure]:
    """Check WCAG AA contrast for every <text> and <tspan> in an SVG document."""
    root = ET.fromstring(svg_xml)
    shapes: list[SvgShape] = []
    failures: list[ContrastFailure] = []

    def walk(elem: ET.Element, tx: float, ty: float) -> None:
        edx, edy = _parse_translate(elem.attrib.get("transform"))
        cur_x = tx + edx
        cur_y = ty + edy
        tag = _local_tag(elem.tag)

        if tag == "rect":
            fill_str = elem.attrib.get("fill")
            if fill_str and not fill_str.startswith("url(") and fill_str != "none":
                parsed = parse_color(fill_str)
                if parsed is not None:
                    opacity = _parse_float(elem.attrib.get("fill-opacity"), 1.0)
                    color = (parsed[0], parsed[1], parsed[2], parsed[3] * opacity)
                    shapes.append(
                        SvgShape(
                            kind="rect",
                            coords=(
                                cur_x + _parse_float(elem.attrib.get("x")),
                                cur_y + _parse_float(elem.attrib.get("y")),
                                _parse_float(elem.attrib.get("width")),
                                _parse_float(elem.attrib.get("height")),
                            ),
                            color=color,
                        )
                    )
        elif tag == "circle":
            fill_str = elem.attrib.get("fill")
            if fill_str and not fill_str.startswith("url(") and fill_str != "none":
                parsed = parse_color(fill_str)
                if parsed is not None:
                    opacity = _parse_float(elem.attrib.get("fill-opacity"), 1.0)
                    color = (parsed[0], parsed[1], parsed[2], parsed[3] * opacity)
                    shapes.append(
                        SvgShape(
                            kind="circle",
                            coords=(
                                cur_x + _parse_float(elem.attrib.get("cx")),
                                cur_y + _parse_float(elem.attrib.get("cy")),
                                _parse_float(elem.attrib.get("r")),
                                0.0,
                            ),
                            color=color,
                        )
                    )
        elif tag == "text":
            x = cur_x + _parse_float(elem.attrib.get("x"))
            y = cur_y + _parse_float(elem.attrib.get("y"))
            base_size = _parse_float(elem.attrib.get("font-size"), 12.0)
            # Sample slightly above baseline (y - 0.35 * size) to land inside the glyph box
            sample_y = y - 0.35 * base_size
            bg_rgb = _background_at(x, sample_y, shapes)

            def check_segment(
                label_tag: str,
                raw_text: str | None,
                fill_str: str,
                font_size: float,
                font_weight: str | None,
            ) -> None:
                snippet = (raw_text or "").strip()
                if not snippet:
                    return
                if fill_str.strip().lower() == "none":
                    return
                minimum = _min_ratio_for_font(font_size, font_weight)
                fg = parse_color(fill_str)
                if fg is None:
                    failures.append(
                        ContrastFailure(
                            source=source,
                            label=f'<{label_tag} "{snippet[:40]}">',
                            ratio=0.0,
                            minimum=minimum,
                            detail=f"unparseable fill={fill_str!r}",
                        )
                    )
                    return
                eff_fg = composite(fg, bg_rgb)
                ratio = contrast_ratio(eff_fg, bg_rgb)
                if ratio < minimum:
                    failures.append(
                        ContrastFailure(
                            source=source,
                            label=f'<{label_tag} "{snippet[:40]}">',
                            ratio=ratio,
                            minimum=minimum,
                            detail=f"fill={fill_str} on {_format_rgb(bg_rgb)}",
                        )
                    )

            def walk_text(
                node: ET.Element,
                inherited_fill: str,
                inherited_size: float,
                inherited_weight: str | None,
            ) -> None:
                node_tag = _local_tag(node.tag)
                node_fill = node.attrib.get("fill", inherited_fill)
                node_size = _parse_float(node.attrib.get("font-size"), inherited_size)
                node_weight = node.attrib.get("font-weight", inherited_weight)

                check_segment(node_tag, node.text, node_fill, node_size, node_weight)

                for child in node:
                    if _local_tag(child.tag) == "tspan":
                        walk_text(child, node_fill, node_size, node_weight)
                    check_segment(node_tag, child.tail, node_fill, node_size, node_weight)

            walk_text(elem, "#000000", 12.0, None)
            return

        for child in elem:
            walk(child, cur_x, cur_y)

    walk(root, 0.0, 0.0)
    return failures


def run_repo_checks(repo_root: pathlib.Path) -> tuple[int, list[ContrastFailure]]:
    """Run WCAG AA contrast checks for all ``assets/*.svg`` diagrams."""
    checked = 0
    failures: list[ContrastFailure] = []

    assets_dir = repo_root / "assets"
    if assets_dir.is_dir():
        for svg_path in sorted(assets_dir.glob("*.svg")):
            checked += 1
            failures.extend(
                check_svg_text(
                    str(svg_path.relative_to(repo_root)),
                    svg_path.read_text(encoding="utf-8"),
                )
            )

    return checked, failures


def run_self_test() -> int:
    """Verify the checker detects low-contrast and unparseable SVG text fills."""
    bad_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="120" height="40">'
        '<rect x="0" y="0" width="120" height="40" fill="#ecfdf5"/>'
        '<text x="60" y="24" font-size="10" fill="#1B9E77">24.80x</text>'
        "</svg>"
    )
    if not check_svg_text("synthetic.svg", bad_svg):
        print("SELF-TEST FAIL: expected low-contrast SVG text to fail", file=sys.stderr)
        return 1

    nested_tspan_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="160" height="40">'
        '<rect x="0" y="0" width="160" height="40" fill="#ecfdf5"/>'
        '<text x="20" y="24" font-size="10" fill="#0f172a">'
        '<tspan>outer <tspan fill="#1B9E77">nested</tspan></tspan>'
        "</text>"
        "</svg>"
    )
    nested_failures = check_svg_text("synthetic-nested.svg", nested_tspan_svg)
    if not any("nested" in item.label for item in nested_failures):
        print("SELF-TEST FAIL: expected low-contrast nested <tspan> to fail", file=sys.stderr)
        return 1

    tail_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="160" height="40">'
        '<rect x="0" y="0" width="160" height="40" fill="#ecfdf5"/>'
        '<text x="20" y="24" font-size="10" fill="#1B9E77">'
        '<tspan fill="#0f172a">lead</tspan> trailing text'
        "</text>"
        "</svg>"
    )
    tail_failures = check_svg_text("synthetic-tail.svg", tail_svg)
    if not any("trailing text" in item.label for item in tail_failures):
        print("SELF-TEST FAIL: expected low-contrast <tspan> tail text to fail", file=sys.stderr)
        return 1

    unparseable_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="160" height="40">'
        '<rect x="0" y="0" width="160" height="40" fill="#ffffff"/>'
        '<text x="20" y="24" font-size="10" fill="#12345">bad hex</text>'
        '<text x="80" y="24" font-size="10" fill="chartreuse">unknown</text>'
        "</svg>"
    )
    unparseable_failures = check_svg_text("synthetic-unparseable.svg", unparseable_svg)
    if len(unparseable_failures) != 2:
        print("SELF-TEST FAIL: expected unparseable fills to fail", file=sys.stderr)
        return 1

    good_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="160" height="40">'
        '<rect x="0" y="0" width="160" height="40" fill="#ecfdf5"/>'
        '<text x="20" y="24" font-size="10" fill="#117A5C">24.80x</text>'
        '<text x="80" y="24" font-size="10" fill="black">'
        '<tspan>ok <tspan fill="#0f172a">inner</tspan></tspan> tail'
        "</text>"
        "</svg>"
    )
    if check_svg_text("synthetic-good.svg", good_svg):
        print("SELF-TEST FAIL: expected compliant SVG text to pass", file=sys.stderr)
        return 1

    print("CONTRAST_SELF_TEST_OK")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify WCAG 2.2 AA color contrast for SVG assets.")
    parser.add_argument(
        "--root",
        type=pathlib.Path,
        default=REPO_ROOT,
        help="Repository root directory (default: parent of tools/).",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in unit self-tests verifying failure on sub-4.5:1 inputs.",
    )
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    checked, failures = run_repo_checks(args.root.resolve())
    if checked == 0:
        print(f"CONTRAST_CHECK_ERROR: no SVG targets found under {args.root}", file=sys.stderr)
        return 1

    if failures:
        print(f"CONTRAST_CHECK_FAILED ({len(failures)} violations):", file=sys.stderr)
        for item in failures:
            print(
                f"  - {item.source} :: {item.label} -> {item.ratio:.2f}:1 "
                f"(min {item.minimum:.1f}:1) [{item.detail}]",
                file=sys.stderr,
            )
        return 1

    print(f"CONTRAST_CHECK_OK (files={checked}, violations=0)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
