#!/usr/bin/env python3
"""Verify WCAG 2.2 AA & AAA color contrast and theme sync for ``assets/*.svg``.

Checks every ``<text>`` and ``<tspan>`` element against its enclosing SVG shape
backgrounds across all five rendering modes:
- ``fallback`` (literal XML attributes when ``<style>`` is stripped, AA >= 4.5:1)
- ``light`` (CSS light mode, AA >= 4.5:1)
- ``dark`` (``prefers-color-scheme: dark``, AA >= 4.5:1)
- ``hc_light`` (``prefers-contrast: more``, AAA >= 7.0:1)
- ``hc_dark`` (``prefers-color-scheme: dark`` + ``prefers-contrast: more``, AAA >= 7.0:1)

Also verifies in-process synchronization with ``tools/generate_themed_svgs.py``,
absence of dead CSS selectors in ``<style id="skyborn-theme">``, and verbatim
inline ``<text>``/``<tspan>`` whitespace integrity.
"""

from __future__ import annotations

import argparse
import importlib.util
import pathlib
import re
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from html.parser import HTMLParser
from types import ModuleType

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

NORMAL_AA_MIN_RATIO = 4.5
LARGE_AA_MIN_RATIO = 3.0
NON_TEXT_AA_MIN_RATIO = 3.0
NORMAL_AAA_MIN_RATIO = 7.0
LARGE_AAA_MIN_RATIO = 4.5

# Backward-compatible aliases.
NORMAL_TEXT_MIN_RATIO = NORMAL_AA_MIN_RATIO
LARGE_TEXT_MIN_RATIO = LARGE_AA_MIN_RATIO

RGBA = tuple[float, float, float, float]
RGB = tuple[float, float, float]

HEX_RE = re.compile(r"^#([0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")
RGBA_RE = re.compile(r"^rgba?\(\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)(?:\s*,\s*([0-9.]+))?\s*\)$")
TRANSLATE_RE = re.compile(r"translate\(\s*([-0-9.]+)(?:[\s,]+([-0-9.]+))?\s*\)")
COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
VAR_REF_RE = re.compile(r"^var\(\s*(--[a-zA-Z0-9_-]+)\s*\)$")
URL_REF_RE = re.compile(r"^url\(\s*#([a-zA-Z0-9_-]+)\s*\)$")
ATTR_PRED_RE = re.compile(r'\[([a-zA-Z0-9_-]+)="([^"]*)"\]')
SIMPLE_SEL_RE = re.compile(
    r"^(?:#(?P<id>[a-zA-Z0-9_-]+))?"
    r"(?P<tag>[a-zA-Z][a-zA-Z0-9_-]*)?"
    r"(?P<classes>(?:\.[a-zA-Z0-9_-]+)*)"
    r'(?P<attrs>(?:\[[a-zA-Z0-9_-]+="[^"]*"\])*)'
    r"(?P<pseudo>:[a-zA-Z0-9_-]+)?$"
)

FORBIDDEN_FALLBACK_TEXT_FILLS = frozenset({"#1b9e77", "#d95f02", "#2e86ab"})

NAMED_COLORS: dict[str, RGBA] = {
    "black": (0.0, 0.0, 0.0, 1.0),
    "white": (255.0, 255.0, 255.0, 1.0),
}

THEME_MODES: tuple[tuple[str, bool], ...] = (
    ("light", False),
    ("dark", False),
    ("hc_light", True),
    ("hc_dark", True),
)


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


@dataclass(frozen=True)
class SimpleSelector:
    req_id: str | None
    req_tag: str | None
    req_classes: tuple[str, ...]
    req_attrs: tuple[tuple[str, str], ...]
    pseudo: str | None


@dataclass(frozen=True)
class CssRule:
    media: str | None
    selector: str
    combinator: str  # "single" | "child" | "descendant"
    parts: tuple[SimpleSelector, ...]
    specificity: tuple[int, int, int]
    order: int
    declarations: dict[str, str]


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


def _background_at(x: float, y: float, shapes: list[SvgShape], canvas_bg: RGB) -> RGB:
    bg: RGB = canvas_bg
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


def _min_ratio_for_font(font_size_px: float, font_weight: str | None, *, high_contrast: bool) -> float:
    is_bold = font_weight in {"bold", "700", "800", "900"}
    is_large = font_size_px >= 24.0 or (is_bold and font_size_px >= 18.66)
    if high_contrast:
        return LARGE_AAA_MIN_RATIO if is_large else NORMAL_AAA_MIN_RATIO
    return LARGE_AA_MIN_RATIO if is_large else NORMAL_AA_MIN_RATIO


def _format_rgb(rgb: RGB) -> str:
    return f"rgb({rgb[0]:.0f}, {rgb[1]:.0f}, {rgb[2]:.0f})"


def _media_matches_mode(media: str | None, mode: str) -> bool:
    if media is None:
        return True
    cond = " ".join(media.lower().split())
    has_dark = "prefers-color-scheme:dark" in cond or "prefers-color-scheme: dark" in cond
    has_hc = "prefers-contrast:more" in cond or "prefers-contrast: more" in cond
    if has_dark and has_hc:
        return mode == "hc_dark"
    if has_dark:
        return mode in {"dark", "hc_dark"}
    if has_hc:
        return mode in {"hc_light", "hc_dark"}
    return False


def _compile_simple_selector(part: str) -> SimpleSelector | None:
    m = SIMPLE_SEL_RE.match(part.strip())
    if not m:
        return None
    classes_raw = m.group("classes")
    classes = tuple(c for c in classes_raw.split(".") if c) if classes_raw else ()
    attrs_raw = m.group("attrs")
    attrs = tuple(ATTR_PRED_RE.findall(attrs_raw)) if attrs_raw else ()
    return SimpleSelector(
        req_id=m.group("id"),
        req_tag=m.group("tag"),
        req_classes=classes,
        req_attrs=attrs,
        pseudo=m.group("pseudo"),
    )


def _compile_selector(selector: str) -> tuple[str, tuple[SimpleSelector, ...], tuple[int, int, int]]:
    sel = selector.strip()
    if ">" in sel:
        raw_parts = [p.strip() for p in sel.split(">") if p.strip()]
        combinator = "child"
    else:
        raw_parts = sel.split()
        combinator = "single" if len(raw_parts) == 1 else "descendant"

    compiled: list[SimpleSelector] = []
    ids = 0
    attrs_classes = 0
    tags = 0
    for part in raw_parts:
        s = _compile_simple_selector(part)
        if s is None:
            return (combinator, (), (0, 0, 0))
        compiled.append(s)
        if s.req_id:
            ids += 1
        if s.req_tag:
            tags += 1
        attrs_classes += len(s.req_classes) + len(s.req_attrs) + (1 if s.pseudo else 0)
    return (combinator, tuple(compiled), (ids, attrs_classes, tags))


def _parse_css_rules(css_text: str) -> list[CssRule]:
    """Parse flat and @media-nested CSS rules from an SVG ``<style>`` block."""
    clean = COMMENT_RE.sub("", css_text)
    rules: list[CssRule] = []
    order = 0

    def _walk_css(text: str, media: str | None) -> None:
        nonlocal order
        pos = 0
        length = len(text)
        while pos < length:
            brace = text.find("{", pos)
            if brace == -1:
                break
            header = " ".join(text[pos:brace].split())
            depth = 0
            end = brace
            while end < length:
                if text[end] == "{":
                    depth += 1
                elif text[end] == "}":
                    depth -= 1
                    if depth == 0:
                        break
                end += 1
            body = text[brace + 1 : end]
            pos = end + 1
            if header.startswith("@media"):
                _walk_css(body, header)
                continue
            decls: dict[str, str] = {}
            for chunk in body.split(";"):
                if ":" not in chunk:
                    continue
                prop, val = chunk.split(":", 1)
                prop = prop.strip()
                val = val.strip()
                if prop and val:
                    decls[prop] = val
            if not decls:
                continue
            for sel in header.split(","):
                sel_clean = sel.strip()
                if not sel_clean:
                    continue
                combinator, parts, specificity = _compile_selector(sel_clean)
                rules.append(
                    CssRule(
                        media=media,
                        selector=sel_clean,
                        combinator=combinator,
                        parts=parts,
                        specificity=specificity,
                        order=order,
                        declarations=decls,
                    )
                )
                order += 1

    _walk_css(clean, None)
    return rules


def _match_simple_selector(
    compiled: SimpleSelector,
    elem: ET.Element,
    *,
    elem_tag: str,
    is_first_of_type: bool,
) -> bool:
    if compiled.req_tag is not None and elem_tag != compiled.req_tag:
        return False
    if compiled.req_id is not None and elem.attrib.get("id") != compiled.req_id:
        return False
    if compiled.req_attrs:
        attrib = elem.attrib
        for attr_name, attr_val in compiled.req_attrs:
            if attrib.get(attr_name) != attr_val:
                return False
    if compiled.req_classes:
        elem_classes = elem.attrib.get("class", "").split()
        for cls in compiled.req_classes:
            if cls not in elem_classes:
                return False
    if compiled.pseudo == ":first-of-type" and not is_first_of_type:
        return False
    if compiled.pseudo == ":root":
        return elem_tag == "svg"
    return True


def _rule_matches_element(
    rule: CssRule,
    ancestors: list[tuple[ET.Element, str, bool]],
    elem: ET.Element,
    *,
    elem_tag: str,
    is_first_of_type: bool,
) -> bool:
    """Match a pre-compiled simple, child (``>``), or descendant rule against ``elem``."""
    parts = rule.parts
    if not parts:
        return False
    if rule.combinator == "single":
        return _match_simple_selector(parts[0], elem, elem_tag=elem_tag, is_first_of_type=is_first_of_type)
    if rule.combinator == "child":
        if len(parts) != 2 or not ancestors:
            return False
        if not _match_simple_selector(parts[1], elem, elem_tag=elem_tag, is_first_of_type=is_first_of_type):
            return False
        parent_elem, parent_tag, parent_first = ancestors[-1]
        return _match_simple_selector(
            parts[0], parent_elem, elem_tag=parent_tag, is_first_of_type=parent_first
        )
    if not _match_simple_selector(parts[-1], elem, elem_tag=elem_tag, is_first_of_type=is_first_of_type):
        return False
    idx = len(parts) - 2
    for anc_elem, anc_tag, anc_first in reversed(ancestors):
        if _match_simple_selector(parts[idx], anc_elem, elem_tag=anc_tag, is_first_of_type=anc_first):
            idx -= 1
            if idx < 0:
                return True
    return False


def _resolve_custom_vars(rules: list[CssRule], mode: str) -> dict[str, str]:
    """Resolve ``:root`` CSS custom properties active for ``mode``."""
    resolved: dict[str, str] = {}
    for rule in rules:
        if rule.selector == ":root" and _media_matches_mode(rule.media, mode):
            for prop, val in rule.declarations.items():
                if prop.startswith("--"):
                    resolved[prop] = val
    return resolved


def _resolve_element_prop(
    prop: str,
    active_rules: list[CssRule],
    custom_vars: dict[str, str],
    ancestors: list[tuple[ET.Element, str, bool]],
    elem: ET.Element,
    *,
    elem_tag: str,
    is_first_of_type: bool,
) -> tuple[str | None, str | None]:
    """Return ``(resolved_value, missing_var_name)`` for a CSS property on ``elem``."""
    best: tuple[tuple[int, int, int], int, str] | None = None
    for rule in active_rules:
        if _rule_matches_element(rule, ancestors, elem, elem_tag=elem_tag, is_first_of_type=is_first_of_type):
            candidate = (rule.specificity, rule.order, rule.declarations[prop])
            if best is None or (candidate[0], candidate[1]) > (best[0], best[1]):
                best = candidate
    if best is None:
        return (None, None)
    raw_val = best[2]
    var_match = VAR_REF_RE.match(raw_val)
    if var_match:
        var_name = var_match.group(1)
        resolved_val = custom_vars.get(var_name)
        if resolved_val is None:
            return (None, var_name)
        return (resolved_val, None)
    return (raw_val, None)


def _check_inline_text_whitespace(source: str, root: ET.Element) -> list[ContrastFailure]:
    """Ensure ``<text>`` / ``<tspan>`` inline content has no injected indentation newlines."""
    failures: list[ContrastFailure] = []
    for elem in root.iter():
        tag = _local_tag(elem.tag)
        if tag != "text":
            continue
        children = list(elem)
        if not children:
            continue
        has_injected_ws = bool(elem.text and "\n" in elem.text)
        for child in children:
            if (child.text and "\n" in child.text) or (child.tail and "\n" in child.tail):
                has_injected_ws = True
                break
        if has_injected_ws:
            snippet = "".join(elem.itertext()).strip().replace("\n", " ")[:48]
            failures.append(
                ContrastFailure(
                    source=source,
                    label=f'<text "{snippet}">',
                    ratio=0.0,
                    minimum=NORMAL_AA_MIN_RATIO,
                    detail="Injected newline/indentation inside inline <text>/<tspan> corrupts spacing",
                )
            )
    return failures


def _check_unused_css_selectors(source: str, root: ET.Element, rules: list[CssRule]) -> list[ContrastFailure]:
    """Ensure every non-:root selector in ``<style id="skyborn-theme">`` matches an SVG element."""
    unique_rules: list[CssRule] = []
    seen_sels: set[str] = set()
    for rule in rules:
        if rule.selector == ":root" or rule.selector in seen_sels:
            continue
        seen_sels.add(rule.selector)
        unique_rules.append(rule)

    remaining = list(unique_rules)

    def walk(
        elem: ET.Element, elem_tag: str, ancestors: list[tuple[ET.Element, str, bool]], is_first: bool
    ) -> None:
        if not remaining:
            return
        remaining[:] = [
            rule
            for rule in remaining
            if not _rule_matches_element(rule, ancestors, elem, elem_tag=elem_tag, is_first_of_type=is_first)
        ]
        if not remaining:
            return
        seen_tags: set[str] = set()
        next_ancestors = [*ancestors, (elem, elem_tag, is_first)]
        for child in elem:
            ctag = _local_tag(child.tag)
            child_first = ctag not in seen_tags
            seen_tags.add(ctag)
            walk(child, ctag, next_ancestors, child_first)

    walk(root, _local_tag(root.tag), [], True)

    return [
        ContrastFailure(
            source=source,
            label=f"unused CSS selector {rule.selector}",
            ratio=0.0,
            minimum=NORMAL_AA_MIN_RATIO,
            detail="Remove dead theme CSS rule not matching any element in this SVG",
        )
        for rule in remaining
    ]


def _check_svg_semantics(source: str, root: ET.Element) -> list[ContrastFailure]:
    """Validate WCAG 2.2 SC 1.1.1 SVG semantics: role='img', aria-labelledby, <title>, and <desc>."""
    failures: list[ContrastFailure] = []

    if root.attrib.get("role", "").strip() != "img":
        failures.append(
            ContrastFailure(
                source=source,
                label='<svg role="img">',
                ratio=0.0,
                minimum=NON_TEXT_AA_MIN_RATIO,
                detail='Root <svg> must declare role="img"',
            )
        )

    elements_by_id: dict[str, ET.Element] = {}
    for elem in root.iter():
        elem_id = elem.attrib.get("id", "").strip()
        if elem_id:
            elements_by_id[elem_id] = elem

    labelled_by = root.attrib.get("aria-labelledby", "").split()
    if not labelled_by:
        failures.append(
            ContrastFailure(
                source=source,
                label="<svg aria-labelledby>",
                ratio=0.0,
                minimum=NON_TEXT_AA_MIN_RATIO,
                detail="Root <svg> must declare non-empty aria-labelledby referencing <title> and <desc>",
            )
        )
    else:
        for ref_id in labelled_by:
            target = elements_by_id.get(ref_id)
            if target is None:
                failures.append(
                    ContrastFailure(
                        source=source,
                        label="<svg aria-labelledby>",
                        ratio=0.0,
                        minimum=NON_TEXT_AA_MIN_RATIO,
                        detail=f"aria-labelledby references missing id {ref_id!r}",
                    )
                )
            elif not "".join(target.itertext()).strip():
                failures.append(
                    ContrastFailure(
                        source=source,
                        label=f"<{_local_tag(target.tag)} id={ref_id!r}>",
                        ratio=0.0,
                        minimum=NON_TEXT_AA_MIN_RATIO,
                        detail=f"aria-labelledby target {ref_id!r} must have non-empty text",
                    )
                )

    for required_tag in ("title", "desc"):
        matched_elem = next((child for child in root if _local_tag(child.tag) == required_tag), None)
        if matched_elem is None or not "".join(matched_elem.itertext()).strip():
            failures.append(
                ContrastFailure(
                    source=source,
                    label=f"<{required_tag}>",
                    ratio=0.0,
                    minimum=NON_TEXT_AA_MIN_RATIO,
                    detail=f"Root <svg> must contain a non-empty <{required_tag}> element",
                )
            )

    return failures


def _collect_linear_gradients(
    root: ET.Element,
    *,
    active_stop_rules: list[CssRule],
    custom_vars: dict[str, str],
) -> dict[str, list[tuple[str, str | None, str | None, float]]]:
    """Resolve ``<linearGradient>`` stop colors and opacities for the active mode."""
    gradients: dict[str, list[tuple[str, str | None, str | None, float]]] = {}

    def walk_defs(
        elem: ET.Element,
        elem_tag: str,
        ancestors: list[tuple[ET.Element, str, bool]],
        is_first: bool,
    ) -> None:
        next_ancestors = [*ancestors, (elem, elem_tag, is_first)]
        if elem_tag == "linearGradient":
            grad_id = elem.attrib.get("id", "").strip()
            if grad_id:
                stops: list[tuple[str, str | None, str | None, float]] = []
                seen_stop = False
                for child in elem:
                    if _local_tag(child.tag) != "stop":
                        continue
                    stop_first = not seen_stop
                    seen_stop = True
                    offset = child.attrib.get("offset", "")
                    stop_opacity = _parse_float(child.attrib.get("stop-opacity"), 1.0)
                    resolved_color: str | None = None
                    missing_var: str | None = None
                    if active_stop_rules:
                        css_val, missing_var = _resolve_element_prop(
                            "stop-color",
                            active_stop_rules,
                            custom_vars,
                            next_ancestors,
                            child,
                            elem_tag="stop",
                            is_first_of_type=stop_first,
                        )
                        if css_val is not None:
                            resolved_color = css_val
                    if missing_var is None and resolved_color is None:
                        resolved_color = child.attrib.get("stop-color", "#000000")
                    stops.append((offset, resolved_color, missing_var, stop_opacity))
                gradients[grad_id] = stops
            return

        seen_tags: set[str] = set()
        for child in elem:
            ctag = _local_tag(child.tag)
            child_first = ctag not in seen_tags
            seen_tags.add(ctag)
            walk_defs(child, ctag, next_ancestors, child_first)

    walk_defs(root, _local_tag(root.tag), [], True)
    return gradients


def _check_svg_mode(
    source: str,
    root: ET.Element,
    *,
    mode: str,
    high_contrast: bool,
    rules: list[CssRule],
) -> list[ContrastFailure]:
    """Check WCAG contrast for every ``<text>``, ``<tspan>``, and gradient ``<rect>`` in one mode."""
    shapes: list[SvgShape] = []
    failures: list[ContrastFailure] = []
    custom_vars = _resolve_custom_vars(rules, mode) if mode != "fallback" else {}
    active_fill_rules = (
        [
            r
            for r in rules
            if r.selector != ":root" and "fill" in r.declarations and _media_matches_mode(r.media, mode)
        ]
        if mode != "fallback"
        else []
    )
    active_stop_rules = (
        [
            r
            for r in rules
            if r.selector != ":root" and "stop-color" in r.declarations and _media_matches_mode(r.media, mode)
        ]
        if mode != "fallback"
        else []
    )
    gradients = _collect_linear_gradients(
        root,
        active_stop_rules=active_stop_rules,
        custom_vars=custom_vars,
    )
    default_canvas: RGB = (0.0, 0.0, 0.0) if mode in {"dark", "hc_dark"} else (255.0, 255.0, 255.0)

    def resolve_fill(
        elem: ET.Element,
        elem_tag: str,
        ancestors: list[tuple[ET.Element, str, bool]],
        is_first: bool,
        *,
        inherited: str | None,
    ) -> tuple[str | None, str | None]:
        if active_fill_rules:
            css_val, missing_var = _resolve_element_prop(
                "fill",
                active_fill_rules,
                custom_vars,
                ancestors,
                elem,
                elem_tag=elem_tag,
                is_first_of_type=is_first,
            )
            if missing_var is not None:
                return (None, missing_var)
            if css_val is not None:
                return (css_val, None)
        attr_val = elem.attrib.get("fill")
        if attr_val is not None:
            return (attr_val, None)
        return (inherited, None)

    def walk(
        elem: ET.Element,
        tag: str,
        tx: float,
        ty: float,
        ancestors: list[tuple[ET.Element, str, bool]],
        is_first: bool,
    ) -> None:
        edx, edy = _parse_translate(elem.attrib.get("transform"))
        cur_x = tx + edx
        cur_y = ty + edy

        if tag == "rect":
            fill_str, missing_var = resolve_fill(elem, tag, ancestors, is_first, inherited=None)
            if missing_var is not None:
                failures.append(
                    ContrastFailure(
                        source=source,
                        label=f"[{mode}] <rect>",
                        ratio=0.0,
                        minimum=NORMAL_AAA_MIN_RATIO if high_contrast else NORMAL_AA_MIN_RATIO,
                        detail=f"Missing CSS custom property {missing_var!r}",
                    )
                )
            elif fill_str and fill_str.startswith("url("):
                url_match = URL_REF_RE.match(fill_str.strip())
                if url_match is not None:
                    grad_id = url_match.group(1)
                    rx = cur_x + _parse_float(elem.attrib.get("x"))
                    ry = cur_y + _parse_float(elem.attrib.get("y"))
                    rw = _parse_float(elem.attrib.get("width"))
                    rh = _parse_float(elem.attrib.get("height"))
                    bg_rgb = _background_at(rx + rw / 2.0, ry + rh / 2.0, shapes, default_canvas)
                    rect_opacity = _parse_float(elem.attrib.get("fill-opacity"), 1.0)
                    prefix = f"[{mode}] " if mode != "fallback" else ""
                    stops = gradients.get(grad_id)
                    if not stops:
                        failures.append(
                            ContrastFailure(
                                source=source,
                                label=f'{prefix}<rect fill="url(#{grad_id})">',
                                ratio=0.0,
                                minimum=NON_TEXT_AA_MIN_RATIO,
                                detail=f"Unresolved or empty <linearGradient id={grad_id!r}>",
                            )
                        )
                    else:
                        for offset, stop_color_str, stop_missing_var, stop_opacity in stops:
                            stop_label = f'{prefix}<rect fill="url(#{grad_id})" stop="{offset}">'
                            if stop_missing_var is not None:
                                failures.append(
                                    ContrastFailure(
                                        source=source,
                                        label=stop_label,
                                        ratio=0.0,
                                        minimum=NON_TEXT_AA_MIN_RATIO,
                                        detail=f"Missing CSS custom property {stop_missing_var!r}",
                                    )
                                )
                                continue
                            parsed_stop = parse_color(stop_color_str or "")
                            if parsed_stop is None:
                                failures.append(
                                    ContrastFailure(
                                        source=source,
                                        label=stop_label,
                                        ratio=0.0,
                                        minimum=NON_TEXT_AA_MIN_RATIO,
                                        detail=f"unparseable stop-color={stop_color_str!r}",
                                    )
                                )
                                continue
                            eff_stop = composite(
                                (
                                    parsed_stop[0],
                                    parsed_stop[1],
                                    parsed_stop[2],
                                    parsed_stop[3] * stop_opacity * rect_opacity,
                                ),
                                bg_rgb,
                            )
                            ratio = contrast_ratio(eff_stop, bg_rgb)
                            if ratio < NON_TEXT_AA_MIN_RATIO:
                                failures.append(
                                    ContrastFailure(
                                        source=source,
                                        label=stop_label,
                                        ratio=ratio,
                                        minimum=NON_TEXT_AA_MIN_RATIO,
                                        detail=f"stop-color={stop_color_str} on {_format_rgb(bg_rgb)}",
                                    )
                                )
            elif fill_str and fill_str != "none":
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
            fill_str, missing_var = resolve_fill(elem, tag, ancestors, is_first, inherited=None)
            if missing_var is not None:
                failures.append(
                    ContrastFailure(
                        source=source,
                        label=f"[{mode}] <circle>",
                        ratio=0.0,
                        minimum=NORMAL_AAA_MIN_RATIO if high_contrast else NORMAL_AA_MIN_RATIO,
                        detail=f"Missing CSS custom property {missing_var!r}",
                    )
                )
            elif fill_str and not fill_str.startswith("url(") and fill_str != "none":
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
            sample_y = y - 0.35 * base_size
            bg_rgb = _background_at(x, sample_y, shapes, default_canvas)

            def check_segment(
                label_tag: str,
                raw_text: str | None,
                fill_str: str | None,
                missing_var: str | None,
                font_size: float,
                font_weight: str | None,
            ) -> None:
                snippet = (raw_text or "").strip()
                if not snippet:
                    return
                minimum = _min_ratio_for_font(font_size, font_weight, high_contrast=high_contrast)
                prefix = f"[{mode}] " if mode != "fallback" else ""
                if missing_var is not None:
                    failures.append(
                        ContrastFailure(
                            source=source,
                            label=f'{prefix}<{label_tag} "{snippet[:40]}">',
                            ratio=0.0,
                            minimum=minimum,
                            detail=f"Missing CSS custom property {missing_var!r}",
                        )
                    )
                    return
                eff_fill_str = fill_str if fill_str is not None else "#000000"
                if eff_fill_str.strip().lower() == "none":
                    return
                fg = parse_color(eff_fill_str)
                if fg is None:
                    failures.append(
                        ContrastFailure(
                            source=source,
                            label=f'{prefix}<{label_tag} "{snippet[:40]}">',
                            ratio=0.0,
                            minimum=minimum,
                            detail=f"unparseable fill={eff_fill_str!r}",
                        )
                    )
                    return
                eff_fg = composite(fg, bg_rgb)
                ratio = contrast_ratio(eff_fg, bg_rgb)
                if ratio < minimum:
                    failures.append(
                        ContrastFailure(
                            source=source,
                            label=f'{prefix}<{label_tag} "{snippet[:40]}">',
                            ratio=ratio,
                            minimum=minimum,
                            detail=f"fill={eff_fill_str} on {_format_rgb(bg_rgb)}",
                        )
                    )

            def walk_text(
                node: ET.Element,
                node_tag: str,
                node_ancestors: list[tuple[ET.Element, str, bool]],
                node_first: bool,
                inherited_fill: str,
                inherited_size: float,
                inherited_weight: str | None,
            ) -> None:
                if mode == "fallback":
                    raw_attr_fill = (node.attrib.get("fill") or "").strip().lower()
                    if raw_attr_fill in FORBIDDEN_FALLBACK_TEXT_FILLS:
                        failures.append(
                            ContrastFailure(
                                source=source,
                                label=f'<{node_tag} "{(node.text or "").strip()[:40]}">',
                                ratio=0.0,
                                minimum=NORMAL_AA_MIN_RATIO,
                                detail=f"Forbidden legacy low-contrast fallback fill {raw_attr_fill!r}",
                            )
                        )
                resolved_fill, missing_var = resolve_fill(
                    node,
                    node_tag,
                    node_ancestors,
                    node_first,
                    inherited=inherited_fill,
                )
                node_fill = resolved_fill if resolved_fill is not None else inherited_fill
                node_size = _parse_float(node.attrib.get("font-size"), inherited_size)
                node_weight = node.attrib.get("font-weight", inherited_weight)

                check_segment(node_tag, node.text, resolved_fill, missing_var, node_size, node_weight)

                seen_child_tags: set[str] = set()
                child_ancestors = [*node_ancestors, (node, node_tag, node_first)]
                for child in node:
                    ctag = _local_tag(child.tag)
                    cfirst = ctag not in seen_child_tags
                    seen_child_tags.add(ctag)
                    if ctag == "tspan":
                        walk_text(child, ctag, child_ancestors, cfirst, node_fill, node_size, node_weight)
                    check_segment(node_tag, child.tail, resolved_fill, missing_var, node_size, node_weight)

            walk_text(elem, tag, ancestors, is_first, "#000000", 12.0, None)
            return

        seen_tags: set[str] = set()
        next_ancestors = [*ancestors, (elem, tag, is_first)]
        for child in elem:
            ctag = _local_tag(child.tag)
            child_first = ctag not in seen_tags
            seen_tags.add(ctag)
            walk(child, ctag, cur_x, cur_y, next_ancestors, child_first)

    walk(root, _local_tag(root.tag), 0.0, 0.0, [], True)
    return failures


def check_svg_text(
    source: str,
    svg_xml: str,
    *,
    require_theme_style: bool = False,
    require_semantics: bool = False,
) -> list[ContrastFailure]:
    """Check WCAG contrast and optional accessibility semantics for an SVG document."""
    root = ET.fromstring(svg_xml)
    failures: list[ContrastFailure] = []

    if require_semantics:
        failures.extend(_check_svg_semantics(source, root))

    style_text = ""
    for elem in root.iter():
        if _local_tag(elem.tag) == "style" and elem.get("id") == "skyborn-theme":
            style_text = elem.text or ""
            break

    # Always verify literal XML fallback attributes (static proxy compatibility).
    failures.extend(_check_svg_mode(source, root, mode="fallback", high_contrast=False, rules=[]))
    failures.extend(_check_inline_text_whitespace(source, root))

    if not style_text:
        if require_theme_style:
            failures.append(
                ContrastFailure(
                    source=source,
                    label='<style id="skyborn-theme">',
                    ratio=0.0,
                    minimum=NORMAL_AA_MIN_RATIO,
                    detail="Missing embedded <style id='skyborn-theme'> stylesheet",
                )
            )
        return failures

    rules = _parse_css_rules(style_text)
    if require_theme_style:
        for req_mode in ("dark", "hc_light", "hc_dark"):
            has_mode_rules = any(
                r.media is not None and _media_matches_mode(r.media, req_mode) for r in rules
            )
            if not has_mode_rules:
                failures.append(
                    ContrastFailure(
                        source=source,
                        label=f"[{req_mode}] @media rules",
                        ratio=0.0,
                        minimum=NORMAL_AAA_MIN_RATIO if req_mode.startswith("hc_") else NORMAL_AA_MIN_RATIO,
                        detail=f"Missing @media theme rules for mode {req_mode!r}",
                    )
                )
        failures.extend(_check_unused_css_selectors(source, root, rules))

    for mode, is_hc in THEME_MODES:
        failures.extend(_check_svg_mode(source, root, mode=mode, high_contrast=is_hc, rules=rules))

    return failures


def _load_svg_generator(repo_root: pathlib.Path) -> ModuleType | None:
    """Import ``tools/generate_themed_svgs.py`` in-process (zero subprocess overhead)."""
    gen_path = repo_root / "tools" / "generate_themed_svgs.py"
    if not gen_path.is_file():
        return None
    mod_name = "_skyborn_generate_themed_svgs"
    existing = sys.modules.get(mod_name)
    if existing is not None and getattr(existing, "__file__", None) == str(gen_path):
        return existing
    spec = importlib.util.spec_from_file_location(mod_name, gen_path)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


VAR_IN_DECL_RE = re.compile(r"var\(\s*(--[a-zA-Z0-9_-]+)\s*\)")

_DOCS_TEXT_TOKEN_PAIRS: tuple[tuple[str, str], ...] = (
    ("--ink", "--bg"),
    ("--ink", "--bg-raised"),
    ("--ink", "--code-bg"),
    ("--ink-strong", "--bg"),
    ("--ink-strong", "--bg-raised"),
    ("--muted", "--bg"),
    ("--muted", "--bg-raised"),
    ("--faint", "--bg"),
    ("--faint", "--bg-raised"),
    ("--app-ink", "--bg"),
    ("--app-ink", "--bg-raised"),
    ("--invert-fg", "--invert-bg"),
)

_DOCS_CONTROL_TOKEN_PAIRS: tuple[tuple[str, str], ...] = (
    ("--line-control", "--bg"),
    ("--line-control", "--bg-raised"),
)


class _DocsHtmlInspector(HTMLParser):
    """Collect inline styles and WCAG markup invariants from ``docs/index.html``."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.style_blocks: list[str] = []
        self._in_style = False
        self._style_chunks: list[str] = []
        self.scroll_regions: list[tuple[str, dict[str, str]]] = []
        self.theme_toggle: dict[str, str] | None = None
        self.tables: list[dict[str, object]] = []
        self._table_stack: list[dict[str, object]] = []
        self._in_caption = False
        self._caption_chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag_l = tag.lower()
        attr_map = {k.lower(): (v if v is not None else "") for k, v in attrs}
        if tag_l == "style":
            self._in_style = True
            self._style_chunks = []
            return
        if tag_l == "pre" or (tag_l == "div" and "table-wrap" in attr_map.get("class", "").split()):
            self.scroll_regions.append((tag_l, attr_map))
        if attr_map.get("id") == "theme-toggle":
            self.theme_toggle = attr_map
        if tag_l == "table":
            entry: dict[str, object] = {"caption": "", "th_scopes": []}
            self.tables.append(entry)
            self._table_stack.append(entry)
        elif tag_l == "caption" and self._table_stack:
            self._in_caption = True
            self._caption_chunks = []
        elif tag_l == "th" and self._table_stack:
            scopes = self._table_stack[-1]["th_scopes"]
            if isinstance(scopes, list):
                scopes.append(attr_map.get("scope", ""))

    def handle_endtag(self, tag: str) -> None:
        tag_l = tag.lower()
        if tag_l == "style" and self._in_style:
            self.style_blocks.append("".join(self._style_chunks))
            self._in_style = False
            self._style_chunks = []
        elif tag_l == "caption" and self._in_caption:
            if self._table_stack:
                self._table_stack[-1]["caption"] = "".join(self._caption_chunks).strip()
            self._in_caption = False
            self._caption_chunks = []
        elif tag_l == "table" and self._table_stack:
            self._table_stack.pop()

    def handle_data(self, data: str) -> None:
        if self._in_style:
            self._style_chunks.append(data)
        if self._in_caption:
            self._caption_chunks.append(data)


def _extract_docs_theme_tokens(rules: list[CssRule]) -> tuple[dict[str, str], dict[str, str]]:
    """Extract light and dark CSS custom property maps from parsed HTML ``<style>`` rules."""
    light_tokens: dict[str, str] = {}
    dark_tokens: dict[str, str] = {}
    for rule in rules:
        if rule.media is not None:
            continue
        if rule.selector in {":root", '[data-theme="light"]'}:
            for prop, val in rule.declarations.items():
                if prop.startswith("--"):
                    light_tokens[prop] = val
        elif rule.selector == '[data-theme="dark"]':
            for prop, val in rule.declarations.items():
                if prop.startswith("--"):
                    dark_tokens[prop] = val
    return light_tokens, dark_tokens


def _resolve_docs_token_color(
    raw: str,
    tokens: dict[str, str],
) -> tuple[RGBA | None, str]:
    """Resolve a CSS color or ``var(--token)`` expression against ``tokens``."""
    cleaned = raw.strip()
    var_match = VAR_REF_RE.match(cleaned)
    if var_match:
        tok = var_match.group(1)
        resolved = tokens.get(tok)
        if resolved is None:
            return (None, f"missing CSS token {tok}")
        parsed = parse_color(resolved)
        if parsed is None:
            return (None, f"unparseable color {resolved!r} for {tok}")
        return (parsed, f"{tok}={resolved}")
    parsed = parse_color(cleaned)
    if parsed is None:
        return (None, f"unparseable color {cleaned!r}")
    return (parsed, cleaned)


def _check_docs_token_pair(
    source: str,
    theme: str,
    tokens: dict[str, str],
    fg_expr: str,
    bg_token: str,
    minimum: float,
    *,
    label: str | None = None,
    opacity: float = 1.0,
) -> ContrastFailure | None:
    """Check contrast of ``fg_expr`` (with optional ``opacity``) over ``bg_token``."""
    fg_rgba, fg_desc = _resolve_docs_token_color(fg_expr, tokens)
    bg_rgba, bg_desc = _resolve_docs_token_color(f"var({bg_token})", tokens)
    pair_label = label or f"[{theme}] {fg_expr} on {bg_token}"
    if fg_rgba is None or bg_rgba is None:
        return ContrastFailure(
            source=source,
            label=pair_label,
            ratio=0.0,
            minimum=minimum,
            detail=f"{fg_desc}; {bg_desc}",
        )
    bg_rgb: RGB = (bg_rgba[0], bg_rgba[1], bg_rgba[2])
    eff_rgba: RGBA = (fg_rgba[0], fg_rgba[1], fg_rgba[2], fg_rgba[3] * max(0.0, min(1.0, opacity)))
    eff_fg = composite(eff_rgba, bg_rgb)
    ratio = contrast_ratio(eff_fg, bg_rgb)
    if ratio < minimum:
        return ContrastFailure(
            source=source,
            label=pair_label,
            ratio=ratio,
            minimum=minimum,
            detail=f"{fg_desc} (opacity={opacity:g}) on {bg_desc}",
        )
    return None


def _check_docs_css(source: str, rules: list[CssRule]) -> list[ContrastFailure]:
    """Verify light/dark token contrast, button border, footer opacity, sticky offset, and reduced motion."""
    failures: list[ContrastFailure] = []
    light_tokens, dark_tokens = _extract_docs_theme_tokens(rules)
    themes = (("light", light_tokens), ("dark", dark_tokens))

    for theme_name, tokens in themes:
        for fg_tok, bg_tok in _DOCS_TEXT_TOKEN_PAIRS:
            err = _check_docs_token_pair(
                source, theme_name, tokens, f"var({fg_tok})", bg_tok, NORMAL_AA_MIN_RATIO
            )
            if err is not None:
                failures.append(err)
        for fg_tok, bg_tok in _DOCS_CONTROL_TOKEN_PAIRS:
            err = _check_docs_token_pair(
                source, theme_name, tokens, f"var({fg_tok})", bg_tok, NON_TEXT_AA_MIN_RATIO
            )
            if err is not None:
                failures.append(err)

    # Check .btn border uses --line-control and meets >= 3.0:1 non-text contrast.
    btn_border_decl = ""
    for rule in rules:
        if rule.media is None and rule.selector == ".btn":
            if "border-color" in rule.declarations:
                btn_border_decl = rule.declarations["border-color"]
            elif "border" in rule.declarations:
                btn_border_decl = rule.declarations["border"]
    btn_var_match = VAR_IN_DECL_RE.search(btn_border_decl)
    btn_token = btn_var_match.group(1) if btn_var_match else ""
    if btn_token != "--line-control":
        failures.append(
            ContrastFailure(
                source=source,
                label=".btn border token",
                ratio=0.0,
                minimum=NON_TEXT_AA_MIN_RATIO,
                detail=f"Expected .btn border to use var(--line-control), got {btn_border_decl!r}",
            )
        )
    else:
        for theme_name, tokens in themes:
            for bg_tok in ("--bg", "--bg-raised"):
                err = _check_docs_token_pair(
                    source,
                    theme_name,
                    tokens,
                    f"var({btn_token})",
                    bg_tok,
                    NON_TEXT_AA_MIN_RATIO,
                    label=f"[{theme_name}] .btn border on {bg_tok}",
                )
                if err is not None:
                    failures.append(err)

    # Check .footer-ecosystem__links a span opacity and contrast.
    footer_span_opacity = 1.0
    footer_span_color = "var(--muted)"
    footer_current_span_color = ""
    for rule in rules:
        if rule.media is not None:
            continue
        if rule.selector == ".footer-ecosystem__links a span":
            if "opacity" in rule.declarations:
                footer_span_opacity = _parse_float(rule.declarations["opacity"], 1.0)
            if "color" in rule.declarations:
                footer_span_color = rule.declarations["color"]
        elif rule.selector == '.footer-ecosystem__links a[aria-current="page"] span':
            if "color" in rule.declarations:
                footer_current_span_color = rule.declarations["color"]

    if footer_span_opacity < 1.0:
        failures.append(
            ContrastFailure(
                source=source,
                label=".footer-ecosystem__links a span opacity",
                ratio=footer_span_opacity,
                minimum=1.0,
                detail=f"Compounded opacity={footer_span_opacity:g} lowers footer text contrast; use opacity: 1",
            )
        )
    for theme_name, tokens in themes:
        err = _check_docs_token_pair(
            source,
            theme_name,
            tokens,
            footer_span_color,
            "--bg",
            NORMAL_AA_MIN_RATIO,
            label=f"[{theme_name}] .footer-ecosystem__links a span on --bg",
            opacity=footer_span_opacity,
        )
        if err is not None:
            failures.append(err)
        if footer_current_span_color:
            cur_err = _check_docs_token_pair(
                source,
                theme_name,
                tokens,
                footer_current_span_color,
                "--bg",
                NORMAL_AA_MIN_RATIO,
                label=f'[{theme_name}] .footer-ecosystem__links a[aria-current="page"] span on --bg',
            )
            if cur_err is not None:
                failures.append(cur_err)

    # Check sticky focus clearance (scroll-padding-top on html) and prefers-reduced-motion override.
    has_scroll_padding = any(
        rule.media is None
        and rule.selector == "html"
        and _parse_float(rule.declarations.get("scroll-padding-top"), 0.0) > 0.0
        for rule in rules
    )
    if not has_scroll_padding:
        failures.append(
            ContrastFailure(
                source=source,
                label="html scroll-padding-top",
                ratio=0.0,
                minimum=1.0,
                detail="Missing positive scroll-padding-top on html to clear sticky .topbar (WCAG 2.4.11)",
            )
        )

    has_reduced_motion = any(
        rule.media is not None
        and "prefers-reduced-motion" in rule.media.lower()
        and "reduce" in rule.media.lower()
        and rule.selector == "html"
        and rule.declarations.get("scroll-behavior") == "auto"
        for rule in rules
    )
    if not has_reduced_motion:
        failures.append(
            ContrastFailure(
                source=source,
                label="@media (prefers-reduced-motion: reduce)",
                ratio=0.0,
                minimum=1.0,
                detail="Missing @media (prefers-reduced-motion: reduce) { html { scroll-behavior: auto; } }",
            )
        )

    return failures


def check_docs_html(source: str, html_text: str) -> list[ContrastFailure]:
    """Check WCAG 2.2 contrast and markup invariants for ``docs/index.html``."""
    inspector = _DocsHtmlInspector()
    inspector.feed(html_text)
    inspector.close()

    failures: list[ContrastFailure] = []
    if not inspector.style_blocks:
        failures.append(
            ContrastFailure(
                source=source,
                label="<style>",
                ratio=0.0,
                minimum=NORMAL_AA_MIN_RATIO,
                detail="Missing inline <style> block in docs HTML",
            )
        )
    else:
        rules = _parse_css_rules("\n".join(inspector.style_blocks))
        failures.extend(_check_docs_css(source, rules))

    for idx, (tag, attrs) in enumerate(inspector.scroll_regions, start=1):
        missing_parts: list[str] = []
        if attrs.get("tabindex") != "0":
            missing_parts.append('tabindex="0"')
        if attrs.get("role") != "region":
            missing_parts.append('role="region"')
        if not attrs.get("aria-label", "").strip():
            missing_parts.append("aria-label")
        if missing_parts:
            failures.append(
                ContrastFailure(
                    source=source,
                    label=f"<{tag}> scroll region #{idx}",
                    ratio=0.0,
                    minimum=1.0,
                    detail=f"Missing {', '.join(missing_parts)} for keyboard scrollability (WCAG 2.1.1/1.3.1)",
                )
            )

    if inspector.theme_toggle is None:
        failures.append(
            ContrastFailure(
                source=source,
                label="#theme-toggle",
                ratio=0.0,
                minimum=1.0,
                detail="Missing #theme-toggle button",
            )
        )
    elif inspector.theme_toggle.get("aria-pressed") not in {"true", "false"}:
        failures.append(
            ContrastFailure(
                source=source,
                label="#theme-toggle aria-pressed",
                ratio=0.0,
                minimum=1.0,
                detail="Missing aria-pressed='true'|'false' on #theme-toggle (WCAG 4.1.2)",
            )
        )

    valid_scopes = {"col", "row", "colgroup", "rowgroup"}
    for idx, table in enumerate(inspector.tables, start=1):
        caption = table["caption"]
        if not isinstance(caption, str) or not caption:
            failures.append(
                ContrastFailure(
                    source=source,
                    label=f"<table> #{idx} <caption>",
                    ratio=0.0,
                    minimum=1.0,
                    detail="Missing non-empty <caption> inside <table> (WCAG 1.3.1)",
                )
            )
        th_scopes = table["th_scopes"]
        if isinstance(th_scopes, list):
            for th_idx, scope in enumerate(th_scopes, start=1):
                if scope not in valid_scopes:
                    failures.append(
                        ContrastFailure(
                            source=source,
                            label=f"<table> #{idx} <th> #{th_idx} scope",
                            ratio=0.0,
                            minimum=1.0,
                            detail="Missing scope='col' on <th> header cell (WCAG 1.3.1)",
                        )
                    )

    return failures


def run_repo_checks(repo_root: pathlib.Path) -> tuple[int, list[ContrastFailure]]:
    """Run WCAG AA/AAA contrast and sync checks for ``assets/*.svg`` and ``docs/index.html``."""
    checked = 0
    failures: list[ContrastFailure] = []

    generator = _load_svg_generator(repo_root)
    if generator is not None:
        svg_paths: list[pathlib.Path] = generator.discover_target_svgs(repo_root)
    else:
        assets_dir = repo_root / "assets"
        svg_paths = sorted(assets_dir.glob("*.svg")) if assets_dir.is_dir() else []

    for svg_path in svg_paths:
        checked += 1
        rel_str = str(svg_path.relative_to(repo_root))
        svg_text = svg_path.read_text(encoding="utf-8")
        if generator is not None:
            expected = generator.transform_svg_text(svg_text)
            if svg_text != expected:
                failures.append(
                    ContrastFailure(
                        source=rel_str,
                        label="generator-sync",
                        ratio=0.0,
                        minimum=NORMAL_AA_MIN_RATIO,
                        detail="Out of sync with tools/generate_themed_svgs.py (run generator to update)",
                    )
                )
        failures.extend(
            check_svg_text(
                rel_str,
                svg_text,
                require_theme_style=generator is not None,
                require_semantics=True,
            )
        )

    docs_html = repo_root / "docs" / "index.html"
    if docs_html.is_file():
        checked += 1
        failures.extend(check_docs_html("docs/index.html", docs_html.read_text(encoding="utf-8")))

    return checked, failures


def run_self_test() -> int:
    """Verify detection of low-contrast light/dark/HC fills, missing vars, and inline text."""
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

    # Unthemed fill="black" and unmapped hex must fail in Dark and Dark HC modes.
    unthemed_dark_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="220" height="40">'
        '<style id="skyborn-theme">'
        '@media (prefers-color-scheme:dark){rect[x="0"][y="0"]{fill:#0d1117}}'
        '@media (prefers-contrast:more){rect[x="0"][y="0"]{fill:#fff}}'
        '@media (prefers-color-scheme:dark) and (prefers-contrast:more){rect[x="0"][y="0"]{fill:#000}}'
        "</style>"
        '<rect x="0" y="0" width="220" height="40" fill="#ffffff"/>'
        '<text x="20" y="24" font-size="10" fill="black">unthemed black</text>'
        '<text x="120" y="24" font-size="10" fill="#1e293b">unmapped hex</text>'
        "</svg>"
    )
    dark_failures = check_svg_text("synthetic-unthemed-dark.svg", unthemed_dark_svg, require_theme_style=True)
    if not any("[dark]" in f.label and "unthemed black" in f.label for f in dark_failures):
        print("SELF-TEST FAIL: expected unthemed fill='black' to fail in dark mode", file=sys.stderr)
        return 1
    if not any("[hc_dark]" in f.label and "unmapped hex" in f.label for f in dark_failures):
        print("SELF-TEST FAIL: expected unmapped hex to fail in hc_dark mode", file=sys.stderr)
        return 1

    # Missing CSS var(--svg-missing) must report a clean failure (no KeyError).
    missing_var_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="160" height="40">'
        '<style id="skyborn-theme">'
        ":root{--svg-bg:#fff}.f-ink{fill:var(--svg-missing)}"
        "@media (prefers-color-scheme:dark){:root{--svg-bg:#0d1117}}"
        "@media (prefers-contrast:more){:root{--svg-bg:#fff}}"
        "@media (prefers-color-scheme:dark) and (prefers-contrast:more){:root{--svg-bg:#000}}"
        "</style>"
        '<rect x="0" y="0" width="160" height="40" fill="#ffffff"/>'
        '<text x="20" y="24" font-size="10" fill="#0f172a" class="f-ink">missing var</text>'
        "</svg>"
    )
    missing_var_failures = check_svg_text("synthetic-missing-var.svg", missing_var_svg)
    if not any("--svg-missing" in f.detail for f in missing_var_failures):
        print("SELF-TEST FAIL: expected missing CSS var to report ContrastFailure", file=sys.stderr)
        return 1

    # Verify generator preserves inline <tspan> math formulas verbatim and keeps unrelated classes.
    generator = _load_svg_generator(REPO_ROOT)
    if generator is not None:
        formula_svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="240" height="40">'
            '<rect x="0" y="0" width="240" height="40" fill="#ffffff" class="keep-me"/>'
            '<text x="10" y="24" font-size="10" fill="#334155">'
            '<tspan font-style="italic">W</tspan><tspan dy="2.5" font-size="8">ax</tspan>'
            "</text>"
            "</svg>"
        )
        themed = generator.transform_svg_text(formula_svg)
        if '<tspan font-style="italic">W</tspan><tspan dy="2.5" font-size="8">ax</tspan>' not in themed:
            print("SELF-TEST FAIL: generator corrupted contiguous inline <tspan> markup", file=sys.stderr)
            return 1
        if 'class="keep-me"' not in themed:
            print("SELF-TEST FAIL: generator stripped unrelated class attribute", file=sys.stderr)
            return 1
        if check_svg_text("synthetic-themed-formula.svg", themed, require_theme_style=True):
            print("SELF-TEST FAIL: expected generated themed SVG to pass all 5 modes", file=sys.stderr)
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

    # Verify SVG semantics validation (missing role="img", broken aria-labelledby, missing <desc>).
    missing_role_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="120" height="40" aria-labelledby="svg-title svg-desc">'
        '<title id="svg-title">Chart</title>'
        '<desc id="svg-desc">Summary text.</desc>'
        '<rect x="0" y="0" width="120" height="40" fill="#ffffff"/>'
        "</svg>"
    )
    missing_role_failures = check_svg_text("synthetic-no-role.svg", missing_role_svg, require_semantics=True)
    if not any('role="img"' in f.label for f in missing_role_failures):
        print("SELF-TEST FAIL: expected missing role='img' to fail", file=sys.stderr)
        return 1

    broken_labelledby_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="120" height="40" role="img" aria-labelledby="svg-title missing-id">'
        '<title id="svg-title">Chart</title>'
        '<desc id="svg-desc">Summary text.</desc>'
        '<rect x="0" y="0" width="120" height="40" fill="#ffffff"/>'
        "</svg>"
    )
    broken_labelledby_failures = check_svg_text(
        "synthetic-broken-labelledby.svg", broken_labelledby_svg, require_semantics=True
    )
    if not any("missing-id" in f.detail for f in broken_labelledby_failures):
        print("SELF-TEST FAIL: expected broken aria-labelledby reference to fail", file=sys.stderr)
        return 1

    missing_desc_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="120" height="40" role="img" aria-labelledby="svg-title">'
        '<title id="svg-title">Chart</title>'
        '<rect x="0" y="0" width="120" height="40" fill="#ffffff"/>'
        "</svg>"
    )
    missing_desc_failures = check_svg_text("synthetic-no-desc.svg", missing_desc_svg, require_semantics=True)
    if not any(f.label == "<desc>" for f in missing_desc_failures):
        print("SELF-TEST FAIL: expected missing <desc> to fail", file=sys.stderr)
        return 1

    good_semantics_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="120" height="40" role="img" aria-labelledby="svg-title svg-desc">'
        '<title id="svg-title">Chart</title>'
        '<desc id="svg-desc">Summary text.</desc>'
        '<rect x="0" y="0" width="120" height="40" fill="#ffffff"/>'
        "</svg>"
    )
    if check_svg_text("synthetic-good-semantics.svg", good_semantics_svg, require_semantics=True):
        print("SELF-TEST FAIL: expected valid SVG semantics to pass", file=sys.stderr)
        return 1

    if generator is not None:
        themed_semantics = generator.transform_svg_text(good_semantics_svg)
        title_pos = themed_semantics.find("<title")
        desc_pos = themed_semantics.find("<desc")
        style_pos = themed_semantics.find('<style id="skyborn-theme">')
        if not (0 <= title_pos < desc_pos < style_pos):
            print("SELF-TEST FAIL: generator must keep <title> and <desc> before <style>", file=sys.stderr)
            return 1

    # Verify sub-3.0:1 <linearGradient> bar stops fail in light and dark modes.
    low_contrast_grad_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="160" height="40">'
        '<style id="skyborn-theme">'
        '@media (prefers-color-scheme:dark){rect[x="0"][y="0"]{fill:#161b22}'
        '#bar-grad stop[offset="0%"]{stop-color:#484f58}#bar-grad stop[offset="100%"]{stop-color:#94a3b8}}'
        '@media (prefers-contrast:more){rect[x="0"][y="0"]{fill:#fff}'
        '#bar-grad stop[offset="0%"]{stop-color:#595959}#bar-grad stop[offset="100%"]{stop-color:#333}}'
        '@media (prefers-color-scheme:dark) and (prefers-contrast:more){rect[x="0"][y="0"]{fill:#000}'
        '#bar-grad stop[offset="0%"]{stop-color:#a1a1aa}#bar-grad stop[offset="100%"]{stop-color:#71717a}}'
        "</style>"
        "<defs>"
        '<linearGradient id="bar-grad" x1="0%" y1="0%" x2="100%" y2="0%">'
        '<stop offset="0%" stop-color="#cbd5e1"/>'
        '<stop offset="100%" stop-color="#475569"/>'
        "</linearGradient>"
        "</defs>"
        '<rect x="0" y="0" width="160" height="40" fill="#ffffff"/>'
        '<rect x="10" y="10" width="100" height="12" fill="url(#bar-grad)"/>'
        "</svg>"
    )
    grad_failures = check_svg_text("synthetic-low-grad.svg", low_contrast_grad_svg)
    if not any(
        "[light]" in f.label and "bar-grad" in f.label and 'stop="0%"' in f.label for f in grad_failures
    ):
        print("SELF-TEST FAIL: expected sub-3.0:1 light-mode gradient stop to fail", file=sys.stderr)
        return 1
    if not any(
        "[dark]" in f.label and "bar-grad" in f.label and 'stop="0%"' in f.label for f in grad_failures
    ):
        print("SELF-TEST FAIL: expected sub-3.0:1 dark-mode gradient stop to fail", file=sys.stderr)
        return 1

    # Verify docs/index.html WCAG contrast and markup invariants.
    good_docs_html = (
        '<!DOCTYPE html><html lang="en" data-theme="light"><head><style>'
        ':root, [data-theme="light"] {'
        "--bg: #f2f1ee; --bg-raised: #faf9f7; --code-bg: #f7f6f2;"
        "--ink: #101014; --ink-strong: #000000;"
        "--muted: rgba(16, 16, 20, 0.68); --faint: rgba(16, 16, 20, 0.60);"
        "--line: rgba(16, 16, 20, 0.16); --line-control: rgba(16, 16, 20, 0.48);"
        "--app-ink: #0d4f8b; --invert-bg: #101014; --invert-fg: #f2f1ee;"
        "}"
        '[data-theme="dark"] {'
        "--bg: #121316; --bg-raised: #101014; --code-bg: #16181d;"
        "--ink: #f2f1ee; --ink-strong: #ffffff;"
        "--muted: rgba(242, 241, 238, 0.68); --faint: rgba(242, 241, 238, 0.58);"
        "--line: rgba(242, 241, 238, 0.16); --line-control: rgba(242, 241, 238, 0.46);"
        "--app-ink: #38bdf8; --invert-bg: #ffffff; --invert-fg: #0b0b0c;"
        "}"
        "html { scroll-behavior: smooth; scroll-padding-top: 72px; }"
        "@media (prefers-reduced-motion: reduce) { html { scroll-behavior: auto; } }"
        ".btn { border: 1px solid var(--line-control); }"
        ".footer-ecosystem__links a span { opacity: 1; color: var(--faint); }"
        '.footer-ecosystem__links a[aria-current="page"] span { color: var(--app-ink); }'
        "</style></head><body>"
        '<button type="button" id="theme-toggle" aria-pressed="false">Theme</button>'
        '<div class="table-wrap" tabindex="0" role="region" aria-label="API table">'
        '<table><caption class="sr-only">API</caption><thead><tr><th scope="col">Name</th></tr></thead></table>'
        "</div>"
        '<pre tabindex="0" role="region" aria-label="Code example"><code>print(1)</code></pre>'
        "</body></html>"
    )
    if check_docs_html("synthetic-good.html", good_docs_html):
        print("SELF-TEST FAIL: expected compliant docs HTML to pass", file=sys.stderr)
        return 1

    html_mutations: tuple[tuple[str, str, str, str], ...] = (
        ("btn-border", "var(--line-control)", "var(--line)", ".btn border token"),
        ("footer-opacity", "opacity: 1;", "opacity: 0.72;", ".footer-ecosystem__links a span opacity"),
        ("scroll-padding", "scroll-padding-top: 72px;", "", "html scroll-padding-top"),
        (
            "reduced-motion",
            "@media (prefers-reduced-motion: reduce) { html { scroll-behavior: auto; } }",
            "",
            "prefers-reduced-motion",
        ),
        ("theme-pressed", 'aria-pressed="false"', "", "#theme-toggle aria-pressed"),
        ("pre-focus", 'tabindex="0" role="region" aria-label="Code example"', "", "<pre> scroll region"),
        ("table-caption", '<caption class="sr-only">API</caption>', "", "<caption>"),
        ("th-scope", 'scope="col"', "", "<th> #1 scope"),
    )
    for case_name, old, new, expected_label in html_mutations:
        mutated = good_docs_html.replace(old, new, 1)
        mut_failures = check_docs_html(f"synthetic-{case_name}.html", mutated)
        if not any(expected_label in f.label for f in mut_failures):
            print(f"SELF-TEST FAIL: expected docs HTML defect {case_name!r} to fail", file=sys.stderr)
            return 1

    print("CONTRAST_SELF_TEST_OK")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify WCAG 2.2 AA/AAA contrast and theme sync for SVG assets."
    )
    parser.add_argument(
        "--root",
        type=pathlib.Path,
        default=REPO_ROOT,
        help="Repository root directory (default: parent of tools/).",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in unit self-tests verifying failure on sub-threshold inputs.",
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
