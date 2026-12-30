"""Shared plain-text and escaped HTML inspection helpers for Skyborn Plot containers."""

from __future__ import annotations

import html
from collections.abc import Iterable, Sequence
from typing import Any

_STYLE = """<style>
.sbp-card {
  color-scheme: light dark;
  --sbp-muted: #525252;
  font-family: var(--jp-ui-font-family, system-ui, -apple-system, sans-serif);
  font-size: 13px;
  line-height: 1.45;
  color: var(--jp-ui-font-color1, inherit);
  background: var(--jp-layout-color1, transparent);
  border: 1px solid var(--jp-border-color2, rgba(128, 128, 128, 0.32));
  border-left: 3px solid var(--jp-brand-color1, #2b6cb0);
  border-radius: 6px;
  margin: 6px 0;
  max-width: 780px;
  overflow: hidden;
}
@media (prefers-color-scheme: dark) {
  .sbp-card {
    --sbp-muted: #b8b8b8;
  }
}
@supports (color: light-dark(#000, #fff)) {
  .sbp-card {
    --sbp-muted: light-dark(#525252, #b8b8b8);
  }
}
.sbp-header {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px 10px;
  padding: 8px 12px;
  background: var(--jp-layout-color2, rgba(128, 128, 128, 0.08));
  border-bottom: 1px solid var(--jp-border-color2, rgba(128, 128, 128, 0.24));
}
.sbp-title {
  font-weight: 600;
  font-family: var(--jp-code-font-family, ui-monospace, SFMono-Regular, monospace);
}
.sbp-badge {
  display: inline-block;
  padding: 1px 7px;
  border-radius: 10px;
  font-size: 11px;
  font-family: var(--jp-code-font-family, ui-monospace, SFMono-Regular, monospace);
  background: var(--jp-layout-color3, rgba(128, 128, 128, 0.16));
  color: var(--jp-ui-font-color1, inherit);
}
.sbp-body {
  padding: 8px 12px;
}
.sbp-kv {
  display: grid;
  grid-template-columns: max-content 1fr;
  gap: 3px 14px;
  margin: 0;
}
.sbp-kv dt {
  font-weight: 600;
  color: var(--jp-ui-font-color2, var(--sbp-muted));
}
.sbp-kv dd {
  margin: 0;
  font-family: var(--jp-code-font-family, ui-monospace, SFMono-Regular, monospace);
  word-break: break-word;
}
.sbp-section {
  margin-top: 8px;
}
.sbp-section summary {
  cursor: pointer;
  font-weight: 600;
  color: var(--jp-ui-font-color2, var(--sbp-muted));
  user-select: none;
}
.sbp-table-wrap {
  overflow-x: auto;
  max-width: 100%;
  margin-top: 4px;
}
.sbp-table-wrap:focus-visible {
  outline: 2px solid var(--jp-brand-color1, #2b6cb0);
  outline-offset: 2px;
  border-radius: 4px;
}
.sbp-table {
  width: 100%;
  border-collapse: collapse;
  margin-top: 0;
  font-size: 12px;
}
.sbp-table th,
.sbp-table td {
  text-align: left;
  padding: 3px 8px;
  border-bottom: 1px solid var(--jp-border-color3, rgba(128, 128, 128, 0.18));
  font-family: var(--jp-code-font-family, ui-monospace, SFMono-Regular, monospace);
}
.sbp-table th {
  font-weight: 600;
  color: var(--jp-ui-font-color2, var(--sbp-muted));
}
.sbp-muted {
  color: var(--jp-ui-font-color2, var(--sbp-muted));
  font-style: italic;
}
</style>"""


def esc(value: Any) -> str:
    """HTML-escape any value with quotes escaped."""
    return html.escape(str(value), quote=True)


def format_scalar(value: Any, *, max_len: int = 80) -> str:
    """Format a scalar parameter value concisely for display."""
    if value is None:
        return "None"
    if isinstance(value, float):
        return f"{value:.4g}"
    if isinstance(value, (tuple, list)):
        if len(value) <= 6:
            inner = ", ".join(format_scalar(v, max_len=24) for v in value)
            return f"({inner})" if isinstance(value, tuple) else f"[{inner}]"
        head = ", ".join(format_scalar(v, max_len=20) for v in value[:4])
        return f"[{head}, ... ({len(value)} items)]"
    text = str(value)
    if len(text) > max_len:
        return text[: max_len - 3] + "..."
    return text


def cmap_name(obj: Any) -> str | None:
    """Extract a colormap name safely without raising."""
    if obj is None:
        return None
    if isinstance(obj, str):
        return obj
    name = getattr(obj, "name", None)
    if isinstance(name, str) and name:
        return name
    return type(obj).__name__


def render_text_card(
    title: str,
    badges: Sequence[str] = (),
    fields: Sequence[tuple[str, Any]] = (),
    table: tuple[str, Sequence[str], Sequence[Sequence[Any]], int] | None = None,
) -> str:
    """Render a structured multi-line plain-text summary."""
    badge_str = f" ({', '.join(badges)})" if badges else ""
    lines = [f"<{title}{badge_str}>"]
    if fields:
        width = max(len(k) for k, _ in fields)
        for key, val in fields:
            lines.append(f"  {key:<{width}} : {format_scalar(val)}")
    if table is not None:
        heading, _cols, rows, total = table
        lines.append(f"  {heading}:")
        if not rows:
            lines.append("    (empty)")
        else:
            for row in rows:
                lines.append("    " + "  ".join(format_scalar(c, max_len=40) for c in row))
            if total > len(rows):
                lines.append(f"    ... ({total - len(rows)} more)")
    return "\n".join(lines)


def render_html_card(
    title: str,
    badges: Iterable[str] = (),
    fields: Sequence[tuple[str, Any]] = (),
    table: tuple[str, Sequence[str], Sequence[Sequence[Any]], int] | None = None,
) -> str:
    """Render a scoped, theme-aware, HTML-escaped inspection card."""
    badge_html = "".join(f"<span class='sbp-badge'>{esc(b)}</span>" for b in badges)
    parts = [
        _STYLE,
        "<div class='sbp-card'>",
        f"<div class='sbp-header'><span class='sbp-title'>{esc(title)}</span>{badge_html}</div>",
        "<div class='sbp-body'>",
    ]
    if fields:
        kv_items = "".join(f"<dt>{esc(k)}</dt><dd>{esc(format_scalar(v))}</dd>" for k, v in fields)
        parts.append(f"<dl class='sbp-kv'>{kv_items}</dl>")
    if table is not None:
        heading, cols, rows, total = table
        parts.append(f"<details class='sbp-section' open><summary>{esc(heading)}</summary>")
        if not rows:
            parts.append("<div class='sbp-muted'>(empty)</div>")
        else:
            head_cells = "".join(f"<th scope='col'>{esc(c)}</th>" for c in cols)
            body_rows = []
            for row in rows:
                cells = "".join(f"<td>{esc(format_scalar(c, max_len=60))}</td>" for c in row)
                body_rows.append(f"<tr>{cells}</tr>")
            if total > len(rows):
                body_rows.append(
                    f"<tr><td colspan='{len(cols)}' class='sbp-muted'>"
                    f"... ({total - len(rows)} more)</td></tr>"
                )
            parts.append(
                f"<div class='sbp-table-wrap' tabindex='0' role='region' aria-label='{esc(heading)}'>"
                f"<table class='sbp-table'><thead><tr>{head_cells}</tr></thead>"
                f"<tbody>{''.join(body_rows)}</tbody></table></div>"
            )
        parts.append("</details>")
    parts.append("</div></div>")
    return "".join(parts)
