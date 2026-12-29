"""Lazy optional-dependency import helpers with actionable install hints."""

from __future__ import annotations

import builtins
from typing import Any

GEO_INSTALL_COMMAND = 'pip install "skyborn-plot[geo]"'
SKYBORN_INSTALL_COMMAND = "pip install skyborn"


def format_optional_dependency_error(
    dependency: str,
    *,
    install_command: str,
    feature: str | None = None,
    reason: str | None = None,
) -> str:
    """Format a consistent ImportError message with a pip install recovery hint."""
    if reason is not None:
        lead = reason.rstrip(".")
    elif feature is not None:
        lead = f"{dependency} is required for {feature}"
    else:
        lead = f"{dependency} is required"
    return f"{lead}. Install it with: {install_command}"


def import_optional_dependency(
    module_name: str,
    *,
    install_command: str,
    attr: str | None = None,
    dependency: str | None = None,
    feature: str | None = None,
    reason: str | None = None,
) -> Any:
    """Lazily import an optional module or attribute, raising an actionable ImportError."""
    dep_name = dependency or module_name.split(".", 1)[0]
    fromlist = (attr,) if attr is not None else ("__name__",)
    try:
        module = builtins.__import__(module_name, fromlist=fromlist)
        if attr is not None:
            return getattr(module, attr)
        return module
    except (ImportError, AttributeError) as err:
        raise ImportError(
            format_optional_dependency_error(
                dep_name,
                install_command=install_command,
                feature=feature,
                reason=reason,
            )
        ) from err
