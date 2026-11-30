"""Rendering primitives: icons, HTML injection, number formatting.

`ui_html` is the single seam through which every component reaches
Streamlit. Everything above it returns strings and can be tested without a
browser; everything below it is Streamlit's problem.
"""

from __future__ import annotations

import inspect
from functools import lru_cache
from html import escape

import streamlit as st

_ICON_PATHS = {
    "logo": '<path d="M12 2.5 20.2 7.25v9.5L12 21.5l-8.2-4.75v-9.5z"/><circle cx="12" cy="12" r="2.6"/>'
            '<path d="M12 2.5v6.9M20.2 16.75l-6-3.45M3.8 16.75l6-3.45"/>',
    "check": '<path d="M20 6 9 17l-5-5"/>',
    "x": '<path d="M18 6 6 18M6 6l12 12"/>',
    "alert": '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3"/>'
             '<path d="M12 9v4M12 17h.01"/>',
    "info": '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4M12 8h.01"/>',
    "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    "molecule": '<circle cx="6" cy="7" r="2.5"/><circle cx="18" cy="7" r="2.5"/><circle cx="12" cy="17" r="2.5"/>'
                '<path d="M8.5 7h7M7.3 9.2l3.4 5.6M16.7 9.2l-3.4 5.6"/>',
    "play": '<path d="M6 4v16l14-8z"/>',
    "chart": '<path d="M3 3v18h18"/><path d="M7 16v-5M12 16V8M17 16v-3"/>',
    "clock": '<circle cx="12" cy="12" r="10"/><path d="M12 6v6l4 2"/>',
    "layers": '<path d="m12 2 10 5-10 5L2 7z"/><path d="m2 17 10 5 10-5M2 12l10 5 10-5"/>',
    "flask": '<path d="M9 3h6M10 3v6.5L4.6 18.8A1.5 1.5 0 0 0 5.9 21h12.2a1.5 1.5 0 0 0 1.3-2.2L14 9.5V3"/>'
             '<path d="M7.5 15h9"/>',
    "table": '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M3 10h18M3 15h18M9 4v16"/>',
    "search": '<circle cx="11" cy="11" r="7"/><path d="m21 21-4.3-4.3"/>',
    "trophy": '<path d="M8 21h8M12 17v4M7 4h10v5a5 5 0 0 1-10 0z"/><path d="M17 5h3v2a3 3 0 0 1-3 3M7 5H4v2a3 3 0 0 0 3 3"/>',
    "cpu": '<rect x="6" y="6" width="12" height="12" rx="2"/><path d="M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4"/>',
    "sparkle": '<path d="M12 3v4M12 17v4M3 12h4M17 12h4M6.3 6.3l2.5 2.5M15.2 15.2l2.5 2.5M6.3 17.7l2.5-2.5M15.2 8.8l2.5-2.5"/>',
    "scale": '<path d="M12 3v18M5 7h14M5 7l-3 7a4 4 0 0 0 6 0zM19 7l-3 7a4 4 0 0 0 6 0z"/>',
    "atom": '<circle cx="12" cy="12" r="1.8"/><ellipse cx="12" cy="12" rx="10" ry="4"/><ellipse cx="12" cy="12" rx="10" ry="4" transform="rotate(60 12 12)"/><ellipse cx="12" cy="12" rx="10" ry="4" transform="rotate(120 12 12)"/>',
    "dock": '<path d="M4 14a8 8 0 0 0 16 0"/><circle cx="12" cy="9" r="3"/><path d="M12 12v3"/>',
    "x-circle": '<circle cx="12" cy="12" r="10"/><path d="m15 9-6 6M9 9l6 6"/>',
    "check-circle": '<circle cx="12" cy="12" r="10"/><path d="m8 12 3 3 5-6"/>',
}


def icon(name, size=16, stroke=2.0):
    return (
        f'<svg class="tb-ico" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
        f'stroke="currentColor" stroke-width="{stroke}" stroke-linecap="round" stroke-linejoin="round" '
        f'aria-hidden="true">{_ICON_PATHS[name]}</svg>'
    )


def ui_html(markup, container=None):
    """Render component markup safely through st.markdown.

    Lines are stripped and joined, so Markdown never sees indentation
    (which would turn HTML into a code block) or blank lines (which would
    end the HTML block and re-enable Markdown parsing mid-component).
    """
    compact = " ".join(line.strip() for line in str(markup).strip().splitlines() if line.strip())
    (container or st).markdown(compact, unsafe_allow_html=True)


def esc(value):
    """HTML-escape any dynamic value."""
    return escape("" if value is None else str(value), quote=True)


def fmt_num(value, digits=3):
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "—"


def fmt_signed(v):
    return f"{v:g}".replace("-", "−")


@lru_cache(maxsize=None)
def _stretch_kwargs(fn):
    """Full-width kwargs compatible with old (use_container_width) and new (width="stretch") Streamlit."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return ()
    width = params.get("width")
    if width is not None and isinstance(width.default, str):
        return (("width", "stretch"),)
    if "use_container_width" in params:
        return (("use_container_width", True),)
    return ()


def stretch(fn):
    return dict(_stretch_kwargs(fn))


def scale_pct(value, spec, lo_hi=None):
    """Position (0–100) of a value on the target scale, oriented so 100 = tighter binding."""
    if lo_hi is None:
        lo, hi = spec["domain"]
        tighter_high = spec["higher_is_tighter"]
    else:
        lo, hi = lo_hi
        tighter_high = True
    span = (hi - lo) or 1.0
    p = (value - lo) / span if tighter_high else (hi - value) / span
    return max(0.0, min(1.0, p)) * 100.0
