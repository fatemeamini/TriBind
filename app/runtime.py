"""The configuration for the current Streamlit run.

Streamlit re-executes the whole script on every interaction, so there is
exactly one configuration per run. main.py sets it once, immediately after
the sidebar has been drawn, and the service and result layers read it.

This exists so that the coupling is visible. The single-file version had
the same dependency -- results and services read sidebar values -- but as
bare module-level names, which is why a function could not be moved
without tracing which globals it happened to see. Here the dependency is a
named call, and every function that uses it also takes an explicit `cfg`
argument, so a test can pass its own and never touch this module:

    render_result_visuals(result, ctx, key, cfg=SidebarConfig(cutoff=6.0))
"""

from __future__ import annotations

from typing import Any, Optional

_CURRENT: Optional[Any] = None


def set_config(cfg: Any) -> None:
    """Record the configuration for this run. Called once, by main()."""
    global _CURRENT
    _CURRENT = cfg


def config() -> Any:
    """The current run's configuration.

    Raises rather than returning None: a missing config means this was
    called before the sidebar ran, which is a wiring mistake and should
    not be allowed to surface later as an AttributeError on None.
    """
    if _CURRENT is None:
        raise RuntimeError(
            "no configuration for this run -- app.runtime.set_config() is "
            "called by main() after the sidebar is drawn. Pass cfg= "
            "explicitly if you are calling this outside the app."
        )
    return _CURRENT
