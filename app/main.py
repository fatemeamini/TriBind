"""TriBind Affinity Studio -- entry point.

    streamlit run app/main.py

This module does only what an entry point should: configure the page, apply
the stylesheet, check that the backend loaded, draw the sidebar, and hand
the resulting configuration to whichever workspace the person opened.

The single-file version of this app was 2767 lines, and what made it hard
to change was not its length. It was that the three tab bodies read 49
sidebar variables as module-level globals, so nothing could be moved
without first working out which globals it happened to see. One config
object passed explicitly is what made the split possible; the order below
is the order the original ran in, which matters because the app bar
reports what the sidebar decided.
"""

from __future__ import annotations

import shutil
import tempfile

import streamlit as st

from app import runtime, sidebar
from app.components import c_hero, c_pill
from app.constants import APP_NAME
from app.panels import batch, generate, single
from app.primitives import ui_html
from app.services import IMPORT_ERROR, gradaam_panel, interaction_map_png
from app.state import init_state
from app.theme import TRIBIND_CSS


def _boot() -> None:
    """Apply the stylesheet and refuse to continue without a backend."""
    ui_html(TRIBIND_CSS)
    if IMPORT_ERROR is not None:
        ui_html(c_hero([c_pill("Backend", "Unavailable", "danger")]))
        st.error(
            "TriBind backend modules could not be loaded. Install the "
            "package with `pip install -e . --no-deps`, or run Streamlit "
            "from the project root so that src/ is importable.\n\n"
            f"**Import error:** `{IMPORT_ERROR}`"
        )
        st.stop()


def _handle_clear(cfg) -> None:
    """The clear-workspace button: an action, not a setting.

    It lives here rather than in the service layer because it has to run
    after the caches exist, and it ends in st.rerun().
    """
    if not cfg.clear_clicked:
        return
    ss = st.session_state
    ss.single_result = None
    ss.batch_results = None
    shutil.rmtree(ss.workdir, ignore_errors=True)
    ss.workdir = tempfile.mkdtemp(prefix="tribind_")
    ss.form_rev += 1
    interaction_map_png.clear()
    gradaam_panel.clear()
    st.rerun()


def _app_bar(cfg) -> None:
    """The hero strip: what the sidebar decided, at a glance."""
    ui_html(c_hero([
        c_pill("Model", "Ready" if cfg.CKPT["ok"] else "Missing",
               "success" if cfg.CKPT["ok"] else "danger"),
        c_pill("Device", cfg.device_choice.upper(), "info"),
        c_pill("Docking", cfg.backend_key if cfg.DOCK["ok"] else "Unavailable",
               "success" if cfg.DOCK["ok"] else "warning"),
    ]))


def main() -> None:
    st.set_page_config(
        page_title=APP_NAME,
        page_icon="🧬",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _boot()
    init_state()

    cfg = sidebar.render()
    runtime.set_config(cfg)
    _handle_clear(cfg)
    _app_bar(cfg)

    tab_single, tab_batch, tab_generate = st.tabs(
        ["Single complex", "Batch screening", "Generate"]
    )
    with tab_single:
        single.render(cfg)
    with tab_batch:
        batch.render(cfg)
    with tab_generate:
        generate.render(cfg)


if __name__ == "__main__":
    main()
