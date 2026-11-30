"""The configuration sidebar: seven swappable slots.

The sidebar is the only place that reads widget values, and it hands the
result to the panels as one SidebarConfig. Panels never read widgets, so
what a panel depends on is visible where it unpacks the config rather than
implied by module-level globals -- which is what the single-file version
did, and why moving a tab body used to mean tracing 49 names by hand.

The slot layout exists because this project needs its parts to be
swappable: generator, affinity model, objective, search strategy and
docking backend are all things the thesis varies, so each gets its own slot
with its own readiness indicator instead of a row in one long form.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, fields
from typing import Any

import streamlit as st
import torch

from app.components import c_callout, c_checklist, c_group, c_status
from app.config_state import checkpoint_state, docking_state, scaler_state
from app.constants import AFFINITY_TARGETS
from app.constants import VIZ_BOTH, VIZ_GRAD, VIZ_RULE
from app.primitives import esc, icon, stretch, ui_html
from app.rack import c_pipeline, c_slot, c_swap_note
from app.runtime import config as _run_config
from app.state import wkey


@dataclass
class SidebarConfig:
    """Everything the sidebar decided, as one value.

    A field left as None means this run did not set it -- a collapsed slot,
    or a backend that was not selected. Panels that need a field check it;
    they do not assume it is populated.
    """

    CKPT: Any = None
    DOCK: Any = None
    GEN_MODELS: Any = None
    GEN_READY: Any = None
    SCALER: Any = None
    TARGET_READY: Any = None
    TARGET_SPEC: Any = None
    _active: Any = None
    _cost: Any = None
    affinity_label: Any = None
    autobox_add: Any = None
    backend_key: Any = None
    clear_clicked: Any = None
    cnn_scoring: Any = None
    cutoff: Any = None
    device_choice: Any = None
    device_options: Any = None
    dock_backend_choice: Any = None
    dock_exe_path: Any = None
    dock_seed: Any = None
    exhaustiveness: Any = None
    gen_agg: Any = None
    gen_algo: Any = None
    gen_cfg_path: Any = None
    gen_ckpt: Any = None
    gen_diffsbdd: Any = None
    gen_entry: Any = None
    gen_init_t: Any = None
    gen_model_name: Any = None
    gen_noise: Any = None
    gen_ply: Any = None
    gen_pocket_pdb: Any = None
    gen_pop: Any = None
    gen_ref_lig: Any = None
    gen_root: Any = None
    gen_steps: Any = None
    gen_topk: Any = None
    lam1: Any = None
    lam2: Any = None
    lam3: Any = None
    lam4: Any = None
    lam5: Any = None
    model_file: Any = None
    model_path_text: Any = None
    num_modes: Any = None
    scaler_file: Any = None
    tgt_mode: Any = None
    top_k_residues: Any = None
    viz_mode: Any = None

    @classmethod
    def from_scope(cls, scope: dict) -> "SidebarConfig":
        """Collect the sidebar's local names into the config.

        Built from locals() rather than a 49-argument constructor call on
        purpose: a second explicit list of the same names is a list that
        drifts, and the drift is silent. Adding a widget here means adding
        one field above, and a panel asking for a field that does not exist
        fails loudly with AttributeError.
        """
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in scope.items() if k in known})


def render() -> SidebarConfig:
    """Draw the sidebar and return what it decided."""
    with st.sidebar:
        ui_html(f"""
        <div class="tb tb-side-head tb-pat tb-pat--hex">
          <div class="tb-hero-mark">{icon("logo", 20, 1.8)}</div>
          <div>
            <div class="tb-side-title">Pipeline</div>
            <div class="tb-side-desc">Each block below is one interchangeable component</div>
          </div>
        </div>
        """)

        # ---- 1 · TARGET -------------------------------------------------
        ui_html(c_slot(1, "target", "Target", "The protein pocket every run designs against."))
        tgt_mode = st.radio("Source", ["Dataset entry", "Custom files"], horizontal=True,
                            key="cfg_target_mode", label_visibility="collapsed")
        if tgt_mode == "Dataset entry":
            gen_root = st.text_input("Dataset root", value=st.session_state.get("gen_root", ""),
                                     key="cfg_gen_root",
                                     help="Folder of per-code entry directories (PDBBind layout).")
            gen_entry = st.text_input("Entry code", value=st.session_state.get("gen_entry", ""),
                                      key="cfg_gen_entry",
                                      help="e.g. 1a30 — resolves pocket, surface and reference ligand.")
            gen_pocket_pdb = gen_ply = gen_ref_lig = ""
        else:
            gen_root = gen_entry = ""
            gen_pocket_pdb = st.text_input("Pocket PDB", value="", key="cfg_gen_pdb")
            gen_ply = st.text_input("Surface mesh (.ply)", value="", key="cfg_gen_ply")
            gen_ref_lig = st.text_input("Reference ligand (.sdf)", value="", key="cfg_gen_ref")

        TARGET_READY = bool((gen_root and gen_entry) or (gen_pocket_pdb and gen_ply))
        ui_html(c_status("success" if TARGET_READY else "neutral",
                         f"{gen_entry or 'Custom target'}" if TARGET_READY else "No target selected",
                         "pocket · surface · reference ligand" if TARGET_READY else ""))

        # ---- 2 · GENERATOR ----------------------------------------------
        GEN_MODELS = {
            "DiffSBDD — CrossDocked, full-atom": "crossdocked_fullatom_cond.ckpt",
            "DiffSBDD — Binding MOAD, full-atom": "moad_fullatom_cond.ckpt",
            "Custom checkpoint": "",
        }
        ui_html(c_slot(2, "atom", "Generator",
                       "Proposes 3D ligands inside the pocket. Frozen — never retrained here."))
        ui_html(c_swap_note("Swap in any DiffSBDD-compatible checkpoint."))
        gen_model_name = st.selectbox("Model", list(GEN_MODELS), index=0, key="cfg_gen_model")
        gen_ckpt = st.text_input("Checkpoint (.ckpt)",
                                 value=st.session_state.get("gen_ckpt", ""), key="cfg_gen_ckpt")
        gen_diffsbdd = st.text_input("DiffSBDD directory",
                                     value=os.environ.get("GUIDED_SBDD_DIFFSBDD", ""),
                                     key="cfg_gen_diffsbdd")
        GEN_READY = bool(gen_ckpt and gen_diffsbdd and os.path.isfile(gen_ckpt))
        ui_html(c_status("success" if GEN_READY else "neutral",
                         gen_model_name.split(" — ")[0] if GEN_READY else "Generator not loaded",
                         os.path.basename(gen_ckpt) if gen_ckpt else "needed for the Generate tab"))

        # ---- 3 · SCORER --------------------------------------------------
        ui_html(c_slot(3, "cpu", "Affinity model",
                       "Scores protein–ligand pairs. This is the model the whole loop is built around."))
        ui_html(c_swap_note("Any model exposing the same three-graph interface drops in here."))
        model_file = st.file_uploader(
            "Checkpoint (.pth / .pt)", type=["pth", "pt"], key="cfg_model_file",
            help="An uploaded file takes precedence over the local path.")
        model_path_text = st.text_input("Local checkpoint path", value="best_model.pth",
                                        key="cfg_model_path", disabled=model_file is not None)
        CKPT = checkpoint_state(model_file, model_path_text)
        ui_html(c_status(CKPT["level"], CKPT["text"], CKPT["detail"]))

        scaler_file = st.file_uploader("Target scaler (.json, optional)", type=["json"],
                                       key="cfg_scaler_file",
                                       help="Maps scaled model outputs back to target units.")
        SCALER = scaler_state(scaler_file)
        if scaler_file is not None:
            ui_html(c_status(SCALER["level"], SCALER["text"]))

        affinity_label = st.selectbox("Prediction target", list(AFFINITY_TARGETS), index=0,
                                      key="cfg_prediction_target")
        TARGET_SPEC = AFFINITY_TARGETS[affinity_label]
        cutoff = st.slider("Interaction cutoff (Å)", 3.0, 10.0, 6.0, 0.5,
                           key="cfg_interaction_cutoff",
                           help="Must match the cutoff used when the model was trained.")

        # ---- 4 · OBJECTIVE ----------------------------------------------
        ui_html(c_slot(4, "scale", "Objective",
                       "What 'good' means. Terms are normalised to 0–1, then combined."))
        ui_html(c_swap_note("Turn a term off by setting its weight to zero."))
        gen_agg = st.radio("Combine by", ["product", "sum", "chebyshev"], index=0,
                           key="cfg_gen_agg", horizontal=True,
                           help="Product stops one strong term masking failure in another.")
        if gen_agg == "sum":
            ui_html(c_callout("warning", "Weighted sum has a known failure mode",
                              "One accessible objective can be maximised instead of "
                              "satisfying all of them. Product is the safer default."))
        lam1 = st.slider("Predicted affinity", 0.0, 2.0, 1.0, 0.1, key="cfg_lam_act")
        lam2 = st.slider("Docking score", 0.0, 2.0, 0.6, 0.1, key="cfg_lam_dock")
        lam3 = st.slider("Interaction quality", 0.0, 2.0, 0.4, 0.1, key="cfg_lam_int")
        lam4 = st.slider("Drug-likeness", 0.0, 2.0, 0.3, 0.1, key="cfg_lam_dl")
        lam5 = st.slider("Synthesisability", 0.0, 2.0, 0.3, 0.1, key="cfg_lam_sa")
        _active = sum(1 for w in (lam1, lam2, lam3, lam4, lam5) if w > 0)
        ui_html(c_status("success" if _active else "danger",
                         f"{_active} of 5 objectives active",
                         f"combined by {gen_agg}"))

        # ---- 5 · SEARCH --------------------------------------------------
        ui_html(c_slot(5, "play", "Search",
                       "How candidates are improved against the objective."))
        ui_html(c_swap_note("Same objective, different optimiser — useful as an ablation."))
        gen_algo = st.radio("Strategy",
                            ["Evolutionary", "Guided (SMC)", "Unguided baseline"],
                            key="cfg_gen_algo",
                            captions=["Scores complete molecules, selects, mutates",
                                      "Steers inside the diffusion chain",
                                      "No steering — the control arm"])
        gen_pop = st.slider("Population", 8, 128, 32, 8, key="cfg_gen_pop")
        with st.expander("Search parameters"):
            gen_steps = st.slider("Generations", 1, 20, 5, 1, key="cfg_gen_steps",
                                  disabled=(gen_algo != "Evolutionary"))
            gen_topk = st.slider("Kept each round", 2, 32, 8, 1, key="cfg_gen_topk",
                                 disabled=(gen_algo != "Evolutionary"))
            gen_noise = st.slider("Mutation depth", 20, 300, 100, 10, key="cfg_gen_noise",
                                  disabled=(gen_algo != "Evolutionary"),
                                  help="Noising steps per mutation, out of T=500.")
            gen_init_t = st.slider("Chain length", 50, 500, 200, 50, key="cfg_gen_init_t")
        _cost = gen_pop * (gen_steps if gen_algo == "Evolutionary" else 1)
        ui_html(c_status("neutral", f"{gen_algo}",
                         f"≈{_cost} molecules scored per run"))

        # ---- 6 · DOCKING -------------------------------------------------
        ui_html(c_slot(6, "dock", "Docking",
                       "Independent physics check — the guard against trusting the model alone."))
        dock_backend_choice = st.radio(
            "Backend", ["smina (macOS / Windows)", "gnina (Linux / CUDA)"], index=0,
            key="cfg_docking_backend", help="Used for ligands that are not already docked.")
        backend_key = "smina" if dock_backend_choice.startswith("smina") else "gnina"
        dock_exe_path = st.text_input(f"{backend_key} executable", value=backend_key,
                                      key="cfg_dock_executable")
        DOCK = docking_state(backend_key, dock_exe_path)
        ui_html(c_status(DOCK["level"], DOCK["text"], DOCK["detail"]))

        with st.expander("Docking parameters"):
            autobox_add = st.slider("Autobox padding (Å)", 0.0, 15.0, 4.0, 0.5, key="cfg_autobox_add")
            exhaustiveness = st.slider("Exhaustiveness", 1, 64, 8, 1, key="cfg_exhaustiveness")
            num_modes = st.slider("Poses", 1, 30, 9, 1, key="cfg_num_modes")
            cnn_scoring = st.selectbox(
                "CNN scoring (gnina only)", ["rescore", "refinement", "all", "none"], index=0,
                disabled=(backend_key == "smina"), key="cfg_cnn_scoring")
            dock_seed = st.number_input("Random seed (−1 = random)", value=-1, step=1,
                                        key="cfg_dock_seed")

        # ---- 7 · RUNTIME / EXPLAINABILITY --------------------------------
        ui_html(c_slot(7, "layers", "Runtime",
                       "Compute device, explainability and session housekeeping."))
        device_options = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        device_choice = st.radio("Compute device", device_options, index=0, horizontal=True,
                                 key="cfg_compute_device")
        viz_mode = st.radio("Explainability", [VIZ_RULE, VIZ_GRAD, VIZ_BOTH], index=2,
                            key="cfg_explainability")
        top_k_residues = st.slider("Top residues", 3, 15, 8, 1, key="cfg_top_k_residues",
                                   disabled=(viz_mode == VIZ_RULE),
                                   help="Residues ranked in the Grad-AAM panel.")
        gen_cfg_path = st.text_input("Reward config (YAML)",
                                     value="configs/default.yaml",
                                     key="cfg_gen_yaml",
                                     help="Defaults for anything not set above.")
        clear_clicked = st.button("Clear workspace", key="cfg_clear_workspace",
                                  help="Removes uploaded inputs and results. Settings are kept.",
                                  **stretch(st.button))

        # ---- rack summary, rendered last so it reflects every slot -------
        ui_html(c_pipeline([
            ("target", "Target", TARGET_READY, gen_entry or "custom"),
            ("atom", "Generate", GEN_READY, gen_model_name.split(" — ")[0]),
            ("cpu", "Score", bool(CKPT["ok"]), CKPT["text"]),
            ("scale", "Select", _active > 0, f"{_active} objectives · {gen_agg}"),
            ("dock", "Verify", bool(DOCK["ok"]), DOCK["text"]),
        ]))
        ui_html("""
        <div class="tb tb-footnote tb-muted" style="margin-top:8px">
          Appearance follows Streamlit's theme — ⋮ menu → Settings → Theme.
        </div>
        """)



    return SidebarConfig.from_scope(locals())


def dock_kwargs(cfg=None):
    cfg = cfg or _run_config()
    return dict(
        dock_backend=cfg.backend_key, dock_exe_path=cfg.dock_exe_path,
        autobox_add=cfg.autobox_add, exhaustiveness=cfg.exhaustiveness,
        num_modes=cfg.num_modes, cnn_scoring=cfg.cnn_scoring,
        seed=None if cfg.dock_seed < 0 else int(cfg.dock_seed),
    )


def dock_sig(cfg=None):
    cfg = cfg or _run_config()
    return tuple(sorted(dock_kwargs(cfg).items()))
