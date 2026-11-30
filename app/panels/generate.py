"""The closed loop: generate, score with Part 1, steer, report.

The body is the original tab block, unchanged. Its dependencies on the
sidebar are unpacked at the top so that what this panel needs is
visible in one place rather than implied by module-level globals.
"""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import time
import traceback
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
from rdkit import Chem

from app import services
from app.components import (
    c_callout,
    c_card_head,
    c_checklist,
    c_empty,
    c_kpis,
    c_leaderboard,
    c_section,
)
from app.primitives import esc, fmt_num, fmt_signed, icon, stretch, ui_html
from app.results import (
    build_report, poses_frame, render_docking_poses, render_result_visuals,
    result_props, unit_and_class,
)
from app.state import fresh_subdir, safe_name
from app.trajectory import c_trajectory


def render(cfg) -> None:
    CKPT = cfg.CKPT
    DOCK = cfg.DOCK
    GEN_READY = cfg.GEN_READY
    TARGET_READY = cfg.TARGET_READY
    TARGET_SPEC = cfg.TARGET_SPEC
    _active = cfg._active
    cutoff = cfg.cutoff
    gen_agg = cfg.gen_agg
    gen_algo = cfg.gen_algo
    gen_cfg_path = cfg.gen_cfg_path
    gen_ckpt = cfg.gen_ckpt
    gen_diffsbdd = cfg.gen_diffsbdd
    gen_entry = cfg.gen_entry
    gen_init_t = cfg.gen_init_t
    gen_model_name = cfg.gen_model_name
    gen_noise = cfg.gen_noise
    gen_ply = cfg.gen_ply
    gen_pocket_pdb = cfg.gen_pocket_pdb
    gen_pop = cfg.gen_pop
    gen_ref_lig = cfg.gen_ref_lig
    gen_root = cfg.gen_root
    gen_steps = cfg.gen_steps
    gen_topk = cfg.gen_topk
    lam1 = cfg.lam1
    lam2 = cfg.lam2
    lam3 = cfg.lam3
    lam4 = cfg.lam4
    lam5 = cfg.lam5
    model_path_text = cfg.model_path_text

    ui_html(c_section(
        "Design", "Generate new ligands",
        "A pretrained 3D generative model proposes ligands for this pocket; "
        "the multi-objective reward decides which survive. Nothing here "
        "retrains the generator.",
    ))

    try:
        import importlib
        from tribind.generation.config import Config as GSConfig
        GS_OK, GS_ERR = True, None
    except Exception as _gs_exc:          # noqa: BLE001
        GS_OK, GS_ERR = False, _gs_exc

    if not GS_OK:
        ui_html(c_callout(
            "danger", "tribind.generation is not importable",
            f"{GS_ERR}",
            ["Run Streamlit from the folder that contains src/tribind/generation/.",
             "Set GUIDED_SBDD_DIFFSBDD to the DiffSBDD checkout."]))
    else:
        gen_pred_ckpt = model_path_text
        gen_ready = bool(TARGET_READY and GEN_READY and CKPT["ok"] and _active)

        with st.container(border=True):
            ui_html(c_card_head(
                "play", "Ready check", "Everything this run will use",
                "Configured in the sidebar — each row is one swappable component.",
                accent=True))
            _st = lambda ok, opt=False: ("ok" if ok else ("optional" if opt else "missing"))
            ui_html(c_checklist([
                ("Target", _st(TARGET_READY), gen_entry or "custom pocket"),
                ("Generator", _st(GEN_READY),
                 gen_model_name.split(" — ")[0] if GEN_READY else "no checkpoint"),
                ("Affinity model", _st(bool(CKPT["ok"])), CKPT["text"]),
                ("Objective", _st(_active > 0), f"{_active} terms · {gen_agg}"),
                ("Search", "ok", f"{gen_algo} · {gen_pop} molecules"),
                ("Docking", _st(bool(DOCK["ok"]), opt=True), DOCK["text"]),
            ]))
            if not gen_ready:
                missing = [n for n, ok in [
                    ("a target", TARGET_READY), ("a generator checkpoint", GEN_READY),
                    ("an affinity checkpoint", bool(CKPT["ok"])),
                    ("at least one objective", _active > 0)] if not ok]
                ui_html(c_callout("warning", "Not ready yet",
                                  "Set these in the sidebar:", missing))
            gen_go = st.button("Generate", type="primary", disabled=not gen_ready,
                               key="gen_run", **stretch(st.button))

        prog_box = st.empty()
        traj_box = st.empty()

        if gen_go:
            try:
                cfg = (GSConfig.from_yaml(gen_cfg_path) if gen_cfg_path
                       else GSConfig())
                cfg.paths.diffsbdd_dir = gen_diffsbdd
                cfg.paths.predictor_dir = os.getcwd()
                cfg.paths.checkpoint = gen_ckpt
                cfg.paths.predictor_checkpoint = gen_pred_ckpt
                cfg.reward.aggregation = gen_agg
                cfg.reward.lambda_activity = lam1
                cfg.reward.lambda_dock = lam2
                cfg.reward.lambda_interaction = lam3
                cfg.reward.lambda_druglikeness = lam4
                cfg.reward.lambda_synthetic = lam5
                cfg.guidance.n_particles = gen_pop
                cfg.guidance.verbose = False
                cfg.register()

                from tribind.generation.pocket import PocketContext

                if gen_root and gen_entry:
                    from tribind.generation.pdbbind import resolve_entry
                    e = resolve_entry(gen_root, gen_entry)
                    p_pdb, p_ply, p_ref = (str(e.pocket_pdb), str(e.ply),
                                           str(e.ligand_sdf))
                    label = gen_entry
                else:
                    p_pdb, p_ply, p_ref = gen_pocket_pdb, gen_ply, gen_ref_lig
                    label = os.path.splitext(os.path.basename(p_pdb))[0] or "target"

                work = fresh_subdir("generate", safe_name(label))
                pocket = PocketContext(
                    pdb_path=p_pdb, ply_path=p_ply or None,
                    cutoff=cfg.reward.activity.interaction_cutoff,
                    ref_ligand=p_ref, work_dir=str(work))

                records, reports_final, mols_final = [], [], []

                def _render_progress(done, total):
                    panels = [
                        dict(label="Mean reward", hint="population average",
                             values=[r.mean_score for r in records], digits=3),
                        dict(label="Best reward", hint="top of population",
                             values=[r.max_score for r in records], digits=3),
                        dict(label="Predicted pKi", hint="affinity model",
                             values=[r.mean_activity for r in records], digits=2),
                        dict(label="Ligand efficiency", hint="pKi per heavy atom",
                             values=[r.mean_ligand_efficiency for r in records],
                             digits=4),
                        dict(label="Heavy atoms", hint="molecular size",
                             values=[r.mean_heavy for r in records], digits=1,
                             higher_is_better=False),
                        dict(label="SA score", hint="lower is easier to make",
                             values=[r.mean_synthetic for r in records], digits=2,
                             higher_is_better=False),
                        dict(label="Unique molecules", hint="diversity guard",
                             values=[float(r.unique_smiles) for r in records],
                             digits=0),
                    ]
                    last = records[-1]
                    with prog_box.container():
                        ui_html(c_kpis([
                            ("clock", "Generation", f"{done} / {total}", "progress", False),
                            ("chart", "Mean reward", fmt_num(last.mean_score, 3),
                             "population average", True),
                            ("trophy", "Best reward", fmt_num(last.max_score, 3),
                             last.best_smiles or "", False),
                            ("molecule", "Unique", f"{last.unique_smiles}/{last.n_scored}",
                             "distinct SMILES", False),
                        ]))
                    if len(records) > 1:
                        with traj_box.container():
                            ui_html(c_trajectory(panels))

                if gen_algo == "Evolutionary":
                    from tribind.generation import evolve as gs_evolve
                    from types import SimpleNamespace

                    eargs = SimpleNamespace(
                        population_size=gen_pop, top_k=min(gen_topk, gen_pop),
                        evolution_steps=gen_steps, timesteps=gen_noise,
                        init="denovo", init_timesteps=gen_init_t, relax=False,
                        ref_ligand=p_ref)

                    def _cb(rec, reports, population):
                        records.append(rec)
                        _render_progress(rec.generation, gen_steps)

                    with st.spinner(f"Evolving {gen_pop} molecules over {gen_steps} generations…"):
                        out = gs_evolve.run(cfg, pocket, eargs, on_generation=_cb)
                    mols_final = out["final_molecules"]
                    reports_final = out["final_reports"]
                else:
                    from tribind.generation.guidance.sampler import GuidedSampler
                    from tribind.generation.rewards.composite import MultiObjectiveReward

                    sampler = GuidedSampler(cfg)
                    sampler._reward = MultiObjectiveReward(cfg, pocket,
                                                           device=sampler.device)
                    with st.spinner("Sampling…"):
                        res = sampler.sample(
                            pocket, n_particles=gen_pop,
                            ref_ligand=p_ref,
                            timesteps=gen_init_t,
                            guided=(gen_algo == "Guided (SMC)"))
                    mols_final = [m for m in res.molecules if m is not None]
                    reports_final = res.reports
                    for ev in res.trace:
                        records.append(SimpleNamespace(
                            generation=len(records), mean_score=ev.mean_reward,
                            max_score=ev.max_reward, unique_smiles=ev.unique_particles,
                            n_scored=gen_pop, best_smiles=None,
                            mean_activity=None, mean_heavy=None,
                            mean_ligand_efficiency=None, mean_synthetic=None))
                    if records:
                        _render_progress(len(records), len(records))

                st.session_state["gen_result"] = dict(
                    entry=label, algo=gen_algo,
                    records=records, mols=mols_final, reports=reports_final,
                    work=str(work))
            except Exception as exc:       # noqa: BLE001
                ui_html(c_callout("danger", "Generation failed", str(exc)))
                st.exception(exc)

        GR = st.session_state.get("gen_result")
        if GR and GR.get("mols"):
            ui_html(c_section("Result", f"{len(GR['mols'])} molecules · {esc(GR['entry'])}",
                              f"{GR['algo']} · scored with the full reward"))
            reps = GR["reports"]
            with st.container(border=True):
                ui_html(c_card_head("trophy", "Ranked", "Best candidates",
                                    "Ranked by total reward; bars show predicted affinity.",
                                    accent=True))
                rows = []
                for i, rep in enumerate(reps):
                    a = rep.raw("activity")
                    if a is None:
                        continue
                    _u, cls_txt, lvl = unit_and_class(a)
                    rows.append(dict(label=(rep.smiles or f"mol {i}")[:38],
                                     value=a, level=lvl, class_text=cls_txt))
                rows.sort(key=lambda r: -r["value"])
                if rows:
                    ui_html(c_leaderboard(rows, TARGET_SPEC, TARGET_SPEC["unit"]))
                else:
                    ui_html(c_empty("molecule", "No scored molecules",
                                    "Every candidate failed the feasibility gates."))

                try:
                    from rdkit import Chem
                    sio = io.StringIO()
                    w = Chem.SDWriter(sio)
                    for i, (m, rep) in enumerate(zip(GR["mols"], reps)):
                        mm = Chem.Mol(m)
                        mm.SetProp("_Name", f"{GR['entry']}_{i}")
                        mm.SetProp("total_reward", f"{rep.total:.4f}")
                        for nm, t in rep.terms.items():
                            if t.raw is not None:
                                mm.SetProp(f"{nm}_raw", f"{t.raw:.4f}")
                        w.write(mm)
                    w.close()
                    st.download_button(
                        "Molecules (.sdf)", sio.getvalue(),
                        file_name=f"{safe_name(GR['entry'])}_generated.sdf",
                        mime="chemical/x-mdl-sdfile", key="gen_dl_sdf",
                        **stretch(st.download_button))
                except Exception as exc:   # noqa: BLE001
                    ui_html(c_callout("warning", "Could not build SDF", str(exc)))
