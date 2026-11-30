"""One complex: predict, explain, dock, report.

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
    c_explainer,
    c_pill,
    c_readiness,
    c_result,
    c_section,
    c_stepper,
)
from app.constants import (
    CALIBRATION_OFFSET,
    LIG_DOCKED,
    LIG_UNDOCKED,
    SRC_FILE,
    SRC_SMILES,
)
from app.primitives import esc, fmt_num, fmt_signed, icon, stretch, ui_html
from app.results import (
    build_report, poses_frame, render_docking_poses, render_result_visuals,
    result_props, unit_and_class,
)
import torch
import uuid
from app.services import get_model, pl, resolve_checkpoint
from app.sidebar import dock_kwargs, dock_sig
from app.state import fresh_subdir, save_upload, upload_sig, wkey


def render(cfg) -> None:
    CKPT = cfg.CKPT
    DOCK = cfg.DOCK
    SCALER = cfg.SCALER
    TARGET_SPEC = cfg.TARGET_SPEC
    affinity_label = cfg.affinity_label
    backend_key = cfg.backend_key
    cutoff = cfg.cutoff
    device_choice = cfg.device_choice
    model_file = cfg.model_file

    ss = st.session_state
    stepper_slot = st.empty()

    pcol, lcol, rcol = st.columns([1, 1, 0.95], gap="medium")

    # --- Target -------------------------------------------------------
    with pcol:
        with st.container(border=True):
            ui_html(c_card_head("target", "Target", "Protein pocket",
                                "Pocket structure and the surface mesh used by the protein branch."))
            pdb_upload = st.file_uploader("Pocket structure (.pdb)", type=["pdb"], key=wkey("single_pdb"))
            ply_upload = st.file_uploader("Pocket surface (.ply)", type=["ply"], key=wkey("single_ply"))

    # --- Ligand -------------------------------------------------------
    with lcol:
        with st.container(border=True):
            ui_html(c_card_head("molecule", "Ligand", "Small molecule",
                                "Use a docked pose, or provide an undocked structure or SMILES to dock first."))
            ligand_mode = st.radio("Ligand state", [LIG_DOCKED, LIG_UNDOCKED], horizontal=True, key=wkey("single_ligmode"))
            dock_needed = ligand_mode == LIG_UNDOCKED
            sdf_upload, undocked_upload, undocked_smiles, smiles_valid = None, None, "", True
            if not dock_needed:
                sdf_upload = st.file_uploader("Docked ligand pose (.sdf)", type=["sdf"], key=wkey("single_sdf"))
            else:
                lig_source = st.radio("Input source", [SRC_FILE, SRC_SMILES], horizontal=True, key=wkey("single_ligsrc"))
                if lig_source == SRC_FILE:
                    undocked_upload = st.file_uploader(
                        "Undocked ligand (.sdf / .mol / .mol2)", type=["sdf", "mol", "mol2"], key=wkey("single_undocked"),
                    )
                else:
                    undocked_smiles = st.text_input("SMILES", key=wkey("single_smiles"), placeholder="e.g. CC(=O)Oc1ccccc1C(=O)O")
                    if undocked_smiles.strip():
                        smiles_valid = Chem.MolFromSmiles(undocked_smiles.strip()) is not None
                        if not smiles_valid:
                            ui_html(c_callout("danger", "SMILES could not be parsed", "Check the string and try again."))

    # --- Readiness ----------------------------------------------------
    if dock_needed:
        if undocked_upload is not None:
            lig_item = ("Ligand", "ok", undocked_upload.name)
        elif undocked_smiles.strip():
            lig_item = ("Ligand", "ok" if smiles_valid else "error", "SMILES" if smiles_valid else "Invalid SMILES")
        else:
            lig_item = ("Ligand", "missing", "Structure or SMILES")
    else:
        lig_item = ("Ligand", "ok", sdf_upload.name) if sdf_upload else ("Ligand", "missing", "Docked .sdf pose")

    checks = [
        ("Checkpoint", "ok" if CKPT["ok"] else "error", CKPT["detail"] if CKPT["ok"] else CKPT["text"]),
        ("Target scaler", "error" if not SCALER["ok"] else ("ok" if SCALER["data"] else "optional"),
         "Invalid JSON" if not SCALER["ok"] else ("Loaded" if SCALER["data"] else "Not set")),
        ("Pocket structure", "ok" if pdb_upload else "missing", pdb_upload.name if pdb_upload else ".pdb"),
        ("Pocket surface", "ok" if ply_upload else "missing", ply_upload.name if ply_upload else ".ply"),
        lig_item,
    ]
    if dock_needed:
        checks.append(("Docking engine", "ok" if DOCK["ok"] else "error", DOCK["text"]))

    blocking = [c for c in checks if c[1] in ("missing", "error")]
    config_ok = CKPT["ok"] and SCALER["ok"] and (DOCK["ok"] or not dock_needed)
    inputs_ok = bool(pdb_upload and ply_upload) and lig_item[1] == "ok"
    ready = not blocking

    single_sig = (
        upload_sig(pdb_upload), upload_sig(ply_upload), ligand_mode,
        upload_sig(sdf_upload), upload_sig(undocked_upload), undocked_smiles.strip(),
        CKPT["cache_key"], SCALER["sig"], float(cutoff),
        dock_sig() if dock_needed else None,
    )

    with rcol:
        with st.container(border=True):
            ui_html(c_card_head("play", "Run", "Pre-flight check", "Every required item must be ready before running.", accent=True))
            n_ok_checks = sum(1 for c in checks if c[1] in ("ok", "optional"))
            ui_html(c_readiness(
                n_ok_checks, len(checks),
                "Ready to run" if not blocking else f"{len(blocking)} item(s) left",
                ("Docking, then inference" if dock_needed else "Inference on the docked pose") if not blocking
                else "Complete the items below to unlock the run",
            ))
            ui_html(c_checklist(checks))
            run_single = st.button(
                "Run affinity prediction", type="primary", disabled=not ready,
                key="run_single_btn", **stretch(st.button),
            )

    # --- Execution ----------------------------------------------------
    single_error = None
    if run_single and ready:
        ss.single_result = None
        run_id = uuid.uuid4().hex[:10]
        run_dir = fresh_subdir("single", run_id)
        t0 = time.perf_counter()
        with st.status("Running TriBind pipeline…", expanded=True) as status:
            try:
                pdb_path = save_upload(pdb_upload, run_dir, "pocket.pdb")
                ply_path = save_upload(ply_upload, run_dir, "surface.ply")
                inputs = {"pocket structure": pdb_upload.name, "pocket surface": ply_upload.name}

                if dock_needed:
                    st.write(f"Preparing ligand for docking with {backend_key}…")
                    if undocked_upload is not None:
                        ext = os.path.splitext(undocked_upload.name)[1] or ".sdf"
                        undocked_path = save_upload(undocked_upload, run_dir, f"undocked{ext}")
                        ligand = pl.LigandInput(name="ligand", undocked_path=undocked_path)
                        inputs["ligand"] = f"{undocked_upload.name} (undocked)"
                    else:
                        ligand = pl.LigandInput(name="ligand", smiles=undocked_smiles.strip())
                        inputs["ligand"] = f"SMILES {undocked_smiles.strip()}"
                else:
                    sdf_path0 = save_upload(sdf_upload, run_dir, "ligand.sdf")
                    ligand = pl.LigandInput(name="ligand", docked_sdf_path=sdf_path0)
                    inputs["ligand"] = f"{sdf_upload.name} (docked)"

                st.write("Loading model…")
                ckpt_path, cache_key = resolve_checkpoint()
                device = torch.device(device_choice)
                model = get_model(cache_key, ckpt_path, device_choice)

                st.write("Building graphs and running inference" + (" (docking first)…" if dock_needed else "…"))
                target = pl.TargetInput(name="target", pdb_path=pdb_path, ply_path=ply_path)
                result = pl.run_one(
                    "single", ligand, target, model, device, cutoff, SCALER["data"],
                    work_dir=run_dir, **dock_kwargs(),
                )
                if not result.ok:
                    raise RuntimeError(result.error)
                result.final_pred -= CALIBRATION_OFFSET

                elapsed = time.perf_counter() - t0
                status.update(label=f"Prediction complete · {elapsed:.1f}s", state="complete", expanded=False)
                ss.single_result = {
                    "run_id": run_id,
                    "result": result,
                    "sig": single_sig,
                    "ctx": {
                        "cache_key": cache_key, "ckpt_path": ckpt_path,
                        "ckpt_label": model_file.name if model_file is not None else ckpt_path,
                        "device": device_choice, "cutoff": float(cutoff),
                        "scaler_applied": SCALER["data"] is not None,
                        "created_at": datetime.now().isoformat(timespec="seconds"),
                        "elapsed": elapsed, "inputs": inputs,
                    },
                }
            except Exception as exc:
                status.update(label="Pipeline failed", state="error", expanded=False)
                single_error = (str(exc), traceback.format_exc())

    if single_error:
        st.error(f"Pipeline failed: {single_error[0]}")
        with st.expander("Technical traceback"):
            st.code(single_error[1])

    sr = ss.single_result
    fresh = sr is not None and sr["sig"] == single_sig

    ui_html(c_stepper([
        ("Configure", "Model & parameters" if config_ok else "Check the sidebar", config_ok),
        ("Prepare", "Target & ligand ready" if inputs_ok else "Add target and ligand", inputs_ok),
        ("Run", "Prediction up to date" if fresh else ("Ready to run" if ready else "Waiting for inputs"), fresh),
        ("Review", "Interpret & export", False),
    ]), container=stepper_slot)

    # --- Results ------------------------------------------------------
    if sr is None:
        ui_html(c_section("Results", "Prediction", "Nothing has been scored in this session yet."))
        ui_html(c_explainer(cutoff))
    else:
        result, ctx = sr["result"], sr["ctx"]
        unit, class_text, level = unit_and_class(result.final_pred)
        aside = c_pill("Run", ctx["created_at"].replace("T", " "), "neutral")
        if not fresh:
            aside = c_pill("Status", "Outdated", "warning") + aside
        ui_html(c_section("Results", "Prediction", f"Completed in {ctx['elapsed']:.1f}s on {ctx['device'].upper()}.", aside))
        if not fresh:
            ui_html(c_callout("warning", "Inputs or settings changed since this run",
                              "The result below reflects the previous inputs. Run the prediction again to update it."))

        left, right = st.columns([0.9, 1.1], gap="medium")
        with left:
            with st.container(border=True):
                ui_html(c_result(
                    result.final_pred, unit, class_text, level, TARGET_SPEC,
                    f"Calibrated output (offset −{CALIBRATION_OFFSET}) · {affinity_label}",
                    result_props(result, ctx),
                ))
                report_txt, report_json = build_report(result, ctx)
                d1, d2 = st.columns(2)
                with d1:
                    st.download_button("Report (.txt)", report_txt, file_name="tribind_report.txt",
                                       mime="text/plain", key="single_report_txt", **stretch(st.download_button))
                with d2:
                    st.download_button("Report (.json)", report_json, file_name="tribind_report.json",
                                       mime="application/json", key="single_report_json", **stretch(st.download_button))
            render_docking_poses(result.dock_result, key_prefix=f"single_{sr['run_id']}", file_stem="docked")

        with right:
            with st.container(border=True):
                ui_html(c_card_head("sparkle", "Interpretation", "What drives this prediction?",
                                    "Rule-based interaction patterns and model attribution for the scored pose.", accent=True))
                render_result_visuals(result, ctx, key_prefix=f"single_{sr['run_id']}")
