"""Many ligands against one target, or one ligand against many targets.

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
    _plate_art,
    c_callout,
    c_card_head,
    c_distribution,
    c_empty,
    c_kpis,
    c_leaderboard,
    c_pill,
    c_result,
    c_section,
    c_stepper,
)
from app.constants import (
    CALIBRATION_OFFSET,
    DESIGN_MANY_TARGETS,
    DESIGN_ONE_TARGET,
    LIG_DOCKED,
    LIG_UNDOCKED,
    SRC_FILE,
    SRC_SMILES,
    interpret_affinity,
)
from app.primitives import esc, fmt_num, fmt_signed, icon, stretch, ui_html
from app.results import (
    build_report, poses_frame, render_docking_poses, render_result_visuals,
    result_props, unit_and_class,
)
import torch
import uuid
from app.config_state import pair_structures, parse_smiles_block
from app.services import get_model, pl, resolve_checkpoint
from app.sidebar import dock_kwargs, dock_sig
from app.state import fresh_subdir, make_unique, safe_name, save_upload, stem, upload_sig, wkey


def render(cfg) -> None:
    CKPT = cfg.CKPT
    DOCK = cfg.DOCK
    SCALER = cfg.SCALER
    TARGET_SPEC = cfg.TARGET_SPEC
    affinity_label = cfg.affinity_label
    cutoff = cfg.cutoff
    device_choice = cfg.device_choice
    model_file = cfg.model_file

    ss = st.session_state
    batch_stepper_slot = st.empty()

    batch_type = st.radio("Screening design", [DESIGN_ONE_TARGET, DESIGN_MANY_TARGETS],
                          horizontal=True, key=wkey("batch_type"))

    # Specs are plain dicts; pipeline objects are created only at run time.
    target_specs, ligand_specs, issues, pairing_mode = [], [], [], None
    bc1, bc2 = st.columns([0.9, 1.1], gap="medium")

    if batch_type == DESIGN_ONE_TARGET:
        with bc1:
            with st.container(border=True):
                ui_html(c_card_head("target", "Target", "Single pocket", "One protein target scored against every ligand."))
                b_pdb = st.file_uploader("Pocket structure (.pdb)", type=["pdb"], key=wkey("batch_pdb_one"))
                b_ply = st.file_uploader("Pocket surface (.ply)", type=["ply"], key=wkey("batch_ply_one"))
        with bc2:
            with st.container(border=True):
                ui_html(c_card_head("layers", "Library", "Ligand collection",
                                    "Pre-docked SDF poses, or undocked structures and SMILES to dock first."))
                b_lig_mode = st.radio("Ligand state", [LIG_DOCKED, LIG_UNDOCKED], horizontal=True, key=wkey("batch_ligmode"))
                if b_lig_mode == LIG_DOCKED:
                    files = st.file_uploader("Docked ligand poses (.sdf)", type=["sdf"],
                                             accept_multiple_files=True, key=wkey("batch_docked_files"))
                    ligand_specs = [dict(name=stem(f.name), kind="docked", file=f) for f in (files or [])]
                else:
                    files = st.file_uploader("Undocked ligand structures (.sdf / .mol / .mol2)", type=["sdf", "mol", "mol2"],
                                             accept_multiple_files=True, key=wkey("batch_undocked_files"))
                    smiles_text = st.text_area("SMILES — one per line, optionally name,SMILES", height=120,
                                               key=wkey("batch_smiles_text"),
                                               placeholder="aspirin,CC(=O)Oc1ccccc1C(=O)O\nCN1CCC[C@H]1c2cccnc2")
                    ligand_specs = [dict(name=stem(f.name), kind="undocked", file=f) for f in (files or [])]
                    entries, smiles_problems = parse_smiles_block(smiles_text)
                    ligand_specs += [dict(name=n, kind="smiles", smiles=s) for n, s in entries]
                    if smiles_problems:
                        ui_html(c_callout("warning", f"{len(smiles_problems)} SMILES line(s) skipped", bullets=smiles_problems[:8]))
        if b_pdb and b_ply:
            target_specs = [dict(name=stem(b_pdb.name), pdb=b_pdb, ply=b_ply)]
        b_sig_inputs = (upload_sig(b_pdb), upload_sig(b_ply))

    else:
        with bc1:
            with st.container(border=True):
                ui_html(c_card_head("layers", "Targets", "Target collection",
                                    "PDB and PLY files are paired by matching file name, or by upload order."))
                b_pdbs = st.file_uploader("Pocket structures (.pdb)", type=["pdb"],
                                          accept_multiple_files=True, key=wkey("batch_pdbs_many"))
                b_plys = st.file_uploader("Pocket surfaces (.ply)", type=["ply"],
                                          accept_multiple_files=True, key=wkey("batch_plys_many"))
                pairs_found, pairing_mode, pair_problems = pair_structures(b_pdbs, b_plys)
                target_specs = [dict(name=n, pdb=p, ply=q) for n, p, q in pairs_found]
                if pair_problems:
                    ui_html(c_callout("warning" if pairing_mode == "order" else "danger",
                                      "Check target pairing", bullets=pair_problems))
                    if pairing_mode is None:
                        issues.append("Target files cannot be paired")
        with bc2:
            with st.container(border=True):
                ui_html(c_card_head("molecule", "Ligand", "One ligand across targets",
                                    "The same structure or SMILES is scored against every target."))
                b_lig_mode2 = st.radio("Ligand state", [LIG_DOCKED, LIG_UNDOCKED], horizontal=True, key=wkey("batch_ligmode2"))
                if b_lig_mode2 == LIG_DOCKED:
                    f1 = st.file_uploader("Docked ligand pose (.sdf)", type=["sdf"], key=wkey("batch_docked_one"))
                    if f1:
                        ligand_specs = [dict(name=stem(f1.name), kind="docked", file=f1)]
                else:
                    src2 = st.radio("Input source", [SRC_FILE, SRC_SMILES], horizontal=True, key=wkey("batch_ligsrc2"))
                    if src2 == SRC_FILE:
                        f1 = st.file_uploader("Undocked ligand (.sdf / .mol / .mol2)", type=["sdf", "mol", "mol2"],
                                              key=wkey("batch_undocked_one"))
                        if f1:
                            ligand_specs = [dict(name=stem(f1.name), kind="undocked", file=f1)]
                    else:
                        smi1 = st.text_input("SMILES", key=wkey("batch_smiles_one"), placeholder="e.g. CC(=O)Oc1ccccc1C(=O)O")
                        if smi1.strip():
                            if Chem.MolFromSmiles(smi1.strip()) is None:
                                ui_html(c_callout("danger", "SMILES could not be parsed", "Check the string and try again."))
                                issues.append("Invalid SMILES")
                            else:
                                ligand_specs = [dict(name="ligand", kind="smiles", smiles=smi1.strip())]
        b_sig_inputs = tuple((upload_sig(t["pdb"]), upload_sig(t["ply"])) for t in target_specs)

    # --- Plan + readiness --------------------------------------------
    needs_docking = any(l["kind"] != "docked" for l in ligand_specs)
    n_targets, n_ligands = len(target_specs), len(ligand_specs)
    n_runs = n_targets * n_ligands

    if not CKPT["ok"]:
        issues.append(CKPT["text"])
    if not SCALER["ok"]:
        issues.append("Target scaler JSON is invalid")
    if needs_docking and not DOCK["ok"]:
        issues.append(f"Docking engine unavailable ({DOCK['text']})")
    if n_targets == 0:
        issues.append("Add target structure(s)")
    if n_ligands == 0:
        issues.append("Add ligand input(s)")
    batch_ready = not issues and n_runs > 0

    ui_html(c_kpis([
        ("target", "Targets", n_targets, f"paired by {pairing_mode}" if pairing_mode else ("PDB + PLY" if n_targets else "none yet"), False),
        ("molecule", "Ligands", n_ligands, ("docking required" if needs_docking else "pre-docked") if n_ligands else "none yet", False),
        ("layers", "Planned runs", n_runs, f"{n_targets} targets × {n_ligands} ligands", False),
        ("cpu", "Checkpoint", "Ready" if CKPT["ok"] else "Missing", CKPT["detail"], False),
    ]))

    if batch_type == DESIGN_MANY_TARGETS and target_specs:
        with st.expander(f"Target pairing · {n_targets} target(s)", expanded=pairing_mode == "order"):
            st.dataframe(pd.DataFrame([{"Target": t["name"], "Structure": t["pdb"].name, "Surface": t["ply"].name}
                                       for t in target_specs]), hide_index=True, **stretch(st.dataframe))

    run_batch = st.button(f"Run batch screening · {n_runs} run(s)" if n_runs else "Run batch screening",
                          type="primary", disabled=not batch_ready, key="run_batch_btn", **stretch(st.button))
    if issues:
        ui_html(f'<div class="tb tb-run-hint tb-muted">{esc(" · ".join(dict.fromkeys(issues)))}</div>')

    batch_sig = (
        batch_type, b_sig_inputs,
        tuple((l["name"], l["kind"], upload_sig(l.get("file")), l.get("smiles")) for l in ligand_specs),
        CKPT["cache_key"], SCALER["sig"], float(cutoff), dock_sig() if needs_docking else None,
    )

    # --- Execution ----------------------------------------------------
    batch_error = None
    if run_batch and batch_ready:
        ss.batch_results = None
        batch_id = uuid.uuid4().hex[:10]
        root = fresh_subdir("batch", batch_id)
        t0 = time.perf_counter()
        try:
            ckpt_path, cache_key = resolve_checkpoint()
            device = torch.device(device_choice)
            with st.spinner("Loading model…"):
                model = get_model(cache_key, ckpt_path, device_choice)

            targets = []
            for i, t in enumerate(target_specs):
                tdir = fresh_subdir("batch", batch_id, "targets", f"t{i}_{safe_name(t['name'], 'target')}")
                targets.append(pl.TargetInput(
                    name=t["name"],
                    pdb_path=save_upload(t["pdb"], tdir, "pocket.pdb"),
                    ply_path=save_upload(t["ply"], tdir, "surface.ply"),
                ))

            ligands = []
            lig_dir = fresh_subdir("batch", batch_id, "ligands")
            for i, l in enumerate(ligand_specs):
                if l["kind"] == "docked":
                    path = save_upload(l["file"], lig_dir, f"{i}_{safe_name(l['name'], 'ligand')}.sdf")
                    ligands.append(pl.LigandInput(name=l["name"], docked_sdf_path=path))
                elif l["kind"] == "undocked":
                    ext = os.path.splitext(l["file"].name)[1] or ".sdf"
                    path = save_upload(l["file"], lig_dir, f"{i}_{safe_name(l['name'], 'ligand')}{ext}")
                    ligands.append(pl.LigandInput(name=l["name"], undocked_path=path))
                else:
                    ligands.append(pl.LigandInput(name=l["name"], smiles=l["smiles"]))

            plan = [(t, l) for t in targets for l in ligands]
            labels = make_unique([
                f"{l.name} @ {t.name}" if (n_targets > 1 or n_ligands > 1) else l.name for t, l in plan
            ])

            records, n_ok = [], 0
            progress = st.progress(0.0, text=f"Starting {len(plan)} run(s)…")
            for i, ((target, ligand), label) in enumerate(zip(plan, labels)):
                progress.progress(i / len(plan), text=f"Run {i + 1}/{len(plan)} · {label} · {n_ok} succeeded so far")
                rec = dict(idx=i, label=label, target=target.name, ligand=ligand.name, ok=False, result=None, error=None)
                try:
                    r = pl.run_one(label, ligand, target, model, device, cutoff, SCALER["data"],
                                   work_dir=fresh_subdir("batch", batch_id, "runs", f"run_{i}"), **dock_kwargs())
                    rec["result"] = r
                    if r.ok:
                        r.final_pred -= CALIBRATION_OFFSET
                        rec["ok"] = True
                        n_ok += 1
                    else:
                        rec["error"] = str(r.error)
                except Exception as exc:
                    rec["error"] = f"{type(exc).__name__}: {exc}"
                records.append(rec)
            elapsed = time.perf_counter() - t0
            progress.progress(1.0, text=f"Completed {len(plan)} run(s) in {elapsed:.1f}s · {n_ok} succeeded")

            ss.batch_results = {
                "batch_id": batch_id,
                "records": records,
                "sig": batch_sig,
                "design": batch_type,
                "ctx": {
                    "cache_key": cache_key, "ckpt_path": ckpt_path,
                    "ckpt_label": model_file.name if model_file is not None else ckpt_path,
                    "device": device_choice, "cutoff": float(cutoff),
                    "scaler_applied": SCALER["data"] is not None,
                    "created_at": datetime.now().isoformat(timespec="seconds"),
                    "elapsed": elapsed, "inputs": {"design": batch_type},
                },
            }
        except Exception as exc:
            batch_error = (str(exc), traceback.format_exc())

    if batch_error:
        st.error(f"Batch failed: {batch_error[0]}")
        with st.expander("Technical traceback"):
            st.code(batch_error[1])

    br = ss.batch_results
    b_fresh = br is not None and br["sig"] == batch_sig
    ui_html(c_stepper([
        ("Design", batch_type, True),
        ("Prepare", f"{n_runs} run(s) planned" if batch_ready else "Resolve inputs below", batch_ready),
        ("Screen", "Results up to date" if b_fresh else ("Ready to run" if batch_ready else "Waiting for inputs"), b_fresh),
        ("Triage", "Rank, inspect & export", False),
    ]), container=batch_stepper_slot)

    # --- Results ------------------------------------------------------
    if br is None:
        ui_html(c_section("Results", "Screening summary"))
        ui_html(c_empty("flask", "No screening results yet",
                        "Choose a design, add targets and ligands, then start the batch. A ranked leaderboard, "
                        "the affinity distribution and per-run inspection will appear here.", art=_plate_art()))
    else:
        records, ctx = br["records"], br["ctx"]
        ok_recs = [r for r in records if r["ok"]]
        failed = len(records) - len(ok_recs)
        unit = TARGET_SPEC["unit"]
        tighter_high = TARGET_SPEC["higher_is_tighter"]

        aside = c_pill("Run", ctx["created_at"].replace("T", " "), "neutral")
        if not b_fresh:
            aside = c_pill("Status", "Outdated", "warning") + aside
        ui_html(c_section("Results", "Screening summary",
                          f"{len(records)} run(s) in {ctx['elapsed']:.1f}s on {ctx['device'].upper()} · {br['design']}", aside))
        if not b_fresh:
            ui_html(c_callout("warning", "Inputs or settings changed since this batch",
                              "The table reflects the previous inputs. Run the batch again to update it."))

        ranked = sorted(ok_recs, key=lambda r: r["result"].final_pred, reverse=tighter_high)
        best = ranked[0] if ranked else None
        strong_n = sum(1 for r in ok_recs if interpret_affinity(r["result"].final_pred, affinity_label)[1] == "strong")
        ui_html(c_kpis([
            ("trophy", "Best candidate", fmt_num(best["result"].final_pred) if best else "—",
             f"{unit} · {best['label']}" if best else "no successful runs", True),
            ("check-circle", "Succeeded", f"{len(ok_recs)} / {len(records)}", "runs completed", False),
            ("x-circle", "Failed", failed, "see Error column" if failed else "no failures", False),
            ("sparkle", "Strong binders", strong_n if TARGET_SPEC["strong"] is not None else "—",
             "at or beyond strong threshold" if TARGET_SPEC["strong"] is not None else "n/a for raw output", False),
        ]))

        if ranked:
            chart_rows = []
            for r in ranked:
                ctext, clevel = interpret_affinity(r["result"].final_pred, affinity_label)
                chart_rows.append(dict(label=r["label"], value=float(r["result"].final_pred), level=clevel, class_text=ctext))
            ch1, ch2 = st.columns([1.1, 0.9], gap="medium")
            with ch1:
                ui_html(c_leaderboard(chart_rows, TARGET_SPEC, unit))
            with ch2:
                ui_html(c_distribution(
                    [dict(label=r["label"], value=r["value"], best=(i == 0)) for i, r in enumerate(chart_rows)],
                    TARGET_SPEC, unit,
                ))

        rank_of = {r["idx"]: i + 1 for i, r in enumerate(ranked)}
        rows = []
        for r in sorted(records, key=lambda r: (not r["ok"], rank_of.get(r["idx"], 0))):
            res = r["result"]
            class_text = interpret_affinity(res.final_pred, affinity_label)[0] if r["ok"] else ""
            rows.append({
                "Rank": rank_of.get(r["idx"]),
                "Run": r["label"],
                "Target": r["target"],
                "Ligand": r["ligand"],
                f"Predicted ({unit})": float(res.final_pred) if r["ok"] else None,
                "Class": class_text,
                "Raw output": float(res.raw_pred) if r["ok"] else None,
                "Status": "Success" if r["ok"] else "Failed",
                "Error": r["error"] or "",
            })
        df_batch = pd.DataFrame(rows)
        df_batch["Rank"] = df_batch["Rank"].astype("Int64")
        if not failed:
            df_batch = df_batch.drop(columns=["Error"])

        with st.container(border=True):
            ui_html(c_card_head("table", "Ranking", "Ranked results",
                                "Sorted from tightest to weakest predicted binding. Failed runs are listed last."))
            column_config = None
            if hasattr(st, "column_config"):
                column_config = {
                    "Rank": st.column_config.NumberColumn("Rank", format="%d", width="small"),
                    f"Predicted ({unit})": st.column_config.NumberColumn(format="%.3f"),
                    "Raw output": st.column_config.NumberColumn(format="%.4f"),
                }
            st.dataframe(df_batch, hide_index=True, column_config=column_config, **stretch(st.dataframe))
            d1, d2, d3 = st.columns(3)
            with d1:
                st.download_button("Results (.csv)", df_batch.to_csv(index=False), file_name="tribind_batch.csv",
                                   mime="text/csv", key=f"batch_dl_csv_{br['batch_id']}", **stretch(st.download_button))
            with d3:
                st.download_button("Results (.txt)", df_batch.to_string(index=False), file_name="tribind_batch.txt",
                                   mime="text/plain", key=f"batch_dl_txt_{br['batch_id']}", **stretch(st.download_button))
            with d2:
                st.download_button("Results (.json)", df_batch.to_json(orient="records", indent=2, force_ascii=False),
                                   file_name="tribind_batch.json", mime="application/json",
                                   key=f"batch_dl_json_{br['batch_id']}", **stretch(st.download_button))

        # --- Deep inspection ----------------------------------------------
        ui_html(c_section("Inspection", "Inspect one run",
                          "Select a successful run to open the same interpretation views as single-complex analysis."))
        if not ranked:
            ui_html(c_empty("search", "Nothing to inspect", "No run completed successfully. Check the Error column above."))
        else:
            by_idx = {r["idx"]: r for r in ranked}
            picked_idx = st.selectbox(
                "Run", [r["idx"] for r in ranked], index=None,
                placeholder="Choose a run to inspect…",
                format_func=lambda i: f"#{rank_of[i]} · {by_idx[i]['label']} · {fmt_num(by_idx[i]['result'].final_pred)} {unit}",
                key=f"batch_pick_{br['batch_id']}",
            )
            if picked_idx is None:
                ui_html(c_empty("search", "Select a run",
                                "Interpretation is computed on demand for the selected run and cached for the session."))
            else:
                rec = by_idx[picked_idx]
                res = rec["result"]
                p_unit, p_class, p_level = unit_and_class(res.final_pred)
                key_prefix = f"batch_{br['batch_id']}_{picked_idx}"
                left, right = st.columns([0.9, 1.1], gap="medium")
                with left:
                    with st.container(border=True):
                        ui_html(c_result(
                            res.final_pred, p_unit, p_class, p_level, TARGET_SPEC,
                            f"Rank #{rank_of[picked_idx]} of {len(ranked)} · {rec['label']}",
                            result_props(res, ctx),
                        ))
                        run_ctx = dict(ctx, inputs={"design": br["design"], "target": rec["target"], "ligand": rec["ligand"]})
                        rep_txt, rep_json = build_report(res, run_ctx, extra={"run": rec["label"]})
                        r1, r2 = st.columns(2)
                        with r1:
                            st.download_button("Report (.txt)", rep_txt, file_name=f"{safe_name(rec['label'])}_report.txt",
                                               mime="text/plain", key=f"{key_prefix}_rep_txt", **stretch(st.download_button))
                        with r2:
                            st.download_button("Report (.json)", rep_json, file_name=f"{safe_name(rec['label'])}_report.json",
                                               mime="application/json", key=f"{key_prefix}_rep_json", **stretch(st.download_button))
                    render_docking_poses(res.dock_result, key_prefix=key_prefix, file_stem=safe_name(rec["label"]))
                with right:
                    with st.container(border=True):
                        ui_html(c_card_head("sparkle", "Interpretation", "What drives this prediction?",
                                            "Rule-based interaction patterns and model attribution for the scored pose.", accent=True))
                        render_result_visuals(res, ctx, key_prefix=key_prefix)
