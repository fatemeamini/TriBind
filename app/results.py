"""Turning a prediction into the panels' visual output and a report."""

from __future__ import annotations

import io
import json
import os
from datetime import datetime

import pandas as pd
import streamlit as st

from app.components import (
    c_callout, c_card_head, c_empty, c_figure, c_gauge, c_props, c_result,
    c_status,
)
from app.constants import (
    APP_NAME, CALIBRATION_OFFSET, VIZ_BOTH, VIZ_GRAD, VIZ_RULE,
    interpret_affinity,
)
from app.primitives import esc, fmt_num, stretch, ui_html
from app.runtime import config as _run_config
from app.services import (
    GRADAAM_VIZ_IMPORT_ERROR, get_model, gradaam_panel, interaction_map_png,
)

def unit_and_class(pred, cfg=None):
    cfg = cfg or _run_config()
    text, level = interpret_affinity(pred, cfg.affinity_label)
    return cfg.TARGET_SPEC["unit"], text, level


def poses_frame(dock_result):
    rows = []
    for p in dock_result.poses:
        row = {"Rank": p.rank, "Affinity (kcal/mol)": p.affinity}
        if dock_result.backend == "gnina":
            row["CNN score"] = p.cnn_score
            row["CNN affinity"] = p.cnn_affinity
        rows.append(row)
    return pd.DataFrame(rows)


def render_docking_poses(dock_result, key_prefix, file_stem):
    if dock_result is None:
        return
    df = poses_frame(dock_result)
    with st.expander(f"Docking poses · {dock_result.backend} · {len(df)} pose(s)"):
        st.dataframe(df, hide_index=True, **stretch(st.dataframe))
        c1, c2 = st.columns(2)
        with c1:
            st.download_button(
                "Poses table (.csv)", df.to_csv(index=False), file_name=f"{file_stem}_poses.csv",
                mime="text/csv", key=f"{key_prefix}_dl_poses_csv", **stretch(st.download_button),
            )
        sdf_out = getattr(dock_result, "out_sdf_path", None)
        if sdf_out and os.path.exists(sdf_out):
            with open(sdf_out, "rb") as f, c2:
                st.download_button(
                    "3D poses (.sdf)", f.read(), file_name=f"{file_stem}_poses.sdf",
                    mime="chemical/x-mdl-sdfile", key=f"{key_prefix}_dl_poses_sdf", **stretch(st.download_button),
                )


def render_result_visuals(result, ctx, key_prefix, cfg=None):
    """Interaction map and/or Grad-AAM panel for one successful RunResult.

    ctx: dict with cache_key, ckpt_path, device, cutoff — captured at run time so the
    visuals always describe the same graph the prediction was made on.
    """
    cfg = cfg or _run_config()
    panels = []
    if cfg.viz_mode in (VIZ_RULE, VIZ_BOTH):
        panels.append("Interaction map")
    if cfg.viz_mode in (VIZ_GRAD, VIZ_BOTH):
        panels.append("Grad-AAM importance")
    containers = st.tabs(panels) if len(panels) > 1 else [st.container()]

    for panel, holder in zip(panels, containers):
        with holder:
            if panel == "Interaction map":
                try:
                    with st.spinner("Rendering interaction map…"):
                        png = interaction_map_png(result.sdf_path, result.pdb_path, result.ply_path, ctx["cutoff"])
                    ui_html(c_figure(png, "Protein–ligand interaction map", f"Rule-based · cutoff {ctx['cutoff']:g} Å"))
                    st.download_button(
                        "Download interaction map (.png)", png, file_name="interaction_map.png",
                        mime="image/png", key=f"{key_prefix}_dl_rule", **stretch(st.download_button),
                    )
                except Exception as exc:
                    ui_html(c_callout("warning", "Interaction map could not be rendered", str(exc)))
            else:
                if GRADAAM_VIZ_IMPORT_ERROR is not None:
                    ui_html(c_callout("warning", "Grad-AAM helpers unavailable", str(GRADAAM_VIZ_IMPORT_ERROR)))
                    continue
                try:
                    with st.spinner("Computing Grad-AAM attribution…"):
                        model = get_model(ctx["cache_key"], ctx["ckpt_path"], ctx["device"])
                        png, table = gradaam_panel(
                            model, ctx["cache_key"], ctx["device"],
                            result.sdf_path, result.pdb_path, result.ply_path, ctx["cutoff"], cfg.top_k_residues,
                        )
                    ui_html(c_figure(png, "Grad-AAM atom & residue attribution", f"Model-based · top {cfg.top_k_residues} residues"))
                    st.download_button(
                        "Download Grad-AAM panel (.png)", png, file_name="gradaam_panel.png",
                        mime="image/png", key=f"{key_prefix}_dl_gradaam", **stretch(st.download_button),
                    )
                    if table:
                        df_res = pd.DataFrame(table)
                        ui_html(c_card_head("table", "Attribution", f"Top {len(df_res)} interacting residues"))
                        st.dataframe(df_res, hide_index=True, **stretch(st.dataframe))
                        st.download_button(
                            "Download residue table (.csv)", df_res.to_csv(index=False),
                            file_name="gradaam_residue_table.csv", mime="text/csv",
                            key=f"{key_prefix}_dl_restable", **stretch(st.download_button),
                        )
                except ModuleNotFoundError as exc:
                    ui_html(c_callout("warning", "Missing dependency for Grad-AAM", f"Module `{exc.name}` was not found."))
                except Exception as exc:
                    ui_html(c_callout("warning", "Grad-AAM rendering failed", str(exc)))


def result_props(result, ctx):
    dock = result.dock_result
    best_pose = "—"
    if dock is not None and getattr(dock, "poses", None):
        best_pose = f"{fmt_num(dock.poses[0].affinity, 2)} kcal/mol"
    return [
        ("Raw model output", fmt_num(result.raw_pred, 4)),
        ("Scaler", "Applied" if ctx["scaler_applied"] else "Not applied"),
        ("Ligand atoms", result.lig_n_atoms),
        ("Pocket residues", result.prot_n_residues),
        ("Docking", dock.backend if dock is not None else "Pre-docked pose"),
        ("Best docking score", best_pose),
    ]


def build_report(result, ctx, extra=None, cfg=None):
    cfg = cfg or _run_config()
    unit, class_text, _ = unit_and_class(result.final_pred)
    dock = result.dock_result
    data = {
        "app": APP_NAME,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "run_at": ctx["created_at"],
        "prediction": {
            "value": round(float(result.final_pred), 6),
            "unit": unit,
            "target_type": cfg.affinity_label,
            "classification": class_text,
            "raw_model_output": round(float(result.raw_pred), 6),
            "calibration_offset": -CALIBRATION_OFFSET,
            "scaler_applied": bool(ctx["scaler_applied"]),
        },
        "structure": {"ligand_atoms": result.lig_n_atoms, "pocket_residues": result.prot_n_residues},
        "settings": {
            "checkpoint": ctx["ckpt_label"],
            "device": ctx["device"],
            "interaction_cutoff_A": ctx["cutoff"],
        },
        "inputs": ctx.get("inputs", {}),
        "docking": None if dock is None else {
            "backend": dock.backend,
            "poses": poses_frame(dock).to_dict(orient="records"),
        },
    }
    if extra:
        data.update(extra)
    p = data["prediction"]
    lines = [
        f"{APP_NAME} — prediction report",
        f"Generated:        {data['generated_at']}",
        f"Run at:           {data['run_at']}",
        "",
        f"Predicted:        {p['value']:.4f} {unit}  ({class_text})",
        f"Target type:      {cfg.affinity_label}",
        f"Raw output:       {p['raw_model_output']:.4f}",
        f"Calibration:      {p['calibration_offset']:+.3f}",
        f"Scaler applied:   {'yes' if p['scaler_applied'] else 'no'}",
        "",
        f"Ligand atoms:     {result.lig_n_atoms}",
        f"Pocket residues:  {result.prot_n_residues}",
        f"Checkpoint:       {ctx['ckpt_label']}",
        f"Device:           {ctx['device']}",
        f"Cutoff:           {ctx['cutoff']} Å",
    ]
    for k, v in ctx.get("inputs", {}).items():
        lines.append(f"Input · {k}: {v}")
    if dock is not None:
        lines += ["", f"Docking backend:  {dock.backend}", poses_frame(dock).to_string(index=False)]
    return "\n".join(lines) + "\n", json.dumps(data, indent=2, default=str)
