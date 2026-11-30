"""The bridge to tribind: model loading, inference, explanation, docking.

Everything here is cached or memoised, because Streamlit reruns the whole
script on every interaction and a checkpoint load takes seconds.

This is also the only module that imports tribind, which keeps the UI layer
independent of the research code: if the predictor's import path changes,
this file changes and nothing else does.
"""

from __future__ import annotations

import io
import os
import tempfile

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch
from rdkit import Chem

from app.constants import CALIBRATION_OFFSET
from app.runtime import config as _run_config
from app.state import fresh_subdir, safe_name, save_upload

# Project modules
# ------------------------------------------------------------------
try:
    from tribind.predictor.model import TriBranchDTI  # noqa: F401
    import tribind.pipeline as pl
    IMPORT_ERROR = None
except Exception as e:
    IMPORT_ERROR = e

try:
    from tribind.viz.gradaam import (
        rank_residues_from_graph, compute_residue_angles, render_2d_gradaam_panel,
        load_ligand_3d, build_residue_table,
    )
    GRADAAM_VIZ_IMPORT_ERROR = None
except Exception as e:
    GRADAAM_VIZ_IMPORT_ERROR = e


def _import_grad_aam():
    from tribind.predictor.explain import GradAAM
    return GradAAM


try:
    from tribind.docking.smina import find_executable
    DOCK_IMPORT_ERROR = None
except Exception as e:
    DOCK_IMPORT_ERROR = e

@st.cache_resource(show_spinner=False)
def get_model(cache_key, ckpt_path, device_str):
    return pl.load_model(ckpt_path, torch.device(device_str))


def resolve_checkpoint(cfg=None):
    """Materialise the configured checkpoint. -> (path, cache_key)."""
    cfg = cfg or _run_config()
    if not cfg.CKPT["ok"]:
        raise FileNotFoundError(f"{cfg.CKPT['text']}: {cfg.CKPT['detail']}")
    if cfg.model_file is not None:
        ckpt_dir = fresh_subdir("ckpt", safe_name(cfg.CKPT["cache_key"], "upload"))
        path = os.path.join(ckpt_dir, "checkpoint.pth")
        if not os.path.exists(path):
            save_upload(cfg.model_file, ckpt_dir, "checkpoint.pth")
        return path, cfg.CKPT["cache_key"]
    return cfg.model_path_text.strip(), cfg.CKPT["cache_key"]


def _to_batch(data_obj, device):
    from torch_geometric.data import Batch
    return Batch.from_data_list([data_obj]).to(device)


def _read_ligand_mol_safe(sdf_path):
    from tribind.parsers.interaction import _read_ligand_mol
    return _read_ligand_mol(sdf_path)


def _fig_to_png(fig, dpi=220):
    buf = io.BytesIO()
    try:
        fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    finally:
        plt.close(fig)
    return buf.getvalue()


@st.cache_data(show_spinner=False, max_entries=64)
def interaction_map_png(sdf_path, pdb_path, ply_path, cutoff_a):
    from tribind.parsers.interaction import interaction_to_graph, visualize_interaction_2d
    int_data = interaction_to_graph(sdf_path, pdb_path, cutoff=cutoff_a)
    lig_mol = _read_ligand_mol_safe(sdf_path)
    fig = visualize_interaction_2d(
        int_data, lig_mol=lig_mol, protein_res_ids=int_data.protein_res_ids,
        show_protein_protein=False, max_interaction_edges=300,
    )
    return _fig_to_png(fig)


@st.cache_data(show_spinner=False, max_entries=64)
def gradaam_panel(_model, model_key, device_str, sdf_path, pdb_path, ply_path, cutoff_a, top_k):
    """-> (png bytes, residue table rows). `_model` is excluded from the cache hash; `model_key` identifies it."""
    device = torch.device(device_str)
    GradAAM = _import_grad_aam()
    lig_graph, prot_graph, int_data = pl.build_graphs(sdf_path, pdb_path, ply_path, cutoff_a)
    prot_batch = _to_batch(prot_graph, device)
    lig_batch = _to_batch(lig_graph, device)
    int_batch = _to_batch(int_data, device)
    grad_aam = GradAAM(_model, module=_model.lig_b3.conv)
    node_scores, _ = grad_aam(prot_batch, lig_batch, int_batch)

    mol_noH = Chem.RemoveHs(_read_ligand_mol_safe(sdf_path))
    n_atoms = mol_noH.GetNumAtoms()
    scores = np.asarray(node_scores[:n_atoms], dtype=np.float32)
    s_min, s_max = float(scores.min()), float(scores.max())
    scores_norm = (scores - s_min) / (s_max - s_min) if s_max > s_min else np.full_like(scores, 0.5)

    ranked = rank_residues_from_graph(int_data, scores_norm, top_k=top_k)
    lig_3d = load_ligand_3d(mol_noH)
    ranked = compute_residue_angles(ranked, int_data, lig_3d.mean(axis=0))

    fd, png_path = tempfile.mkstemp(prefix="tribind_gradaam_", suffix=".png")
    os.close(fd)
    try:
        render_2d_gradaam_panel(
            mol_noH=mol_noH, scores=scores_norm, ranked_residues=ranked, out_png=png_path,
            title="Grad-AAM | binding-site residues driving the prediction",
        )
        with open(png_path, "rb") as f:
            png = f.read()
    finally:
        try:
            os.remove(png_path)
        except OSError:
            pass
    return png, build_residue_table(mol_noH, ranked)
