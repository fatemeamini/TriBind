"""Readiness checks for the configuration slots.

Each returns the (state, detail) pair the sidebar shows, where state is one
of the strings c_checklist understands: ok / missing / error / optional.
Returning a string rather than a bool was a deliberate choice -- "present
but unloadable" is not the same as "absent", and the sidebar says which.
"""

from __future__ import annotations

import json
import os
import re

import streamlit as st
from rdkit import Chem

from app.services import DOCK_IMPORT_ERROR, find_executable
from app.state import stem, upload_sig

def checkpoint_state(uploaded, path_text):
    """-> dict(ok, level, text, detail, cache_key)."""
    if uploaded is not None:
        return dict(ok=True, level="success", text="Checkpoint uploaded", detail=uploaded.name,
                    cache_key=f"upload:{uploaded.name}:{getattr(uploaded, 'size', '')}:{getattr(uploaded, 'file_id', '')}")
    path = (path_text or "").strip()
    if not path:
        return dict(ok=False, level="danger", text="No checkpoint", detail="Upload a file or enter a path.", cache_key=None)
    if not os.path.isfile(path):
        return dict(ok=False, level="danger", text="Checkpoint not found", detail=path, cache_key=None)
    return dict(ok=True, level="success", text="Checkpoint found", detail=path,
                cache_key=f"path:{os.path.abspath(path)}:{os.path.getmtime(path)}")


def scaler_state(uploaded):
    """-> dict(ok, level, text, data)."""
    if uploaded is None:
        return dict(ok=True, level="neutral", text="No scaler — raw targets", data=None, sig=None)
    try:
        data = json.loads(uploaded.getvalue().decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("expected a JSON object")
        return dict(ok=True, level="success", text="Scaler loaded", data=data, sig=upload_sig(uploaded))
    except Exception as exc:
        return dict(ok=False, level="danger", text=f"Invalid scaler JSON: {exc}", data=None, sig=upload_sig(uploaded))


def docking_state(backend, exe_path):
    """-> dict(ok, level, text, detail)."""
    if DOCK_IMPORT_ERROR is not None:
        return dict(ok=False, level="danger", text="Docking helper unavailable", detail=str(DOCK_IMPORT_ERROR))
    try:
        resolved = find_executable(backend, exe_path)
        return dict(ok=True, level="success", text=f"{backend} ready", detail=str(resolved))
    except Exception as exc:
        return dict(ok=False, level="warning", text=f"{backend} not found", detail=str(exc))


def parse_smiles_block(text):
    """Parse 'name,SMILES' or bare SMILES lines. -> (entries[(name, smiles)], problems[str])."""
    entries, problems = [], []
    for lineno, raw in enumerate((text or "").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "," in line:
            name, smi = (part.strip() for part in line.split(",", 1))
        else:
            name, smi = "", line
        if not smi:
            problems.append(f"Line {lineno}: missing SMILES")
            continue
        if Chem.MolFromSmiles(smi) is None:
            problems.append(f"Line {lineno}: invalid SMILES “{smi[:40]}”")
            continue
        entries.append((name or f"smiles_{lineno}", smi))
    return entries, problems


def pair_structures(pdbs, plys):
    """Pair PDB and PLY uploads. -> (pairs[(name, pdb, ply)], mode, problems)."""
    pdbs, plys = list(pdbs or []), list(plys or [])
    if not pdbs or not plys:
        return [], None, []
    pdb_by = {stem(f.name): f for f in pdbs}
    ply_by = {stem(f.name): f for f in plys}
    if len(pdb_by) == len(pdbs) and len(ply_by) == len(plys) and set(pdb_by) == set(ply_by):
        return [(n, pdb_by[n], ply_by[n]) for n in pdb_by], "name", []
    if len(pdbs) == len(plys):
        return ([(stem(p.name), p, q) for p, q in zip(pdbs, plys)], "order",
                ["File names don't match, so files are paired by upload order. Check the pairing table."])
    return [], None, [f"{len(pdbs)} PDB vs {len(plys)} PLY files — counts must match."]
