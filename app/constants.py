"""Domain constants and the affinity interpretation table."""

from __future__ import annotations

APP_NAME = "TriBind Affinity Studio"

# Calibration correction carried over from the original application.
# Applied exactly once to every successful prediction (single and batch).
CALIBRATION_OFFSET = -0.01

AFFINITY_TARGETS = {
    "pKd / pIC50 (higher = tighter)": dict(
        key="pkd", unit="pKd / pIC50", higher_is_tighter=True,
        domain=(2.0, 12.0), moderate=6.0, strong=8.0,
    ),
    "ΔG (kcal/mol, lower = tighter)": dict(
        key="dg", unit="kcal/mol", higher_is_tighter=False,
        domain=(-14.0, -2.0), moderate=-6.0, strong=-9.0,
    ),
    "Raw model output": dict(
        key="raw", unit="model units", higher_is_tighter=True,
        domain=None, moderate=None, strong=None,
    ),
}

VIZ_RULE = "Interaction map (rule-based)"
VIZ_GRAD = "Grad-AAM atom importance"
VIZ_BOTH = "Both"

LIG_DOCKED = "Docked pose"
LIG_UNDOCKED = "Undocked — dock first"
SRC_FILE = "Structure file"
SRC_SMILES = "SMILES"

DESIGN_ONE_TARGET = "One target × many ligands"
DESIGN_MANY_TARGETS = "Many targets × one ligand"


def interpret_affinity(pred_value, label_type):
    """Return (classification text, strength level) for a calibrated prediction.

    Levels are ordinal: weak < moderate < strong ("raw" when no calibrated scale exists).
    """
    spec = AFFINITY_TARGETS.get(label_type)
    if spec is None or spec["strong"] is None:
        return "Raw prediction", "raw"
    if spec["higher_is_tighter"]:
        tight_enough = lambda thr: pred_value >= thr
    else:
        tight_enough = lambda thr: pred_value <= thr
    if tight_enough(spec["strong"]):
        return "Strong binder", "strong"
    if tight_enough(spec["moderate"]):
        return "Moderate binder", "moderate"
    return "Weak binder", "weak"
