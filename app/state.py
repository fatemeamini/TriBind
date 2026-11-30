"""Session state, the per-session work directory, and widget keys.

`wkey` namespaces widget keys by session so two browser tabs do not fight
over the same state.
"""

from __future__ import annotations

import os
import re
import shutil
import tempfile
import uuid

import streamlit as st

def init_state():
    ss = st.session_state
    if "workdir" not in ss or not os.path.isdir(ss.workdir):
        ss.workdir = tempfile.mkdtemp(prefix="tribind_")
    ss.setdefault("single_result", None)
    ss.setdefault("batch_results", None)
    ss.setdefault("form_rev", 0)   # bumped by "Clear workspace" to reset uploaders


init_state()


def wkey(name):
    """Widget key for workspace inputs; changes when the workspace is cleared."""
    return f"{name}__r{st.session_state.form_rev}"


def fresh_subdir(*parts):
    d = os.path.join(st.session_state.workdir, *parts)
    os.makedirs(d, exist_ok=True)
    return d


_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")


def safe_name(name, fallback="item"):
    cleaned = _SAFE_NAME.sub("_", str(name)).strip("._")
    return (cleaned or fallback)[:80]


def save_upload(upload, dest_dir, name):
    path = os.path.join(dest_dir, name)
    with open(path, "wb") as f:
        f.write(upload.getbuffer())
    return path


def stem(filename):
    return os.path.splitext(os.path.basename(filename))[0]


def upload_sig(upload):
    """Cheap identity for an uploaded file (used for stale-result detection)."""
    if upload is None:
        return None
    return (upload.name, getattr(upload, "size", None), getattr(upload, "file_id", None))


def make_unique(names):
    seen, out = {}, []
    for n in names:
        if n in seen:
            seen[n] += 1
            out.append(f"{n} ({seen[n]})")
        else:
            seen[n] = 1
            out.append(n)
    return out
