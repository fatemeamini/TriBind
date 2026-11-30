"""Components specific to the configuration rack in the sidebar."""

from __future__ import annotations

from app.primitives import esc, icon

def c_pipeline(stages):
    """stages: list of (icon, label, ready: bool, detail).

    A picture of the architecture, not decoration. Each stage is one
    swappable component; the connector between them is the data that
    flows. A stage that is not configured reads as an empty socket, so
    "what is missing" is answerable at a glance.
    """
    cells = ""
    for i, (ic, label, ready, detail) in enumerate(stages):
        if i:
            cells += '<span class="tb-pipe-link" aria-hidden="true"></span>'
        cells += f"""
        <div class="tb-pipe-node{' is-ready' if ready else ''}"
             title="{esc(label)} — {esc(detail or ('configured' if ready else 'not configured'))}">
          <span class="tb-pipe-dot">{icon(ic, 14)}</span>
          <span class="tb-pipe-label">{esc(label)}</span>
        </div>"""
    return f"""
    <div class="tb tb-pipe" role="img" aria-label="Pipeline: {esc(' then '.join(s[1] for s in stages))}">
      {cells}
    </div>
    <style>
      .tb-pipe{{display:flex;align-items:center;gap:2px;flex-wrap:nowrap;
        padding:var(--tb-s-2) var(--tb-s-1);margin-bottom:var(--tb-s-2)}}
      .tb-pipe-node{{display:flex;flex-direction:column;align-items:center;
        gap:3px;flex:1 1 0;min-width:0;opacity:.45;transition:opacity .2s var(--tb-ease)}}
      .tb-pipe-node.is-ready{{opacity:1}}
      .tb-pipe-dot{{display:grid;place-items:center;width:26px;height:26px;
        border-radius:var(--tb-r-full);border:1px solid var(--tb-line-strong);
        background:var(--tb-fill-1)}}
      .tb-pipe-node.is-ready .tb-pipe-dot{{border-color:var(--tb-accent);
        color:var(--tb-accent);background:rgba(var(--tb-accent-rgb),.10)}}
      .tb-pipe-label{{font-size:var(--tb-fs-2xs);text-align:center;
        white-space:nowrap;overflow:hidden;text-overflow:ellipsis;max-width:100%}}
      .tb-pipe-link{{flex:0 0 10px;height:1px;background:var(--tb-line-strong);
        margin-bottom:14px;opacity:.7}}
    </style>
    """


def c_slot(number, icon_name, name, role, level="neutral", status=""):
    """Header for one swappable component in the rack.

    `role` answers "what job does this part do?" in one line, so the
    sidebar can be read by someone who has never seen the system.
    """
    chip = (f'<span class="tb-slot-chip tb-slot-chip--{esc(level)}">{esc(status)}</span>'
            if status else "")
    return f"""
    <div class="tb tb-slot">
      <div class="tb-slot-top">
        <span class="tb-slot-num tb-num">{esc(number)}</span>
        <span class="tb-slot-ico">{icon(icon_name, 15)}</span>
        <span class="tb-slot-name">{esc(name)}</span>
        {chip}
      </div>
      <div class="tb-slot-role tb-muted">{esc(role)}</div>
    </div>
    <style>
      .tb-slot{{margin:var(--tb-s-3) 0 var(--tb-s-1)}}
      .tb-slot-top{{display:flex;align-items:center;gap:var(--tb-s-2)}}
      .tb-slot-num{{font-size:var(--tb-fs-2xs);opacity:.5;min-width:14px}}
      .tb-slot-ico{{display:grid;place-items:center;color:var(--tb-accent)}}
      .tb-slot-name{{font-weight:650;font-size:var(--tb-fs-sm);letter-spacing:.01em}}
      .tb-slot-chip{{margin-left:auto;font-size:var(--tb-fs-2xs);padding:1px 7px;
        border-radius:var(--tb-r-full);border:1px solid var(--tb-line-strong);
        white-space:nowrap}}
      .tb-slot-chip--success{{color:var(--tb-success);border-color:currentColor}}
      .tb-slot-chip--warning{{color:var(--tb-warning);border-color:currentColor}}
      .tb-slot-chip--danger{{color:var(--tb-danger);border-color:currentColor}}
      .tb-slot-role{{font-size:var(--tb-fs-2xs);margin:2px 0 0 26px;line-height:1.45}}
    </style>
    """


def c_swap_note(text):
    """One-line hint telling the reader this slot is interchangeable."""
    return (f'<div class="tb tb-muted" style="font-size:var(--tb-fs-2xs);'
            f'margin:-2px 0 var(--tb-s-2) 26px;opacity:.8">{esc(text)}</div>')
