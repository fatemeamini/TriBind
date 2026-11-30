"""Components: pure functions that return HTML strings.

None of these touch Streamlit or session state. That is the point -- a
component can be checked by reading the string it returns, and the panels
stay readable because the markup lives here.
"""

from __future__ import annotations

import base64
from html import escape

from app.constants import AFFINITY_TARGETS, APP_NAME
from app.primitives import esc, fmt_num, fmt_signed, icon, scale_pct

def c_pill(key, value, level):
    return (
        f'<span class="tb-pill"><span class="tb-dot tb-dot--{level}"></span>'
        f'<span class="tb-pill-key tb-muted">{esc(key)}</span><span>{esc(value)}</span></span>'
    )


_STRENGTH_BARS = {"weak": 1, "moderate": 2, "strong": 3, "raw": 0}


def c_strength(text, level):
    n = _STRENGTH_BARS.get(level, 0)
    bars = "".join(f'<i class="{"on" if i < n else ""}"></i>' for i in range(3))
    return (f'<span class="tb-strength tb-strength--{level}"><span class="tb-bars" aria-hidden="true">{bars}</span>'
            f'<span>{esc(text)}</span></span>')


def _hero_art():
    """Abstract binding pocket: surface mesh, docked ligand and interaction contacts."""
    residues = [(84, 89.5), (122.3, 130.8), (178.8, 152.0), (240.4, 152.8), (293.9, 132.7)]
    hot = {1, 4}
    res_svg = "".join(
        (f'<circle class="tb-pulse" cx="{x}" cy="{y}" r="11" fill="#F2B657" opacity=".5"/>' if i in hot else "")
        + f'<circle cx="{x}" cy="{y}" r="{5.5 if i in hot else 4.5}" fill="{"#F2B657" if i in hot else "#fff"}" '
          f'opacity="{1 if i in hot else .75}"/>'
        for i, (x, y) in enumerate(residues)
    )
    contacts = [((173.5, 101.5), (122.3, 130.8), True), ((190, 128), (178.8, 152.0), False),
                ((260.3, 86.1), (293.9, 132.7), True), ((156, 72), (84, 89.5), False)]
    contact_svg = "".join(
        f'<line class="tb-flow" x1="{a[0]}" y1="{a[1]}" x2="{b[0]}" y2="{b[1]}" '
        f'stroke="{"#F2B657" if h else "#fff"}" stroke-width="{1.6 if h else 1.2}" opacity="{.95 if h else .55}"/>'
        for a, b, h in contacts
    )
    hexv = [(206.5, 101.5), (190.0, 111.0), (173.5, 101.5), (173.5, 82.5), (190.0, 73.0), (206.5, 82.5)]
    pentv = [(246.0, 59.0), (260.3, 69.4), (254.8, 86.1), (237.2, 86.1), (231.7, 69.4)]
    ring = lambda pts: "M" + " L".join(f"{x} {y}" for x, y in pts) + " Z"
    atoms = hexv + pentv + [(156, 72), (190, 128), (276, 62), (260.3, 86.1)]
    atom_svg = "".join(f'<circle cx="{x}" cy="{y}" r="3.6" fill="#BDF3F6"/>' for x, y in atoms)
    mesh = "".join(
        f'<path d="M{x1} {y1} L{x2} {y2}" stroke="#fff" stroke-width=".8" opacity=".22"/>'
        for (x1, y1), (x2, y2) in zip(
            [(100.3, 85.2), (133.2, 119.0), (181.2, 137.0), (233.5, 138.7), (279.4, 123.7)],
            [(67.7, 93.8), (111.4, 142.6), (176.4, 167.0), (247.2, 166.9), (308.3, 141.7)])
    )
    return f"""
    <svg viewBox="30 20 330 175" role="img" aria-label="Illustration of a ligand docked in a protein pocket">
      <defs>
        <radialGradient id="tbGlow" cx="50%" cy="50%" r="50%">
          <stop offset="0" stop-color="#7FE9F0" stop-opacity=".45"/><stop offset="1" stop-color="#7FE9F0" stop-opacity="0"/>
        </radialGradient>
        <linearGradient id="tbPocket" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stop-color="#fff" stop-opacity=".20"/><stop offset="1" stop-color="#fff" stop-opacity=".05"/>
        </linearGradient>
      </defs>
      <circle cx="200" cy="100" r="96" fill="url(#tbGlow)"/>
      <path d="M58 48 C58 190 300 210 342 98 L306 96 C270 168 96 150 92 54 Z" fill="url(#tbPocket)"/>
      <path d="M58 48 C58 190 300 210 342 98" fill="none" stroke="#fff" stroke-width="1.4" opacity=".55"/>
      <path d="M92 54 C96 150 270 168 306 96" fill="none" stroke="#fff" stroke-width="1.4" opacity=".8"/>
      <path d="M75 51 C77 170 285 189 324 97" fill="none" stroke="#fff" stroke-width=".8" opacity=".25" stroke-dasharray="2 4"/>
      {mesh}{contact_svg}
      <g stroke="#E9FBFC" stroke-width="2" fill="none" stroke-linejoin="round">
        <path d="{ring(hexv)}"/><path d="{ring(pentv)}"/>
        <path d="M206.5 82.5 L231.7 69.4 M173.5 82.5 L156 72 M190 111 L190 128 M260.3 69.4 L276 62"/>
      </g>
      {atom_svg}{res_svg}
    </svg>
    """


def c_hero(env_pills):
    caps = [("atom", "Tri-branch graph model"), ("layers", "Surface-aware pocket"),
            ("sparkle", "Grad-AAM attribution"), ("dock", "Docking built in")]
    caps_html = "".join(f'<span class="tb-hero-cap">{icon(i, 13)}{esc(t)}</span>' for i, t in caps)
    return f"""
    <div class="tb tb-hero">
      <div>
        <div class="tb-hero-brand">
          <div class="tb-hero-mark">{icon("logo", 24, 1.8)}</div>
          <div>
            <div class="tb-hero-kicker">Structure-based drug discovery</div>
            <div class="tb-hero-title" role="heading" aria-level="1">{esc(APP_NAME)}</div>
          </div>
        </div>
        <div class="tb-hero-lede">Predict protein–ligand binding affinity from 3D structure — and see exactly which atoms and residues drive every prediction.</div>
        <div class="tb-hero-caps">{caps_html}</div>
      </div>
      <div class="tb-hero-art">{_hero_art()}</div>
      <div class="tb-hero-env" role="status" aria-label="Environment status">{"".join(env_pills)}</div>
    </div>
    """


def c_section(eyebrow, title, desc="", aside="", quiet=False):
    desc_html = f'<div class="tb-section-desc tb-muted">{esc(desc)}</div>' if desc else ""
    return f"""
    <div class="tb tb-section{' tb-section--quiet' if quiet else ''}">
      <div class="tb-section-lead">
        <span class="tb-section-bar"></span>
        <div>
          <div class="tb-eyebrow tb-muted">{esc(eyebrow)}</div>
          <div class="tb-section-title" role="heading" aria-level="2">{esc(title)}</div>
          {desc_html}
        </div>
      </div>
      <div class="tb-section-aside">{aside}</div>
    </div>
    """


def c_card_head(icon_name, eyebrow, title, desc="", accent=False):
    desc_html = f'<div class="tb-card-desc tb-muted">{esc(desc)}</div>' if desc else ""
    return f"""
    <div class="tb tb-card-head">
      <div class="tb-tile{' tb-tile--accent' if accent else ''}">{icon(icon_name, 18)}</div>
      <div>
        <div class="tb-eyebrow tb-muted">{esc(eyebrow)}</div>
        <div class="tb-card-title" role="heading" aria-level="3">{esc(title)}</div>
        {desc_html}
      </div>
    </div>
    """


def c_stepper(steps):
    """steps: list of (title, subtitle, done). The first not-done step is 'current'."""
    items, current_assigned = [], False
    for i, (title, sub, done) in enumerate(steps, start=1):
        if done:
            state, marker = "done", icon("check", 15, 3)
        elif not current_assigned:
            state, marker, current_assigned = "current", str(i), True
        else:
            state, marker = "todo", str(i)
        aria = ' aria-current="step"' if state == "current" else ""
        items.append(f"""
        <div class="tb-tstep tb-tstep--{state}" role="listitem"{aria}>
          <div class="tb-tstep-node">{marker}</div>
          <div class="tb-tstep-title">{esc(title)}</div>
          <div class="tb-tstep-sub tb-muted">{esc(sub)}</div>
        </div>
        """)
    return f'<div class="tb tb-track" role="list" aria-label="Workflow progress">{"".join(items)}</div>'


def c_readiness(done, total, title, sub):
    r, c = 24, 2 * 3.14159265 * 24
    frac = (done / total) if total else 0
    complete = done == total and total > 0
    color = "var(--tb-success)" if complete else "var(--tb-accent)"
    return f"""
    <div class="tb tb-ready tb-pat tb-pat--dots{' tb-ready--complete' if complete else ''}">
      <svg class="tb-ring" width="60" height="60" viewBox="0 0 60 60" role="img" aria-label="{done} of {total} items ready">
        <circle cx="30" cy="30" r="{r}" fill="none" stroke="currentColor" stroke-opacity=".14" stroke-width="6"/>
        <circle cx="30" cy="30" r="{r}" fill="none" stroke="{color}" stroke-width="6" stroke-linecap="round"
                stroke-dasharray="{c * frac:.2f} {c:.2f}" transform="rotate(-90 30 30)"/>
        <text x="30" y="34.5" text-anchor="middle" fill="currentColor" style="font-size:13px;font-weight:750">{done}/{total}</text>
      </svg>
      <div style="min-width:0">
        <div class="tb-ready-title">{esc(title)}</div>
        <div class="tb-ready-sub tb-muted">{esc(sub)}</div>
      </div>
    </div>
    """


def c_checklist(items):
    """items: list of (label, state, meta) with state in ok | missing | error | optional."""
    glyph = {"ok": icon("check", 12, 3), "error": icon("x", 12, 3), "missing": "", "optional": ""}
    sr = {"ok": "Ready", "error": "Problem", "missing": "Missing", "optional": "Optional"}
    rows = "".join(f"""
        <div class="tb-check tb-check--{state}" role="listitem">
          <span class="tb-check-icon" aria-label="{sr[state]}">{glyph[state]}</span>
          <span class="tb-check-label">{esc(label)}</span>
          <span class="tb-check-meta tb-muted" title="{esc(meta)}">{esc(meta)}</span>
        </div>""" for label, state, meta in items)
    return f'<div class="tb tb-checklist" role="list">{rows}</div>'


def _arc(cx, cy, r, p0, p1):
    """SVG arc path for a semicircular gauge, from fraction p0 to p1 (0 = left, 1 = right)."""
    import math
    a0, a1 = math.pi * (1 - p0), math.pi * (1 - p1)
    x0, y0 = cx + r * math.cos(a0), cy - r * math.sin(a0)
    x1, y1 = cx + r * math.cos(a1), cy - r * math.sin(a1)
    return f"M{x0:.2f} {y0:.2f} A{r} {r} 0 0 1 {x1:.2f} {y1:.2f}"


def c_gauge(pred, unit, spec):
    import math
    cx, cy, r = 160, 160, 124
    p = scale_pct(pred, spec) / 100.0
    m = scale_pct(spec["moderate"], spec) / 100.0
    s = scale_pct(spec["strong"], spec) / 100.0
    lo, hi = spec["domain"]
    weak_end, tight_end = (lo, hi) if spec["higher_is_tighter"] else (hi, lo)

    def pt(frac, rad):
        a = math.pi * (1 - frac)
        return cx + rad * math.cos(a), cy - rad * math.sin(a)

    ticks = ""
    for frac, val in ((m, spec["moderate"]), (s, spec["strong"])):
        x0, y0 = pt(frac, r - 13)
        x1, y1 = pt(frac, r + 13)
        tx, ty = pt(frac, r + 26)
        ticks += (f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="currentColor" stroke-opacity=".55" stroke-width="2"/>'
                  f'<text class="tb-gauge-tick" x="{tx:.1f}" y="{ty + 4:.1f}" text-anchor="middle" fill="currentColor" fill-opacity=".72">{fmt_signed(val)}</text>')
    kx, ky = pt(p, r)
    zone_lbl = ""
    for (f0, f1, name) in ((0, m, "Weak"), (m, s, "Moderate"), (s, 1, "Strong")):
        zx, zy = pt((f0 + f1) / 2, r - 34)
        zone_lbl += (f'<text x="{zx:.1f}" y="{zy + 3:.1f}" text-anchor="middle" fill="currentColor" fill-opacity=".55" '
                     f'style="font-size:9.5px;font-weight:700;letter-spacing:.08em">{name.upper()}</text>')
    return f"""
    <svg class="tb-gauge" viewBox="0 0 320 214" role="img"
         aria-label="Predicted {fmt_num(pred)} {esc(unit)} on a scale from {fmt_signed(weak_end)} (weaker) to {fmt_signed(tight_end)} (tighter)">
      <path d="{_arc(cx, cy, r, 0, 1)}" fill="none" stroke="rgb(var(--tb-strength-rgb))" stroke-opacity=".16" stroke-width="16" stroke-linecap="round"/>
      <path d="{_arc(cx, cy, r, 0, max(p, 0.001))}" fill="none" stroke="rgb(var(--tb-strength-rgb))" stroke-width="16" stroke-linecap="round"/>
      {ticks}{zone_lbl}
      <circle cx="{kx:.1f}" cy="{ky:.1f}" r="12" fill="#F2B657" fill-opacity=".30"/>
      <circle cx="{kx:.1f}" cy="{ky:.1f}" r="7.5" fill="#F2B657" stroke="#fff" stroke-width="2.5"/>
      <text class="tb-gauge-value" x="{cx}" y="{cy + 4}" text-anchor="middle" fill="currentColor">{fmt_num(pred)}</text>
      <text class="tb-gauge-unit" x="{cx}" y="{cy + 26}" text-anchor="middle" fill="currentColor" fill-opacity=".7">{esc(unit)}</text>
      <text class="tb-gauge-tick" x="{cx - r}" y="{cy + 28}" text-anchor="middle" fill="currentColor" fill-opacity=".72">{fmt_signed(weak_end)}</text>
      <text class="tb-gauge-tick" x="{cx + r}" y="{cy + 28}" text-anchor="middle" fill="currentColor" fill-opacity=".72">{fmt_signed(tight_end)}</text>
      <text x="{cx}" y="{cy + 48}" text-anchor="middle" fill="currentColor" fill-opacity=".55" style="font-size:10.5px">weaker ← binding → tighter</text>
    </svg>
    """


_PROP_ICONS = {"Raw model output": "cpu", "Scaler": "scale", "Ligand atoms": "atom",
               "Pocket residues": "target", "Docking": "dock", "Best docking score": "trophy"}


def c_props(pairs):
    cells = "".join(
        f'<div class="tb-prop">{icon(_PROP_ICONS.get(k, "info"), 14)}<div style="min-width:0">'
        f'<div class="tb-prop-k tb-muted">{esc(k)}</div><div class="tb-prop-v">{esc(v)}</div></div></div>'
        for k, v in pairs
    )
    return f'<div class="tb tb-props">{cells}</div>'


def c_result(pred, unit, class_text, level, spec, meta_text, props):
    if spec["domain"] is not None:
        body = c_gauge(pred, unit, spec)
    else:
        body = (f'<div class="tb-plate-raw"><span class="tb-gauge-value">{fmt_num(pred)}</span>'
                f'<span class="tb-gauge-unit tb-muted">{esc(unit)} · no calibrated scale</span></div>')
    return f"""
    <div class="tb">
      <div class="tb-plate tb-pat tb-pat--topo tb-plate--{level}">
        <div class="tb-plate-head">
          <span class="tb-eyebrow tb-muted">Predicted binding affinity</span>
          {c_strength(class_text, level)}
        </div>
        {body}
        <div class="tb-plate-foot tb-muted">{esc(meta_text)}</div>
      </div>
      {c_props(props)}
    </div>
    """


def c_figure(png_bytes, title, meta="PNG"):
    import base64
    b64 = base64.b64encode(png_bytes).decode("ascii")
    return f"""
    <figure class="tb tb-figure">
      <div class="tb-figure-bar"><span class="tb-dot tb-dot--accent"></span>{esc(title)}<span class="tb-figure-meta tb-muted">{esc(meta)}</span></div>
      <div class="tb-figure-paper"><img src="data:image/png;base64,{b64}" alt="{esc(title)}"/></div>
    </figure>
    """


def c_kpis(items):
    """items: list of (icon, label, value, hint, hero: bool)."""
    tiles = "".join(
        f'<div class="tb-kpi{" tb-kpi--hero tb-pat tb-pat--hex" if hero else " tb-pat tb-pat--grid"}">'
        f'<div class="tb-tile">{icon(ic, 18)}</div><div class="tb-kpi-body">'
        f'<div class="tb-eyebrow tb-muted">{esc(k)}</div>'
        f'<div class="tb-kpi-v">{esc(v)}</div>'
        f'<div class="tb-kpi-hint tb-muted" title="{esc(h)}">{esc(h) if h else "&nbsp;"}</div></div></div>'
        for ic, k, v, h, hero in items
    )
    return f'<div class="tb tb-kpis">{tiles}</div>'


def _raw_domain(vals):
    """Padded min–max domain for uncalibrated outputs, so no mark sits on the axis edge."""
    lo, hi = min(vals), max(vals)
    span = (hi - lo) or max(abs(hi), 1.0)
    return lo - 0.25 * span, hi + 0.08 * span


def c_leaderboard(rows, spec, unit, limit=8):
    """rows: ranked list of dict(label, value, level, class_text). Bars show position on the target scale."""
    total = len(rows)
    rows = rows[:limit]
    if spec["domain"] is None:
        lo_hi = _raw_domain([r["value"] for r in rows])
        pos = lambda v: scale_pct(v, spec, lo_hi)
        thresholds, ends = [], (lo_hi[0], lo_hi[1])
    else:
        pos = lambda v: scale_pct(v, spec)
        thresholds = [(scale_pct(spec["moderate"], spec), spec["moderate"]), (scale_pct(spec["strong"], spec), spec["strong"])]
        lo, hi = spec["domain"]
        ends = (lo, hi) if spec["higher_is_tighter"] else (hi, lo)
    alpha = {"weak": .58, "moderate": .80, "strong": 1, "raw": .8}
    thr_html = "".join(f'<span class="tb-lb-thr" style="left:{p:.2f}%"></span>' for p, _ in thresholds)
    body = ""
    for i, r in enumerate(rows, start=1):
        w = max(pos(r["value"]), 1.5)
        tip = f'#{i} · {r["label"]} · {fmt_num(r["value"])} {unit} · {r["class_text"]}'
        body += f"""
        <div class="tb-lb-row" title="{esc(tip)}">
          <span class="tb-lb-rank tb-muted tb-num">{i}</span>
          <span class="tb-lb-label">{esc(r["label"])}</span>
          <span class="tb-lb-plot">{thr_html}<span class="tb-lb-bar" style="width:{w:.2f}%;--a:{alpha.get(r["level"], 1)}"></span></span>
          <span class="tb-lb-val tb-num">{fmt_num(r["value"], 2)}</span>
        </div>"""
    legend = "" if spec["domain"] is None else (
        '<div class="tb-legend tb-muted">'
        f'<span>{c_strength("Strong", "strong")}</span><span>{c_strength("Moderate", "moderate")}</span>'
        f'<span>{c_strength("Weak", "weak")}</span></div>')
    axis = f'<span style="left:0;transform:none">{fmt_signed(round(ends[0], 2))}</span>'
    axis += "".join(f'<span style="left:{p:.2f}%">{fmt_signed(v)}</span>' for p, v in thresholds)
    axis += f'<span style="left:100%;transform:translateX(-100%)">{fmt_signed(round(ends[1], 2))}</span>'
    return f"""
    <div class="tb tb-chart">
      <div class="tb-chart-head">
        <span class="tb-chart-title">Top candidates{f" · {len(rows)} of {total}" if total > len(rows) else ""}</span>
        <span class="tb-chart-sub tb-muted">Bar length = position on the {esc(unit)} scale · tighter →</span>
      </div>
      {body}
      <div class="tb-lb-axis tb-muted tb-num"><span></span><span></span><span class="tb-lb-axis-plot">{axis}</span><span></span></div>
      {legend}
    </div>
    """


def c_distribution(points, spec, unit):
    """points: list of dict(label, value, best: bool). Dot strip over binding-strength zones."""
    if not points:
        return ""
    if spec["domain"] is None:
        lo_hi = _raw_domain([p["value"] for p in points])
        pos = lambda v: scale_pct(v, spec, lo_hi)
        zones = [(0, 100, "raw", "Model output")]
        ends = lo_hi
        ticks = []
    else:
        pos = lambda v: scale_pct(v, spec)
        m, s = scale_pct(spec["moderate"], spec), scale_pct(spec["strong"], spec)
        zones = [(0, m, "weak", "Weak"), (m, s, "moderate", "Moderate"), (s, 100, "strong", "Strong")]
        lo, hi = spec["domain"]
        ends = (lo, hi) if spec["higher_is_tighter"] else (hi, lo)
        ticks = [(m, spec["moderate"]), (s, spec["strong"])]
    zone_html = "".join(
        f'<div class="tb-strip-zone tb-strip-zone--{k}" style="width:{b - a:.2f}%">'
        f'<span class="tb-strip-zone-label tb-muted">{esc(n)}</span></div>'
        for a, b, k, n in zones
    )
    dots = ""
    for i, p in enumerate(points):
        x = min(max(pos(p["value"]), 1.2), 98.8)
        y = 34 + ((i * 37) % 48)          # deterministic jitter inside the plot band
        cls = "tb-strip-dot tb-strip-dot--best" if p.get("best") else "tb-strip-dot"
        dots += (f'<span class="{cls}" style="left:{x:.2f}%;top:{y}px" '
                 f'title="{esc(p["label"])} · {fmt_num(p["value"])} {esc(unit)}"></span>')
    axis = (f'<span class="l" style="left:0">{fmt_signed(round(ends[0], 2))}</span>'
            + "".join(f'<span style="left:{a:.2f}%">{fmt_signed(v)}</span>' for a, v in ticks)
            + f'<span class="r" style="left:100%">{fmt_signed(round(ends[1], 2))}</span>')
    return f"""
    <div class="tb tb-chart">
      <div class="tb-chart-head">
        <span class="tb-chart-title">Affinity distribution</span>
        <span class="tb-chart-sub tb-muted">{len(points)} successful run(s) · hover a dot for details</span>
      </div>
      <div class="tb-strip" role="img" aria-label="Distribution of {len(points)} predictions across weak, moderate and strong binding zones">
        <div class="tb-strip-zones">{zone_html}</div>
        <div style="position:absolute;inset:0">{dots}</div>
      </div>
      <div class="tb-strip-axis tb-muted tb-num">{axis}</div>
      <div class="tb-legend tb-muted">
        <span><span class="tb-strip-dot" style="position:static;margin:0"></span>Prediction</span>
        <span><span class="tb-strip-dot tb-strip-dot--best" style="position:static;margin:0"></span>Best candidate</span>
      </div>
    </div>
    """


def c_explainer(cutoff_a):
    """How-it-works diagram shown before the first prediction."""
    boxes = [
        (20, "target", "Protein pocket", "Structure + surface mesh"),
        (92, "molecule", "Ligand", "Molecular graph of the pose"),
        (164, "layers", f"Interaction", f"Contact graph ≤ {cutoff_a:g} Å"),
    ]
    inputs = ""
    for y, ic, t1, t2 in boxes:
        inputs += f"""
        <g transform="translate(0 {y})">
          <rect x="0" y="0" width="236" height="56" rx="14" fill="currentColor" fill-opacity=".04" stroke="currentColor" stroke-opacity=".20"/>
          <rect x="12" y="12" width="32" height="32" rx="9" fill="rgb(var(--tb-accent-rgb))" fill-opacity=".16"/>
          <g transform="translate(20 20)" color="currentColor">{icon(ic, 16).replace('class="tb-ico" ', '')}</g>
          <text class="tb-svg-t1" x="56" y="25" fill="currentColor">{esc(t1)}</text>
          <text class="tb-svg-t2" x="56" y="42" fill="currentColor" fill-opacity=".65">{esc(t2)}</text>
        </g>"""
    flows = "".join(
        f'<path class="tb-flow" d="M236 {y + 28} C300 {y + 28} 300 120 356 120" fill="none" stroke="rgb(var(--tb-accent-rgb))" stroke-width="1.8" stroke-opacity=".75"/>'
        for y, *_ in boxes
    )
    return f"""
    <div class="tb tb-explainer tb-pat tb-pat--dots">
      <div class="tb-eyebrow tb-muted">How TriBind predicts</div>
      <div class="tb-explainer-title">Three structural views, one interpretable affinity</div>
      <svg viewBox="0 0 860 240" role="img" aria-label="Protein pocket, ligand and interaction graphs feed a tri-branch model that outputs affinity and attribution">
        <defs>
          <linearGradient id="tbFuse" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#07505A"/><stop offset="1" stop-color="#0B808C"/></linearGradient>
          <pattern id="tbHexSvg" width="22.52" height="39" patternUnits="userSpaceOnUse">
            <path d="M11.26 0 L22.52 6.5 L22.52 19.5 L11.26 26 L0 19.5 L0 6.5 Z M11.26 26 L11.26 39" fill="none" stroke="#fff" stroke-opacity=".14"/>
          </pattern>
          <marker id="tbArrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">
            <path d="M0 0 L10 5 L0 10 z" fill="rgb(var(--tb-accent-rgb))"/>
          </marker>
        </defs>
        {inputs}{flows}
        <g transform="translate(356 72)">
          <rect width="220" height="96" rx="20" fill="url(#tbFuse)"/>
          <rect width="220" height="96" rx="20" fill="url(#tbHexSvg)"/>
          <text x="110" y="42" text-anchor="middle" fill="#fff" style="font-size:15px;font-weight:750">Tri-branch GNN</text>
          <text x="110" y="62" text-anchor="middle" fill="#fff" fill-opacity=".8" class="tb-svg-t2">fusion + affinity regression</text>
        </g>
        <path d="M576 120 L636 120" stroke="rgb(var(--tb-accent-rgb))" stroke-width="2" marker-end="url(#tbArrow)"/>
        <g transform="translate(644 56)">
          <rect width="206" height="128" rx="18" fill="currentColor" fill-opacity=".04" stroke="rgb(var(--tb-accent-rgb))" stroke-opacity=".55" stroke-width="1.5"/>
          <text x="18" y="32" class="tb-svg-t1" fill="currentColor">Affinity</text>
          <text x="18" y="50" class="tb-svg-t2" fill="currentColor" fill-opacity=".65">pKd · pIC50 · ΔG</text>
          <line x1="18" y1="66" x2="188" y2="66" stroke="currentColor" stroke-opacity=".15"/>
          <text x="18" y="90" class="tb-svg-t1" fill="currentColor">Attribution</text>
          <text x="18" y="108" class="tb-svg-t2" fill="currentColor" fill-opacity=".65">Grad-AAM atoms · residues</text>
          <circle cx="178" cy="30" r="6" fill="#F2B657"/><circle cx="178" cy="88" r="6" fill="rgb(var(--tb-strength-rgb))"/>
        </g>
      </svg>
      <div class="tb-explainer-body tb-muted">Add a target pocket and a ligand above, then run the pre-flight check. Your prediction, its binding-strength gauge and the attribution maps will appear here.</div>
    </div>
    """


def _plate_art():
    wells = ""
    hits = {(1, 2), (3, 5), (2, 7), (0, 4)}
    for r in range(4):
        for c in range(8):
            x, y = 22 + c * 32, 22 + r * 30
            if (r, c) in hits:
                wells += f'<circle cx="{x}" cy="{y}" r="10" fill="rgb(var(--tb-strength-rgb))"/>'
            else:
                wells += f'<circle cx="{x}" cy="{y}" r="10" fill="none" stroke="currentColor" stroke-opacity=".28" stroke-width="1.5"/>'
    return (f'<svg class="tb-empty-art" viewBox="0 0 268 134" aria-hidden="true">'
            f'<rect x="1" y="1" width="266" height="132" rx="16" fill="currentColor" fill-opacity=".03" stroke="currentColor" stroke-opacity=".18"/>'
            f'{wells}</svg>')


def c_empty(icon_name, title, body, art=None):
    visual = art if art else f'<div class="tb-tile" style="width:48px;height:48px;border-radius:14px">{icon(icon_name, 22)}</div>'
    return f"""
    <div class="tb tb-empty tb-pat tb-pat--dots">
      {visual}
      <div class="tb-empty-title">{esc(title)}</div>
      <div class="tb-empty-body tb-muted">{esc(body)}</div>
    </div>
    """


def c_callout(level, title, body="", bullets=None):
    icon_name = {"warning": "alert", "danger": "alert", "info": "info", "success": "check"}.get(level, "info")
    if bullets and len(bullets) == 1 and not body:
        body, bullets = bullets[0], None
    body_html = f'<div class="tb-muted">{esc(body)}</div>' if body else ""
    list_html = "<ul>" + "".join(f"<li>{esc(b)}</li>" for b in bullets) + "</ul>" if bullets else ""
    return f"""
    <div class="tb tb-callout tb-callout--{level}" role="{'alert' if level == 'danger' else 'status'}">
      <span class="tb-callout-icon">{icon(icon_name, 16)}</span>
      <div style="min-width:0">
        <div class="tb-callout-title">{esc(title)}</div>
        {body_html}{list_html}
      </div>
    </div>
    """


def c_status(level, text, detail=""):
    detail_html = f'<div class="tb-status-detail tb-muted tb-mono">{esc(detail)}</div>' if detail else ""
    return f"""
    <div class="tb tb-status" role="status">
      <span class="tb-dot tb-dot--{level}"></span>
      <div style="min-width:0"><div class="tb-status-text">{esc(text)}</div>{detail_html}</div>
    </div>
    """


def c_group(number, title):
    return f'<div class="tb tb-group"><span class="tb-group-num tb-num">{number:02d}</span><span>{esc(title)}</span></div>'
