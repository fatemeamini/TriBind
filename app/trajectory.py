"""The generation-trajectory component.

Small multiples, one vertical scale each: the quantities plotted here --
reward, ligand efficiency, heavy-atom count -- have different units and
different ranges, and putting them on one axis would make the smallest of
them look flat.
"""

from __future__ import annotations

from app.primitives import esc, fmt_num

def c_trajectory(panels, width=520, height=40):
    """panels: list of dict(label, values, digits, higher_is_better, hint).

    One sparkline per metric, each on its OWN scale. Deliberately not a
    single multi-series axis: reward (0-1), heavy-atom counts (~20) and
    pKi (~8) have unrelated units, and overlaying them on one axis - or
    worse, two - would invent comparisons that do not exist.
    """
    rows = ""
    for p in panels:
        vals = [v for v in p["values"] if v is not None]
        if len(vals) < 2:
            continue
        lo, hi = min(vals), max(vals)
        span = (hi - lo) or (abs(hi) or 1.0)
        pad = 0.15 * span
        lo, hi = lo - pad, hi + pad
        n = len(vals)
        pts = " ".join(
            f"{(i / (n - 1)) * width:.1f},{height - ((v - lo) / (hi - lo)) * height:.1f}"
            for i, v in enumerate(vals))
        x0, y0 = 0.0, height - ((vals[0] - lo) / (hi - lo)) * height
        x1, y1 = float(width), height - ((vals[-1] - lo) / (hi - lo)) * height

        d = vals[-1] - vals[0]
        improved = (d > 0) if p.get("higher_is_better", True) else (d < 0)
        col = "var(--tb-success)" if improved else ("var(--tb-muted, currentColor)" if abs(d) < 1e-9 else "var(--tb-warning)")
        arrow = "→" if abs(d) < 1e-9 else ("↑" if d > 0 else "↓")
        dig = p.get("digits", 3)
        tip = (f'{p["label"]}: {vals[0]:.{dig}f} → {vals[-1]:.{dig}f} '
               f'({"+" if d >= 0 else "−"}{abs(d):.{dig}f})')

        rows += f"""
        <div class="tb-traj-row" title="{esc(tip)}">
          <div class="tb-traj-label">
            <div class="tb-eyebrow tb-muted">{esc(p["label"])}</div>
            <div class="tb-traj-hint tb-muted">{esc(p.get("hint", ""))}</div>
          </div>
          <svg class="tb-traj-plot" viewBox="0 -6 {width} {height + 12}"
               preserveAspectRatio="none" role="img"
               aria-label="{esc(tip)}">
            <line x1="0" y1="{height}" x2="{width}" y2="{height}"
                  stroke="var(--tb-line)" stroke-width="1"/>
            <polyline points="{pts}" fill="none" stroke="var(--tb-accent)"
                      stroke-width="2" stroke-linejoin="round"
                      stroke-linecap="round" vector-effect="non-scaling-stroke"/>
            <circle cx="{x0:.1f}" cy="{y0:.1f}" r="4" fill="var(--tb-accent)"
                    opacity=".45"/>
            <circle cx="{x1:.1f}" cy="{y1:.1f}" r="4" fill="var(--tb-accent)"/>
          </svg>
          <div class="tb-traj-vals tb-num">
            <span class="tb-muted">{vals[0]:.{dig}f}</span>
            <span class="tb-traj-arrow" style="color:{col}">{arrow}</span>
            <span class="tb-traj-last">{vals[-1]:.{dig}f}</span>
          </div>
        </div>"""

    return f"""
    <div class="tb tb-chart">
      <div class="tb-chart-head">
        <span class="tb-chart-title">Optimisation trajectory</span>
        <span class="tb-chart-sub tb-muted">Each metric on its own scale · first → last</span>
      </div>
      {rows}
    </div>
    <style>
      .tb-traj-row{{display:grid;grid-template-columns:150px 1fr 132px;
        align-items:center;gap:var(--tb-s-3);padding:var(--tb-s-2) 0;
        border-top:1px solid var(--tb-line)}}
      .tb-traj-row:first-of-type{{border-top:0}}
      .tb-traj-hint{{font-size:var(--tb-fs-2xs)}}
      .tb-traj-plot{{width:100%;height:46px;overflow:visible}}
      .tb-traj-vals{{display:flex;align-items:baseline;justify-content:flex-end;
        gap:var(--tb-s-2);font-size:var(--tb-fs-sm)}}
      .tb-traj-arrow{{font-weight:700}}
      .tb-traj-last{{font-weight:700}}
      @media (max-width:760px){{
        .tb-traj-row{{grid-template-columns:1fr;gap:var(--tb-s-1)}}
        .tb-traj-vals{{justify-content:flex-start}}
      }}
    </style>
    """
