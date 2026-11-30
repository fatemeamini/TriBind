"""The design system: one CSS string, applied once at boot.

Kept apart from the components so that restyling never means touching
markup, and so a reader looking for a selector has one place to look.
"""

from __future__ import annotations

# ====================================================================
# Visual hierarchy (importance tiers)
#   Tier 1 · Hero      brand band, prediction plate, best-candidate tile   → brand gradient / accent glow + pattern
#   Tier 2 · Action    pre-flight panel, screening charts, explainer       → accent tint + dot-grid / hex pattern
#   Tier 3 · Support   input cards, property grid, KPI tiles               → neutral surface + faint grid
#   Tier 4 · Meta      pills, footnotes, run metadata                      → text only
#
# Patterns are drawn with currentColor through CSS masks, so they inherit the
# active theme's ink and never introduce a hard-coded light or dark surface.
# Binding strength is an ORDERED scale: one teal hue at three validated
# alpha steps (weak .58 · moderate .80 · strong 1.0), always paired with a
# 1–3 bar glyph and a text label, so it never relies on colour alone.
TRIBIND_CSS = """
<style>
:root {
  /* Brand */
  --tb-accent: #0B808C;
  --tb-accent-rgb: 11, 128, 140;
  --tb-brand-grad: linear-gradient(118deg, #04262B 0%, #07505A 46%, #0B808C 100%);
  --tb-strength-rgb: 14, 145, 156;
  --tb-hot: #F2B657;

  /* System status (states only — never data series) */
  --tb-success: #1F8351;
  --tb-warning: #A96204;
  --tb-danger:  #D13C4A;
  --tb-info:    #2E74C5;

  /* Neutrals (translucent → correct on any theme surface) */
  --tb-line:        rgba(128, 128, 128, 0.22);
  --tb-line-strong: rgba(128, 128, 128, 0.40);
  --tb-fill-1:      rgba(128, 128, 128, 0.05);
  --tb-fill-2:      rgba(128, 128, 128, 0.12);

  /* Shape, spacing (4px grid), type */
  --tb-r-sm: 6px; --tb-r-md: 10px; --tb-r-lg: 16px; --tb-r-xl: 20px; --tb-r-full: 999px;
  --tb-s-1: 4px; --tb-s-2: 8px; --tb-s-3: 12px; --tb-s-4: 16px; --tb-s-5: 20px;
  --tb-s-6: 24px; --tb-s-8: 32px; --tb-s-10: 40px;
  --tb-fs-2xs: 0.6875rem; --tb-fs-xs: 0.75rem; --tb-fs-sm: 0.8125rem; --tb-fs-md: 0.9375rem;
  --tb-fs-lg: 1.0625rem; --tb-fs-xl: 1.375rem; --tb-fs-2xl: 1.875rem;
  --tb-ease: cubic-bezier(.2, .7, .2, 1);

  --tb-pat-hex: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='22.52' height='39.00' viewBox='0 0 22.52 39.00'%3E%3Cpath d='M11.26 0.00 L22.52 6.50 L22.52 19.50 L11.26 26.00 L0.00 19.50 L0.00 6.50 Z M11.26 26.00 L11.26 39.00' fill='none' stroke='black' stroke-width='1'/%3E%3Ccircle cx='11.26' cy='0' r='1.8'/%3E%3Ccircle cx='11.26' cy='39.00' r='1.8'/%3E%3Ccircle cx='0' cy='19.50' r='1.8'/%3E%3Ccircle cx='22.52' cy='19.50' r='1.8'/%3E%3C/svg%3E");
  --tb-pat-topo: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='640' height='360' viewBox='0 0 640 360'%3E%3Cg fill='none' stroke='black' stroke-width='1.2'%3E%3Cpath d='M491 140L491 143L491 145L489 147L487 149L484 150L482 152L479 153L476 154L473 154L470 155L467 154L464 154L461 153L458 152L455 151L452 149L451 147L450 145L450 142L451 140L451 138L452 136L453 133L454 131L455 129L458 128L461 126L464 125L467 125L470 125L473 125L476 125L479 127L482 128L483 130L485 132L487 134L489 136L490 138Z'/%3E%3Cpath d='M514 140L513 145L510 150L506 154L502 157L498 161L493 163L488 166L482 168L476 169L470 169L464 169L457 169L451 168L445 166L439 163L435 159L433 154L433 149L433 144L433 140L433 136L433 131L434 126L436 122L440 118L445 115L451 112L457 111L463 109L470 109L476 110L482 112L488 114L492 117L496 120L501 123L505 127L510 130L513 135Z'/%3E%3Cpath d='M535 140L532 147L527 154L523 160L517 166L512 171L505 175L497 179L488 181L479 183L470 184L460 185L450 185L440 183L431 179L425 174L420 167L418 160L417 153L415 146L413 140L412 133L412 126L414 119L419 113L426 107L433 102L441 99L451 96L460 94L470 94L479 96L488 100L495 103L503 107L511 110L519 114L526 119L532 125L535 132Z'/%3E%3Cpath d='M552 140L549 149L545 158L540 166L533 174L525 181L516 187L505 191L494 195L483 199L470 202L456 203L443 202L430 198L420 191L413 182L408 173L404 165L400 157L395 149L390 140L389 130L390 121L395 112L402 104L411 96L421 90L432 84L444 81L457 80L470 82L482 85L493 88L504 91L515 94L528 97L539 103L548 110L554 120L555 130Z'/%3E%3Cpath d='M569 140L566 151L563 162L557 173L549 182L539 191L527 198L515 205L501 211L487 217L470 221L453 221L436 217L422 209L412 199L404 189L396 180L387 171L378 162L371 152L366 140L366 128L370 116L377 105L385 94L395 85L408 77L423 71L439 69L455 69L470 71L484 73L499 74L514 75L531 78L547 83L560 92L568 103L571 116L571 128Z'/%3E%3Cpath d='M587 140L585 154L581 167L574 179L564 190L552 201L540 211L526 221L510 231L491 237L470 239L450 235L432 227L417 217L405 206L393 197L379 189L366 179L354 168L347 154L344 140L345 125L350 111L357 97L367 85L380 73L397 65L416 61L435 59L453 60L470 59L488 58L507 56L528 56L548 61L565 70L576 83L582 98L585 112L587 126Z'/%3E%3Cpath d='M606 140L605 156L599 171L590 185L580 199L568 213L556 227L539 241L518 251L494 254L470 252L448 244L429 234L412 224L395 216L377 209L359 200L342 188L331 174L324 157L323 140L325 123L329 106L337 90L350 76L368 64L389 57L411 54L431 51L450 47L470 42L492 36L517 34L541 37L562 46L577 60L588 77L595 93L600 109L604 124Z'/%3E%3Cpath d='M625 140L622 158L616 175L608 192L600 210L590 229L574 246L552 259L525 266L497 264L470 258L447 249L425 242L404 236L381 231L357 223L336 212L320 197L310 179L304 160L301 140L302 120L308 101L320 83L338 69L360 59L384 52L405 45L425 37L446 27L470 18L497 12L526 13L551 22L571 37L586 54L598 71L609 88L618 104L624 122Z'/%3E%3Cpath d='M642 140L640 160L637 180L633 202L627 224L613 246L590 263L561 272L528 273L497 268L470 262L445 258L419 256L392 254L363 249L337 238L316 223L301 204L289 183L282 162L278 140L280 118L290 97L309 79L332 66L355 55L376 44L395 31L415 16L440 1L470 -8L502 -9L532 -1L557 13L578 30L595 47L611 64L626 81L636 100L642 120Z'/%3E%3Cpath d='M661 140L664 163L667 187L665 214L654 239L631 259L599 271L563 275L529 274L498 272L470 272L441 275L410 277L377 275L347 266L321 251L299 232L282 211L267 189L258 165L256 140L264 116L282 95L304 77L326 63L345 47L361 29L379 8L404 -11L435 -25L470 -28L504 -21L535 -8L561 7L585 23L607 39L627 56L642 75L652 96L658 118Z'/%3E%3Cpath d='M689 140L699 167L703 196L695 225L672 249L638 265L600 272L563 275L530 278L501 284L470 292L436 299L400 300L365 293L333 279L306 262L281 242L260 219L244 194L238 167L244 140L259 115L279 94L298 75L312 55L323 31L338 5L361 -19L393 -36L431 -42L470 -38L506 -27L538 -14L567 -1L595 13L621 28L642 48L657 69L668 92L678 116Z'/%3E%3Cpath d='M728 140L738 171L734 203L711 231L676 251L636 263L598 271L566 280L537 292L505 306L470 318L431 322L392 319L355 308L321 292L289 274L261 253L239 227L228 198L230 168L242 140L258 115L271 92L278 68L283 39L292 8L313 -20L345 -41L386 -51L429 -50L470 -42L507 -33L542 -24L575 -13L606 1L633 19L654 41L672 64L690 87L710 112Z'/%3E%3Cpath d='M137 310L137 313L136 316L134 319L131 321L128 323L125 325L121 326L118 328L114 328L110 328L106 328L102 328L98 327L94 326L91 324L88 322L86 319L85 316L85 313L86 310L87 307L87 305L88 302L89 299L92 296L94 294L98 293L102 291L106 291L110 290L114 291L118 291L122 293L125 295L127 297L129 300L131 302L134 304L136 307Z'/%3E%3Cpath d='M160 310L158 316L155 321L151 325L146 330L141 333L136 337L130 339L124 341L117 342L110 343L103 343L96 343L88 342L81 339L75 336L71 331L68 326L68 320L68 315L68 310L68 305L68 300L69 295L72 290L76 285L82 282L89 279L95 277L103 275L110 275L117 276L124 278L130 281L135 284L140 288L145 291L150 295L155 299L158 304Z'/%3E%3Cpath d='M180 310L177 318L172 325L167 332L162 338L155 344L148 348L139 352L130 355L120 357L110 358L99 359L88 359L78 357L68 353L61 347L56 339L54 331L52 324L50 317L48 310L46 303L47 295L49 287L55 280L62 274L70 269L79 265L89 262L99 260L110 260L120 262L129 266L138 270L146 274L154 277L163 281L171 287L178 294L181 302Z'/%3E%3Cpath d='M198 310L194 320L189 329L184 338L178 346L169 354L159 360L148 365L136 369L123 373L110 376L96 378L81 376L67 372L57 364L49 355L44 345L40 337L35 328L30 319L25 310L23 300L25 290L30 280L38 271L47 263L57 256L69 251L82 247L96 246L110 248L123 251L134 255L146 258L158 261L172 264L184 270L194 278L199 289L200 299Z'/%3E%3Cpath d='M214 310L212 322L208 334L202 345L193 355L182 363L170 371L157 378L143 385L127 391L110 396L92 396L74 391L60 383L49 372L40 362L32 352L23 343L14 333L6 322L1 310L1 297L5 285L12 273L21 262L31 252L45 243L60 237L77 235L94 235L110 238L125 240L140 241L157 242L174 244L191 250L205 259L213 271L216 284L216 298Z'/%3E%3Cpath d='M232 310L231 324L226 338L218 351L208 363L196 373L183 384L168 395L152 405L132 412L110 414L89 410L70 401L55 390L42 379L29 370L15 361L1 351L-11 339L-19 325L-22 310L-20 295L-15 280L-8 266L3 252L16 241L33 232L53 227L73 226L92 226L110 226L128 224L148 222L170 223L191 227L209 237L221 250L227 266L230 281L232 296Z'/%3E%3Cpath d='M251 310L250 326L244 342L234 357L224 371L212 386L199 401L182 414L160 425L135 429L110 426L87 418L67 407L50 397L32 389L13 381L-6 372L-23 360L-35 345L-41 328L-43 310L-41 292L-36 275L-28 258L-14 243L4 232L26 224L48 220L69 217L89 214L110 208L133 202L158 200L183 203L205 213L222 227L232 244L240 261L245 277L249 294Z'/%3E%3C/g%3E%3C/svg%3E");
}

/* ---------- Layout only (native widget colours stay with Streamlit's theme) ---------- */
.block-container, [data-testid="stMainBlockContainer"] {
  max-width: 1440px; padding-top: 3rem; padding-bottom: 4rem;
}

/* ---------- Primitives ---------- */
.tb, .tb * { box-sizing: border-box; }
.tb { color: inherit; font-family: inherit; line-height: 1.45; margin: 0; }
.tb-muted { color: inherit; opacity: 0.72; }
@supports (color: color-mix(in srgb, red 50%, transparent)) {
  .tb-muted { opacity: 1; color: color-mix(in srgb, currentColor 70%, transparent); }
}
.tb-num { font-variant-numeric: tabular-nums; }
.tb-mono { font-family: "Source Code Pro", ui-monospace, SFMono-Regular, Menlo, monospace; }
.tb-ico { display: inline-block; flex: none; vertical-align: middle; }
.tb-eyebrow { font-size: var(--tb-fs-2xs); font-weight: 700; letter-spacing: 0.09em; text-transform: uppercase; }
.tb-sr { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); white-space: nowrap; }

/* ---------- Pattern library ---------- */
.tb-pat { position: relative; isolation: isolate; overflow: hidden; }
.tb-pat::before {
  content: ""; position: absolute; inset: 0; z-index: -1; pointer-events: none;
  background-color: currentColor; opacity: var(--tb-pat-o, 0.07);
}
.tb-pat--hex::before {
  -webkit-mask: var(--tb-pat-hex) 0 0 / 22.52px 39px repeat;
          mask: var(--tb-pat-hex) 0 0 / 22.52px 39px repeat;
}
.tb-pat--topo::before {
  -webkit-mask: var(--tb-pat-topo) center / cover no-repeat;
          mask: var(--tb-pat-topo) center / cover no-repeat;
}
.tb-pat--dots::before {
  background: radial-gradient(currentColor 1.1px, transparent 1.7px) 0 0 / 18px 18px;
  opacity: var(--tb-pat-o, 0.16);
  -webkit-mask: radial-gradient(ellipse at 50% 40%, #000 25%, transparent 78%);
          mask: radial-gradient(ellipse at 50% 40%, #000 25%, transparent 78%);
}
.tb-pat--grid::before {
  background:
    linear-gradient(currentColor 1px, transparent 1px) 0 0 / 22px 22px,
    linear-gradient(90deg, currentColor 1px, transparent 1px) 0 0 / 22px 22px;
  opacity: var(--tb-pat-o, 0.045);
  -webkit-mask: linear-gradient(135deg, #000 0%, transparent 85%);
          mask: linear-gradient(135deg, #000 0%, transparent 85%);
}
.tb-pat--hatch::before {
  background: repeating-linear-gradient(135deg, currentColor 0 1px, transparent 1px 8px);
  opacity: var(--tb-pat-o, 0.10);
}

/* ---------- Status dot, pill ---------- */
.tb-dot { width: 8px; height: 8px; border-radius: 50%; flex: none; background: var(--tb-line-strong); }
.tb-dot--success { background: var(--tb-success); }
.tb-dot--warning { background: var(--tb-warning); }
.tb-dot--danger  { background: var(--tb-danger); }
.tb-dot--info    { background: var(--tb-info); }
.tb-dot--accent  { background: var(--tb-accent); }
.tb-pill {
  display: inline-flex; align-items: center; gap: var(--tb-s-2);
  min-height: 28px; padding: 0 var(--tb-s-3); border-radius: var(--tb-r-full);
  border: 1px solid var(--tb-line); background: var(--tb-fill-1);
  font-size: var(--tb-fs-xs); font-weight: 600; white-space: nowrap;
}
.tb-pill-key { font-weight: 500; }

/* ---------- Binding-strength badge (ordinal: bars + label) ---------- */
.tb-strength {
  --a: 1; display: inline-flex; align-items: center; gap: var(--tb-s-2);
  padding: 4px 12px 4px 10px; border-radius: var(--tb-r-full);
  background: rgba(var(--tb-strength-rgb), 0.14);
  box-shadow: inset 0 0 0 1px rgba(var(--tb-strength-rgb), 0.45);
  font-size: var(--tb-fs-xs); font-weight: 700; white-space: nowrap;
}
.tb-bars { display: inline-flex; align-items: flex-end; gap: 2px; height: 12px; }
.tb-bars i { display: block; width: 4px; border-radius: 1px; background: currentColor; opacity: 0.22; }
.tb-bars i:nth-child(1) { height: 5px; } .tb-bars i:nth-child(2) { height: 8px; } .tb-bars i:nth-child(3) { height: 12px; }
.tb-bars i.on { background: rgb(var(--tb-strength-rgb)); opacity: var(--a); }
.tb-strength--weak     { --a: .58; }
.tb-strength--moderate { --a: .80; }
.tb-strength--strong   { --a: 1; background: rgba(var(--tb-strength-rgb), 0.22); }
.tb-strength--raw      { background: var(--tb-fill-2); box-shadow: inset 0 0 0 1px var(--tb-line-strong); }

/* ---------- Tier 1 · Hero band ---------- */
.tb-hero {
  position: relative; isolation: isolate; overflow: hidden;
  display: grid; grid-template-columns: minmax(0, 1.25fr) minmax(0, 1fr);
  gap: var(--tb-s-4) var(--tb-s-8); align-items: center;
  padding: var(--tb-s-6) var(--tb-s-8) var(--tb-s-5);
  border-radius: var(--tb-r-xl); color: #F4FBFC; background: var(--tb-brand-grad);
  box-shadow: 0 18px 40px -24px rgba(4, 38, 43, 0.65);
}
.tb-hero::before {
  content: ""; position: absolute; inset: 0; z-index: -1; background: #fff; opacity: .10;
  -webkit-mask: var(--tb-pat-hex) 0 0 / 22.52px 39px repeat, linear-gradient(90deg, transparent 20%, #000 95%);
  -webkit-mask-composite: source-in;
  mask: var(--tb-pat-hex) 0 0 / 22.52px 39px repeat, linear-gradient(90deg, transparent 20%, #000 95%);
  mask-composite: intersect;
}
.tb-hero::after {
  content: ""; position: absolute; z-index: -1; right: -8%; top: -60%; width: 60%; height: 200%;
  background: radial-gradient(closest-side, rgba(94, 224, 232, .28), transparent 72%);
}
.tb-hero-brand { display: flex; align-items: center; gap: var(--tb-s-3); }
.tb-hero-mark {
  width: 46px; height: 46px; border-radius: 13px; flex: none; display: grid; place-items: center;
  background: rgba(255, 255, 255, .12); box-shadow: inset 0 0 0 1px rgba(255, 255, 255, .28);
  -webkit-backdrop-filter: blur(6px); backdrop-filter: blur(6px);
}
.tb-hero-kicker { font-size: var(--tb-fs-2xs); font-weight: 700; letter-spacing: .12em; text-transform: uppercase; color: #9FE7EC; }
.tb-hero-title { font-size: var(--tb-fs-2xl); font-weight: 750; letter-spacing: -0.02em; line-height: 1.1; color: #fff; }
.tb-hero-lede { margin-top: var(--tb-s-3); font-size: var(--tb-fs-md); line-height: 1.55; color: rgba(244, 251, 252, .84); max-width: 60ch; }
.tb-hero-caps { display: flex; flex-wrap: wrap; gap: var(--tb-s-2); margin-top: var(--tb-s-4); }
.tb-hero-cap {
  display: inline-flex; align-items: center; gap: 6px; padding: 5px 10px; border-radius: var(--tb-r-full);
  font-size: var(--tb-fs-xs); font-weight: 600; color: #EAF8F9;
  background: rgba(255, 255, 255, .08); box-shadow: inset 0 0 0 1px rgba(255, 255, 255, .18);
}
.tb-hero-art { justify-self: end; width: 100%; max-width: 420px; color: #fff; }
.tb-hero-art > svg { display: block; width: 100%; height: auto; }
.tb-hero-env {
  grid-column: 1 / -1; display: flex; flex-wrap: wrap; gap: var(--tb-s-2);
  padding-top: var(--tb-s-4); border-top: 1px solid rgba(255, 255, 255, .14);
}
.tb-hero-env .tb-pill { color: #F4FBFC; background: rgba(0, 0, 0, .16); border-color: rgba(255, 255, 255, .16); }
.tb-hero-env .tb-pill-key { color: rgba(244, 251, 252, .72); }
.tb-flow { stroke-dasharray: 4 5; animation: tb-flow 1.6s linear infinite; }
@keyframes tb-flow { to { stroke-dashoffset: -18; } }
.tb-pulse { transform-origin: center; transform-box: fill-box; animation: tb-pulse 2.4s var(--tb-ease) infinite; }
@keyframes tb-pulse { 0%, 100% { opacity: .35; transform: scale(1); } 50% { opacity: .9; transform: scale(1.35); } }
@media (prefers-reduced-motion: reduce) { .tb-flow, .tb-pulse { animation: none; } }

/* ---------- Section headers ---------- */
.tb-section { display: flex; align-items: flex-end; justify-content: space-between; gap: var(--tb-s-3); flex-wrap: wrap; margin-top: var(--tb-s-4); }
.tb-section-lead { display: flex; gap: var(--tb-s-3); align-items: stretch; }
.tb-section-bar { width: 4px; border-radius: 4px; background: linear-gradient(180deg, var(--tb-accent), rgba(var(--tb-accent-rgb), .15)); flex: none; }
.tb-section--quiet .tb-section-bar { background: var(--tb-line-strong); }
.tb-section-title { font-size: var(--tb-fs-xl); font-weight: 720; letter-spacing: -0.015em; line-height: 1.25; margin-top: 2px; }
.tb-section--quiet .tb-section-title { font-size: var(--tb-fs-lg); }
.tb-section-desc { font-size: var(--tb-fs-sm); margin-top: 2px; max-width: 76ch; }
.tb-section-aside { display: flex; gap: var(--tb-s-2); flex-wrap: wrap; align-items: center; }

/* ---------- Card heads ---------- */
.tb-card-head { display: flex; gap: var(--tb-s-3); align-items: flex-start; margin-bottom: var(--tb-s-1); }
.tb-tile { width: 36px; height: 36px; border-radius: 11px; flex: none; display: grid; place-items: center; background: var(--tb-fill-2); }
.tb-tile--accent { color: #fff; background: linear-gradient(135deg, #07505A, #0B808C); box-shadow: 0 6px 16px -8px rgba(var(--tb-accent-rgb), .8); }
.tb-card-title { font-size: var(--tb-fs-md); font-weight: 680; line-height: 1.3; margin-top: 1px; }
.tb-card-desc { font-size: var(--tb-fs-sm); margin-top: 2px; }

/* ---------- Stepper (connected track) ---------- */
.tb-track { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); margin: var(--tb-s-5) 0 var(--tb-s-2); }
.tb-tstep { position: relative; display: flex; flex-direction: column; align-items: center; text-align: center; padding: 0 var(--tb-s-2); }
.tb-tstep::after {
  content: ""; position: absolute; top: 16px; left: calc(50% + 26px); right: calc(-50% + 26px);
  height: 2px; border-radius: 2px; background: var(--tb-line-strong);
}
.tb-tstep:last-child::after { display: none; }
.tb-tstep--done::after { background: linear-gradient(90deg, var(--tb-success), var(--tb-accent)); }
.tb-tstep-node {
  width: 34px; height: 34px; border-radius: 50%; display: grid; place-items: center;
  font-size: var(--tb-fs-sm); font-weight: 750; border: 2px solid var(--tb-line-strong);
  transition: box-shadow .3s var(--tb-ease);
}
.tb-tstep--done .tb-tstep-node { background: var(--tb-success); border-color: var(--tb-success); color: #fff; }
.tb-tstep--current .tb-tstep-node {
  background: var(--tb-accent); border-color: var(--tb-accent); color: #fff;
  box-shadow: 0 0 0 5px rgba(var(--tb-accent-rgb), .22), 0 0 0 10px rgba(var(--tb-accent-rgb), .08);
}
.tb-tstep-title { margin-top: var(--tb-s-2); font-size: var(--tb-fs-sm); font-weight: 680; }
.tb-tstep--todo .tb-tstep-title { opacity: .7; }
.tb-tstep-sub { font-size: var(--tb-fs-xs); margin-top: 1px; }

/* ---------- Tier 2 · Readiness panel ---------- */
.tb-ready {
  display: flex; align-items: center; gap: var(--tb-s-4); margin: var(--tb-s-3) 0 var(--tb-s-1);
  padding: var(--tb-s-3) var(--tb-s-4); border-radius: var(--tb-r-lg);
  background: rgba(var(--tb-accent-rgb), .07); box-shadow: inset 0 0 0 1px rgba(var(--tb-accent-rgb), .22);
  --tb-pat-o: .12;
}
.tb-ready--complete { background: rgba(31, 131, 81, .08); box-shadow: inset 0 0 0 1px rgba(31, 131, 81, .30); }
.tb-ring { flex: none; }
.tb-ready-title { font-size: var(--tb-fs-md); font-weight: 700; }
.tb-ready-sub { font-size: var(--tb-fs-xs); margin-top: 1px; }

.tb-checklist { display: flex; flex-direction: column; margin-top: var(--tb-s-1); }
.tb-check { display: flex; align-items: center; gap: var(--tb-s-3); padding: 9px 2px; border-bottom: 1px solid var(--tb-line); font-size: var(--tb-fs-sm); }
.tb-check:last-child { border-bottom: 0; }
.tb-check-icon { width: 20px; height: 20px; border-radius: 50%; flex: none; display: grid; place-items: center; color: #fff; }
.tb-check--ok .tb-check-icon       { background: var(--tb-success); }
.tb-check--error .tb-check-icon    { background: var(--tb-danger); }
.tb-check--missing .tb-check-icon  { box-shadow: inset 0 0 0 1.5px var(--tb-line-strong); color: inherit; }
.tb-check--optional .tb-check-icon { box-shadow: inset 0 0 0 1.5px var(--tb-line); color: inherit; }
.tb-check-label { flex: 1; min-width: 0; font-weight: 560; }
.tb-check-meta { font-size: var(--tb-fs-xs); text-align: right; max-width: 55%; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.tb-run-hint { font-size: var(--tb-fs-xs); margin-top: var(--tb-s-2); text-align: center; }

/* ---------- Tier 1 · Prediction plate ---------- */
.tb-plate {
  position: relative; isolation: isolate; overflow: hidden;
  padding: var(--tb-s-4) var(--tb-s-5) var(--tb-s-4); border-radius: var(--tb-r-lg);
  background: linear-gradient(180deg, rgba(var(--tb-accent-rgb), .12), rgba(var(--tb-accent-rgb), .02) 70%);
  box-shadow: inset 0 0 0 1px rgba(var(--tb-accent-rgb), .28);
  --tb-pat-o: .09;
}
.tb-plate::after {
  content: ""; position: absolute; z-index: -1; left: 50%; top: 38%; width: 70%; aspect-ratio: 1;
  transform: translate(-50%, -50%);
  background: radial-gradient(closest-side, rgba(var(--tb-strength-rgb), var(--glow, .22)), transparent 75%);
}
.tb-plate--strong   { --glow: .34; }
.tb-plate--moderate { --glow: .22; }
.tb-plate--weak     { --glow: .12; }
.tb-plate-head { display: flex; align-items: center; justify-content: space-between; gap: var(--tb-s-2); flex-wrap: wrap; }
.tb-gauge { display: block; width: 100%; max-width: 380px; margin: var(--tb-s-2) auto 0; height: auto; overflow: visible; }
.tb-gauge-value { font-size: 50px; font-weight: 750; letter-spacing: -0.02em; }
.tb-gauge-unit { font-size: 13px; font-weight: 500; }
.tb-gauge-tick { font-size: 11px; font-variant-numeric: tabular-nums; }
.tb-plate-foot { text-align: center; font-size: var(--tb-fs-xs); margin-top: var(--tb-s-1); }
.tb-plate-raw { text-align: center; padding: var(--tb-s-6) 0 var(--tb-s-3); }
.tb-plate-raw .tb-gauge-value { display: block; line-height: 1; }

.tb-props { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: var(--tb-s-2); margin-top: var(--tb-s-4); }
.tb-prop {
  display: flex; gap: var(--tb-s-2); align-items: flex-start; min-width: 0;
  padding: 10px var(--tb-s-3); border-radius: var(--tb-r-md); background: var(--tb-fill-1);
  box-shadow: inset 0 0 0 1px var(--tb-line);
}
.tb-prop .tb-ico { margin-top: 2px; opacity: .7; }
.tb-prop-k { font-size: var(--tb-fs-2xs); font-weight: 650; letter-spacing: .05em; text-transform: uppercase; }
.tb-prop-v { font-size: var(--tb-fs-md); font-weight: 650; margin-top: 1px; overflow-wrap: anywhere; }

/* ---------- Figure frame (white figures look intentional on any theme) ---------- */
.tb-figure { margin: 0; border-radius: var(--tb-r-lg); overflow: hidden; box-shadow: inset 0 0 0 1px var(--tb-line); background: var(--tb-fill-1); }
.tb-figure-bar { display: flex; align-items: center; gap: var(--tb-s-2); padding: 10px var(--tb-s-3); font-size: var(--tb-fs-sm); font-weight: 650; border-bottom: 1px solid var(--tb-line); }
.tb-figure-meta { margin-left: auto; font-size: var(--tb-fs-2xs); font-weight: 600; letter-spacing: .06em; text-transform: uppercase; }
.tb-figure-paper { margin: var(--tb-s-3); padding: var(--tb-s-2); border-radius: var(--tb-r-md); background: #fff; box-shadow: 0 10px 24px -18px rgba(0, 0, 0, .55); }
.tb-figure-paper img { display: block; width: 100%; height: auto; border-radius: 4px; }

/* ---------- KPI tiles ---------- */
.tb-kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: var(--tb-s-3); margin-top: var(--tb-s-2); }
.tb-kpi {
  display: flex; gap: var(--tb-s-3); align-items: flex-start; min-width: 0;
  padding: var(--tb-s-4); border-radius: var(--tb-r-lg); background: var(--tb-fill-1);
  box-shadow: inset 0 0 0 1px var(--tb-line);
}
.tb-kpi-body { min-width: 0; }
.tb-kpi-v { font-size: var(--tb-fs-xl); font-weight: 720; line-height: 1.2; margin-top: 2px; overflow-wrap: anywhere; }
.tb-kpi-hint { font-size: var(--tb-fs-xs); margin-top: 2px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.tb-kpi--hero { color: #F4FBFC; background: var(--tb-brand-grad); box-shadow: 0 14px 30px -20px rgba(4, 38, 43, .8); --tb-pat-o: .10; }
.tb-kpi--hero .tb-tile { background: rgba(255, 255, 255, .14); color: #fff; }
.tb-kpi--hero .tb-muted { color: rgba(244, 251, 252, .75); opacity: 1; }

/* ---------- Tier 2 · Charts ---------- */
.tb-chart { padding: var(--tb-s-4) var(--tb-s-4) var(--tb-s-3); border-radius: var(--tb-r-lg); background: var(--tb-fill-1); box-shadow: inset 0 0 0 1px var(--tb-line); height: 100%; }
.tb-chart-head { display: flex; justify-content: space-between; align-items: baseline; gap: var(--tb-s-2); flex-wrap: wrap; margin-bottom: var(--tb-s-3); }
.tb-chart-title { font-size: var(--tb-fs-md); font-weight: 680; }
.tb-chart-sub { font-size: var(--tb-fs-xs); }
.tb-legend { display: flex; gap: var(--tb-s-3); flex-wrap: wrap; font-size: var(--tb-fs-xs); margin-top: var(--tb-s-3); }
.tb-legend span { display: inline-flex; align-items: center; gap: 6px; }

.tb-lb-row { display: grid; grid-template-columns: 26px minmax(70px, 30%) minmax(0, 1fr) 56px; align-items: center; column-gap: var(--tb-s-2); height: 32px; font-size: var(--tb-fs-sm); }
.tb-lb-rank { font-size: var(--tb-fs-xs); font-weight: 700; text-align: right; }
.tb-lb-label { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-weight: 560; }
.tb-lb-plot { position: relative; height: 100%; }
.tb-lb-plot::before { content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 1px; background: var(--tb-line-strong); }
.tb-lb-thr { position: absolute; top: 0; bottom: 0; width: 1px; background: var(--tb-line-strong); }
.tb-lb-bar {
  position: absolute; left: 0; top: 50%; height: 14px; transform: translateY(-50%);
  border-radius: 0 4px 4px 0; background: rgb(var(--tb-strength-rgb)); opacity: var(--a, 1);
  transition: width .6s var(--tb-ease);
}
.tb-lb-val { text-align: right; font-weight: 650; }
.tb-lb-axis { display: grid; grid-template-columns: 26px minmax(70px, 30%) minmax(0, 1fr) 56px; column-gap: var(--tb-s-2); font-size: var(--tb-fs-2xs); margin-top: 4px; }
.tb-lb-axis-plot { position: relative; height: 14px; }
.tb-lb-axis-plot span { position: absolute; transform: translateX(-50%); white-space: nowrap; }

.tb-strip { position: relative; margin-top: var(--tb-s-2); }
.tb-strip-zones { position: relative; display: flex; height: 92px; border-radius: var(--tb-r-md); overflow: hidden; }
.tb-strip-zone { position: relative; height: 100%; }
.tb-strip-zone + .tb-strip-zone { border-left: 2px solid transparent; background-clip: padding-box; }
.tb-strip-zone--weak     { background-color: rgba(var(--tb-strength-rgb), .07); }
.tb-strip-zone--moderate { background-color: rgba(var(--tb-strength-rgb), .14); }
.tb-strip-zone--strong   { background-color: rgba(var(--tb-strength-rgb), .24); }
.tb-strip-zone--raw      { background-color: var(--tb-fill-2); }
.tb-strip-zone-label { position: absolute; left: 8px; top: 6px; font-size: var(--tb-fs-2xs); font-weight: 700; letter-spacing: .06em; text-transform: uppercase; }
.tb-strip-dot {
  position: absolute; width: 11px; height: 11px; margin: -5.5px 0 0 -5.5px; border-radius: 50%;
  background: currentColor; opacity: .78; box-shadow: 0 0 0 2px rgba(128, 128, 128, .18);
}
.tb-strip-dot--best { width: 15px; height: 15px; margin: -7.5px 0 0 -7.5px; opacity: 1; background: var(--tb-hot); box-shadow: 0 0 0 3px rgba(242, 182, 87, .35); }
.tb-strip-axis { position: relative; height: 16px; margin-top: 6px; font-size: var(--tb-fs-2xs); }
.tb-strip-axis span { position: absolute; transform: translateX(-50%); white-space: nowrap; }
.tb-strip-axis span.l { transform: none; } .tb-strip-axis span.r { transform: translateX(-100%); }

/* ---------- Tier 2 · Explainer & empty states ---------- */
.tb-explainer {
  padding: var(--tb-s-6) var(--tb-s-6) var(--tb-s-5); border-radius: var(--tb-r-xl);
  box-shadow: inset 0 0 0 1px var(--tb-line); background: var(--tb-fill-1); text-align: center;
}
.tb-explainer > svg { display: block; width: 100%; max-width: 860px; height: auto; margin: var(--tb-s-4) auto var(--tb-s-2); overflow: visible; }
.tb-explainer-title { font-size: var(--tb-fs-lg); font-weight: 720; }
.tb-explainer-body { font-size: var(--tb-fs-sm); max-width: 62ch; margin: 4px auto 0; }
.tb-svg-t1 { font-size: 13px; font-weight: 700; }
.tb-svg-t2 { font-size: 11px; }

.tb-empty {
  display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 6px;
  min-height: 240px; padding: var(--tb-s-8) var(--tb-s-6); text-align: center;
  border-radius: var(--tb-r-xl); box-shadow: inset 0 0 0 1.5px var(--tb-line); background: var(--tb-fill-1);
}
.tb-empty-art { width: 100%; max-width: 280px; height: auto; margin-bottom: var(--tb-s-2); }
.tb-empty-title { font-size: var(--tb-fs-md); font-weight: 700; }
.tb-empty-body { font-size: var(--tb-fs-sm); max-width: 54ch; }

/* ---------- Callout ---------- */
.tb-callout {
  display: flex; gap: var(--tb-s-3); align-items: flex-start; padding: 11px var(--tb-s-4);
  border-radius: var(--tb-r-md); background: rgba(128, 128, 128, .08); font-size: var(--tb-fs-sm);
  box-shadow: inset 3px 0 0 var(--tb-c, var(--tb-line-strong));
}
.tb-callout--warning { --tb-c: var(--tb-warning); background: repeating-linear-gradient(135deg, rgba(169, 98, 4, .10) 0 8px, rgba(169, 98, 4, .05) 8px 16px); }
.tb-callout--danger  { --tb-c: var(--tb-danger);  background: rgba(209, 60, 74, .10); }
.tb-callout--info    { --tb-c: var(--tb-info);    background: rgba(46, 116, 197, .10); }
.tb-callout--success { --tb-c: var(--tb-success); background: rgba(31, 131, 81, .10); }
.tb-callout-icon { color: var(--tb-c); margin-top: 1px; }
.tb-callout-title { font-weight: 680; }
.tb-callout ul { margin: 4px 0 0; padding-left: 18px; }
.tb-callout li { margin: 0; font-size: var(--tb-fs-sm); }

/* ---------- Sidebar ---------- */
.tb-side-head {
  display: flex; align-items: center; gap: var(--tb-s-3); padding: var(--tb-s-3); margin-bottom: var(--tb-s-2);
  border-radius: var(--tb-r-lg); color: #F4FBFC; background: var(--tb-brand-grad); --tb-pat-o: .10;
}
.tb-side-head .tb-hero-mark { width: 38px; height: 38px; border-radius: 11px; }
.tb-side-title { font-size: var(--tb-fs-md); font-weight: 720; line-height: 1.2; color: #fff; }
.tb-side-desc { font-size: var(--tb-fs-xs); color: rgba(244, 251, 252, .78); }
.tb-group { display: flex; align-items: center; gap: var(--tb-s-2); margin: var(--tb-s-4) 0 var(--tb-s-1); font-size: var(--tb-fs-2xs); font-weight: 700; letter-spacing: .09em; text-transform: uppercase; }
.tb-group-num { display: grid; place-items: center; width: 20px; height: 20px; border-radius: 6px; background: rgba(var(--tb-accent-rgb), .16); font-size: 10px; }
.tb-group::after { content: ""; flex: 1; height: 1px; background: var(--tb-line); }
.tb-status { display: flex; gap: var(--tb-s-2); align-items: flex-start; font-size: var(--tb-fs-sm); line-height: 1.4; }
.tb-status .tb-dot { margin-top: 6px; }
.tb-status-text { font-weight: 620; }
.tb-status-detail { font-size: var(--tb-fs-xs); overflow-wrap: anywhere; }
.tb-footnote { font-size: var(--tb-fs-xs); line-height: 1.5; }

/* ---------- Responsive ---------- */
@media (max-width: 900px) {
  .tb-hero { grid-template-columns: 1fr; padding: var(--tb-s-5); }
  .tb-hero-art { display: none; }
  .tb-track { grid-template-columns: repeat(2, minmax(0, 1fr)); row-gap: var(--tb-s-4); }
  .tb-tstep::after { display: none; }
}
@media (max-width: 560px) {
  .tb-hero-title { font-size: var(--tb-fs-xl); }
}
</style>
"""
