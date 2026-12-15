#!/usr/bin/env python3
"""Builds banner-dark.svg / banner-light.svg for the CreditFraudDetection
(JPMorganFraudML) README.

Depicts the real, wired pipeline in Training_pipeline.py's
dataprocessing_pipeline(): raw transaction -> null handling -> feature
engineering -> normalization -> SMOTE balancing -> RandomForest and LightGBM
trained AND evaluated in a genuine multiprocessing.Pool fork (both lanes
light up together, not staggered) -> a verdict ring. The ring's gold/red
split and the balance bar both use the dataset's real class distribution
(189,912 legitimate / 10,088 fraud of 200,000 rows -> 94.96% / 5.04%,
imbalance ratio 18.8, logged by src/features/handlingimbalance.py) and the
lane numbers are the real logged MLflow metrics (RF ROC-AUC 0.9959, LightGBM
ROC-AUC 0.9739).

Palette: a bank-ledger idea taken from the subject itself -- deep ledger
navy, parchment ink, and the two colors already used by the domain: gold
for a cleared transaction, stamped crimson for one flagged as fraud. Type
is Instrument Serif (a statement headline) + Courier Prime (a receipt's
typewriter body).

Run `python3 make_banner.py` to regenerate.
"""
import os
import sys
import math

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from svgtext import Font, GlyphSheet

W, H = 1200, 320

FS = os.environ.get(
    "FONTSOURCE_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "node_modules", "@fontsource"),
)

FONT_FILES = {
    "display": f"{FS}/instrument-serif/files/instrument-serif-latin-400-normal.woff2",
    "mono_700": f"{FS}/courier-prime/files/courier-prime-latin-700-normal.woff2",
    "mono_400": f"{FS}/courier-prime/files/courier-prime-latin-400-normal.woff2",
}

# the dataset's real class split, logged by src/features/handlingimbalance.py
LEGIT_PCT = 94.956
FRAUD_PCT = 5.044
IMBALANCE_RATIO = 18.8

# real MLflow-logged ROC-AUC per model (mlruns/.../metrics/roc_auc)
RF_AUC = 0.9959
LGBM_AUC = 0.9739

TXN = (76, 178)
NULLV = (208, 178)
FEAT = (350, 178)
NORM = (500, 178)
BAL = (650, 178)
LANE_X0, LANE_X1 = 770, 960
RF_Y = 112
LGBM_Y = 244
OUT = (1112, 178)

DARK = dict(
    bg0="#0b1226", bg1="#0f1830",
    grid="rgba(243,234,209,0.045)",
    title="#f3ead1", sub="#9aa3bf", muted="#5d6680",
    gold="#d4af37", red="#c23b4b",
    gold_dim="rgba(212,175,55,0.3)",
    node_fill="#0b1226", node_stroke="rgba(243,234,209,0.16)",
    line="rgba(243,234,209,0.16)",
)
LIGHT = dict(
    bg0="#f5efe0", bg1="#efe7d2",
    grid="rgba(28,34,56,0.045)",
    title="#1c2238", sub="#4b5166", muted="#8c8468",
    gold="#9c7a1f", red="#96222f",
    gold_dim="rgba(156,122,31,0.22)",
    node_fill="#fffdf6", node_stroke="rgba(28,34,56,0.18)",
    line="rgba(28,34,56,0.16)",
)

T = 9.2
T_TXN = 0.3
T_NULL = 0.9
T_FEAT = 1.6
T_NORM = 2.3
T_BAL = 3.0
T_FORK = 3.4
T_LANES = 5.2     # both lanes finish together -- a genuine parallel fork
T_CONVERGE = 5.9
T_OUT = 6.6
T_HOLD = 8.1
T_FADE = 8.8


def pct(t):
    return f"{(t / T) * 100:.2f}%"


def _num(v):
    s = f"{v:.2f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def receipt_icon(x, y, p, scale=1.0):
    w, h = 30 * scale, 34 * scale
    x0, y0 = x - w / 2, y - h / 2
    zig = []
    n = 6
    seg = w / n
    zig.append(f"M {_num(x0)} {_num(y0+h-6*scale)}")
    for i in range(n + 1):
        zy = y0 + h if i % 2 == 0 else y0 + h - 6 * scale
        zig.append(f"L {_num(x0+i*seg)} {_num(zy)}")
    path = f"M {_num(x0)} {_num(y0)} H {_num(x0+w)} V {_num(y0+h-6*scale)} " + " ".join(zig[1:]) + " Z"
    out = [f'<path d="{path}" fill="{p["node_fill"]}" stroke="{p["node_stroke"]}" stroke-width="1.3"/>']
    for i in range(3):
        ly = y0 + h * 0.3 + i * h * 0.18
        out.append(f'<line x1="{_num(x0+w*0.22)}" y1="{_num(ly)}" x2="{_num(x0+w*0.78)}" y2="{_num(ly)}" stroke="{p["muted"]}" stroke-width="1.5"/>')
    return "".join(out)


def stamp_ring(x, y, p, scale=1.0, needle_style=""):
    r = 32 * scale
    out = []

    def arc(a0, a1, color, width=7):
        x0, y0a = x + r * math.cos(math.radians(a0)), y + r * math.sin(math.radians(a0))
        x1, y1a = x + r * math.cos(math.radians(a1)), y + r * math.sin(math.radians(a1))
        large = 1 if (a1 - a0) > 180 else 0
        return (
            f'<path d="M {_num(x0)} {_num(y0a)} A {_num(r)} {_num(r)} 0 {large} 1 {_num(x1)} {_num(y1a)}" '
            f'fill="none" stroke="{color}" stroke-width="{width}" stroke-linecap="butt"/>'
        )

    gold_end = -90 + (LEGIT_PCT / 100) * 360
    out.append(arc(-90, gold_end, p["gold"]))
    out.append(arc(gold_end, 270, p["red"]))
    out.append(f'<circle cx="{_num(x)}" cy="{_num(y)}" r="{_num(r-11)}" fill="none" stroke="{p["line"]}" stroke-width="1"/>')
    cs = 7 * scale
    out.append(
        f'<g style="{needle_style}"><path d="M {_num(x-cs)} {_num(y)} L {_num(x-cs*0.2)} {_num(y+cs*0.8)} '
        f'L {_num(x+cs)} {_num(y-cs*0.8)}" fill="none" stroke="{p["title"]}" stroke-width="2.6" '
        f'stroke-linecap="round" stroke-linejoin="round"/></g>'
    )
    return "".join(out)


def build(p, mode):
    gs = GlyphSheet()
    fonts = {k: Font(v, f"{mode}-{k}") for k, v in FONT_FILES.items()}
    kf_blocks = []

    parts = [
        f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
        f'role="img" aria-labelledby="t d">'
        f'<title id="t">CreditFraudDetection</title>'
        f"<desc id=\"d\">A bank transaction moves through null handling, feature engineering, "
        f"normalization and SMOTE balancing, then RandomForest and LightGBM are trained and "
        f"evaluated in a genuine parallel fork, converging into a cleared/flagged verdict.</desc>"
    ]
    parts.append("<defs>")
    parts.append(
        f'<linearGradient id="{mode}-bgv" x1="0" y1="0" x2="0.1" y2="1">'
        f'<stop offset="0" stop-color="{p["bg1"]}"/><stop offset="1" stop-color="{p["bg0"]}"/></linearGradient>'
    )
    parts.append(
        f'<radialGradient id="{mode}-glow" cx="50%" cy="50%" r="50%">'
        f'<stop offset="0" stop-color="{p["gold"]}" stop-opacity="0.5"/>'
        f'<stop offset="1" stop-color="{p["gold"]}" stop-opacity="0"/></radialGradient>'
    )
    parts.append("</defs>")

    parts.append(f'<rect width="{W}" height="{H}" fill="url(#{mode}-bgv)"/>')
    grid = []
    for gy in range(0, H, 26):
        grid.append(f'<line x1="0" y1="{gy}" x2="{W}" y2="{gy}" stroke="{p["grid"]}" stroke-width="1"/>')
    parts.append(f'<g>{"".join(grid)}</g>')
    parts.append(f'<rect x="0.5" y="0.5" width="{W-1}" height="{H-1}" rx="14" fill="none" stroke="{p["line"]}"/>')

    title_g, _ = gs.text(fonts["display"], "CreditFraudDetection", 34, 44, 50, attrs=f'fill="{p["title"]}"')
    parts.append(title_g)
    sub_g, _ = gs.text(
        fonts["mono_400"],
        "200,000 transactions, 18.8:1 imbalanced -- balanced, trained, verified in parallel",
        12.5, 44, 72, attrs=f'fill="{p["sub"]}"',
    )
    parts.append(sub_g)

    base = [
        f"M {TXN[0]+18} {TXN[1]} H {NULLV[0]-9}",
        f"M {NULLV[0]+9} {NULLV[1]} H {FEAT[0]-9}",
        f"M {FEAT[0]+9} {FEAT[1]} H {NORM[0]-9}",
        f"M {NORM[0]+9} {NORM[1]} H {BAL[0]-9}",
        f"M {BAL[0]+9} {BAL[1]} L {LANE_X0} {RF_Y}",
        f"M {BAL[0]+9} {BAL[1]} L {LANE_X0} {LGBM_Y}",
        f"M {LANE_X0} {RF_Y} H {LANE_X1}",
        f"M {LANE_X0} {LGBM_Y} H {LANE_X1}",
        f"M {LANE_X1} {RF_Y} L {OUT[0]-26} {OUT[1]}",
        f"M {LANE_X1} {LGBM_Y} L {OUT[0]-26} {OUT[1]}",
    ]
    parts.append(f'<path d="{" ".join(base)}" fill="none" stroke="{p["line"]}" stroke-width="2"/>')

    def grow(d, key, start, end, color=None, width=2.4):
        color = color or p["gold"]
        name = f"grow-{mode}-{key}"
        s0, s1, s2, s3 = pct(start), pct(end), pct(T_HOLD), pct(T_FADE)
        kf_blocks.append(
            f"@keyframes {name} {{0%,{s0} {{ opacity:0; stroke-dashoffset:100; }} {s1} {{ opacity:1; stroke-dashoffset:0; }} "
            f"{s2} {{ opacity:1; stroke-dashoffset:0; }} {s3},100% {{ opacity:0; stroke-dashoffset:0; }} }}"
        )
        return (
            f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linecap="round" '
            f'pathLength="100" stroke-dasharray="100" style="animation: {name} {T}s linear infinite;"/>'
        )

    flash_n = [0]

    def flash_style(t_on, quick=False, tag="a"):
        flash_n[0] += 1
        name = f"flash-{mode}-{tag}-{flash_n[0]}"
        s0 = pct(t_on)
        if quick:
            s1 = pct(min(t_on + 0.4, T_HOLD))
            kf_blocks.append(f"@keyframes {name} {{0%,{s0} {{ opacity:0; }} {s1} {{ opacity:1; }} 100% {{ opacity:0; }} }}")
        else:
            s1, s2, s3 = pct(min(t_on + 0.25, T_HOLD)), pct(T_HOLD), pct(T_FADE)
            kf_blocks.append(
                f"@keyframes {name} {{0%,{s0} {{ opacity:0; }} {s1} {{ opacity:1; }} {s2} {{ opacity:1; }} {s3},100% {{ opacity:0; }} }}"
            )
        return f"animation: {name} {T}s linear infinite;"

    parts.append(grow(f"M {TXN[0]+18} {TXN[1]} H {NULLV[0]-9}", "a", 0, T_TXN))
    parts.append(grow(f"M {NULLV[0]+9} {NULLV[1]} H {FEAT[0]-9}", "b", T_TXN, T_NULL))
    parts.append(grow(f"M {FEAT[0]+9} {FEAT[1]} H {NORM[0]-9}", "c", T_NULL, T_FEAT))
    parts.append(grow(f"M {NORM[0]+9} {NORM[1]} H {BAL[0]-9}", "d", T_FEAT, T_NORM))
    parts.append(grow(f"M {BAL[0]+9} {BAL[1]} L {LANE_X0} {RF_Y}", "e1", T_BAL, T_FORK))
    parts.append(grow(f"M {BAL[0]+9} {BAL[1]} L {LANE_X0} {LGBM_Y}", "e2", T_BAL, T_FORK))
    # both lanes share the same start/end -- a real parallel fork, not staggered
    parts.append(grow(f"M {LANE_X0} {RF_Y} H {LANE_X1}", "f1", T_FORK, T_LANES, width=3))
    parts.append(grow(f"M {LANE_X0} {LGBM_Y} H {LANE_X1}", "f2", T_FORK, T_LANES, width=3))
    parts.append(grow(f"M {LANE_X1} {RF_Y} L {OUT[0]-26} {OUT[1]}", "g1", T_LANES, T_CONVERGE))
    parts.append(grow(f"M {LANE_X1} {LGBM_Y} L {OUT[0]-26} {OUT[1]}", "g2", T_LANES, T_CONVERGE))

    def ring(pt, r, t_on, quick=True):
        x, y = pt
        g = f'<circle cx="{x}" cy="{y}" r="{r}" fill="{p["node_fill"]}" stroke="{p["node_stroke"]}" stroke-width="1.3"/>'
        g += f'<circle cx="{x}" cy="{y}" r="{r}" fill="none" stroke="{p["gold"]}" stroke-width="1.6" style="{flash_style(t_on)}"/>'
        return g

    parts.append(receipt_icon(*TXN, p))
    lab, _ = gs.text(fonts["mono_700"], "transaction", 11, TXN[0], TXN[1] - 28, anchor="middle", attrs=f'fill="{p["sub"]}"')
    parts.append(lab)
    lab2, _ = gs.text(fonts["mono_400"], "200,000 rows", 9.5, TXN[0], TXN[1] + 32, anchor="middle", attrs=f'fill="{p["muted"]}"')
    parts.append(lab2)

    parts.append(ring(NULLV, 8, T_TXN))
    lab, _ = gs.text(fonts["mono_700"], "null handling", 11, NULLV[0], NULLV[1] - 20, anchor="middle", attrs=f'fill="{p["sub"]}"')
    parts.append(lab)

    parts.append(ring(FEAT, 8, T_NULL))
    lab, _ = gs.text(fonts["mono_700"], "features", 11, FEAT[0], FEAT[1] - 20, anchor="middle", attrs=f'fill="{p["sub"]}"')
    parts.append(lab)
    tagy = FEAT[1] + 22
    for i, dx in enumerate((-18, 0, 18)):
        parts.append(f'<rect x="{_num(FEAT[0]+dx-7)}" y="{_num(tagy)}" width="14" height="9" rx="2" fill="none" stroke="{p["muted"]}" stroke-width="1.2"/>')

    parts.append(ring(NORM, 8, T_FEAT))
    lab, _ = gs.text(fonts["mono_700"], "normalize", 11, NORM[0], NORM[1] - 20, anchor="middle", attrs=f'fill="{p["sub"]}"')
    parts.append(lab)
    curve = []
    for i in range(21):
        xx = NORM[0] - 20 + i * 2
        t = (i - 10) / 4
        yy = NORM[1] + 30 - 10 * math.exp(-t * t)
        curve.append(f"{_num(xx)},{_num(yy)}")
    parts.append(f'<polyline points="{" ".join(curve)}" fill="none" stroke="{p["muted"]}" stroke-width="1.3" opacity="0.85"/>')

    # BALANCE node + real imbalance -> balanced bar
    parts.append(ring(BAL, 8.5, T_NORM))
    lab, _ = gs.text(fonts["mono_700"], "SMOTE balance", 11, BAL[0], BAL[1] - 36, anchor="middle", attrs=f'fill="{p["sub"]}"')
    parts.append(lab)
    bw, bh = 38, 7
    bx0 = BAL[0] - bw / 2
    before_y = BAL[1] + 22
    after_y = BAL[1] + 36
    legit_w = bw * LEGIT_PCT / 100
    smote_g = (
        f'<g style="{flash_style(T_NORM + 0.1, tag="s")}">'
        f'<rect x="{_num(bx0)}" y="{_num(before_y)}" width="{_num(legit_w)}" height="{bh}" fill="{p["gold"]}"/>'
        f'<rect x="{_num(bx0+legit_w)}" y="{_num(before_y)}" width="{_num(bw-legit_w)}" height="{bh}" fill="{p["red"]}"/>'
        f'<rect x="{_num(bx0)}" y="{_num(after_y)}" width="{_num(bw/2)}" height="{bh}" fill="{p["gold"]}"/>'
        f'<rect x="{_num(bx0+bw/2)}" y="{_num(after_y)}" width="{_num(bw/2)}" height="{bh}" fill="{p["red"]}"/>'
        "</g>"
    )
    parts.append(smote_g)
    lab, _ = gs.text(fonts["mono_400"], "18.8:1, then balanced", 9, BAL[0], BAL[1] + 54, anchor="middle", attrs=f'fill="{p["muted"]}"')
    parts.append(lab)

    # RF / LightGBM lanes -- real, simultaneous (genuine parallel fork)
    rf_lab, _ = gs.text(fonts["mono_700"], "RandomForest", 11, LANE_X0, RF_Y - 16, attrs=f'fill="{p["gold"]}"')
    parts.append(rf_lab)
    rf_stat, _ = gs.text(fonts["mono_400"], f"ROC-AUC {RF_AUC:.4f}", 9.5, LANE_X0, RF_Y + 20, attrs=f'fill="{p["muted"]}"')
    parts.append(rf_stat)

    lgbm_lab, _ = gs.text(fonts["mono_700"], "LightGBM", 11, LANE_X0, LGBM_Y - 16, attrs=f'fill="{p["gold"]}"')
    parts.append(lgbm_lab)
    lgbm_stat, _ = gs.text(fonts["mono_400"], f"ROC-AUC {LGBM_AUC:.4f}", 9.5, LANE_X0, LGBM_Y + 20, attrs=f'fill="{p["muted"]}"')
    parts.append(lgbm_stat)

    fork_lab, _ = gs.text(
        fonts["mono_400"], "parallel fork (multiprocessing.Pool)", 9.5,
        (LANE_X0 + LANE_X1) / 2, (RF_Y + LGBM_Y) / 2 + 3, anchor="middle", attrs=f'fill="{p["muted"]}"',
    )
    parts.append(fork_lab)

    # OUTPUT stamp
    needle_style = flash_style(T_OUT, tag="n")
    parts.append(f'<circle cx="{OUT[0]}" cy="{OUT[1]}" r="38" fill="url(#{mode}-glow)" style="{flash_style(T_OUT, quick=True, tag="g")}"/>')
    parts.append(stamp_ring(OUT[0], OUT[1], p, needle_style=needle_style))
    lab, _ = gs.text(fonts["mono_700"], "cleared / flagged", 11, OUT[0], OUT[1] + 46, anchor="middle", attrs=f'fill="{p["sub"]}"')
    parts.append(lab)
    lab2, _ = gs.text(fonts["mono_400"], "94.96% / 5.04%", 9.5, OUT[0], OUT[1] + 60, anchor="middle", attrs=f'fill="{p["muted"]}"')
    parts.append(lab2)

    # legend
    lx, ly = 44, H - 20
    for name, color in (("legitimate", p["gold"]), ("flagged as fraud", p["red"])):
        parts.append(f'<circle cx="{lx}" cy="{ly-4}" r="4" fill="{color}"/>')
        lab, w = gs.text(fonts["mono_400"], name, 11, lx + 12, ly, attrs=f'fill="{p["muted"]}"')
        parts.append(lab)
        lx += 12 + w + 26
    right_lab = "pandas . scikit-learn . imbalanced-learn . lightgbm . mlflow"
    rg, _ = gs.text(fonts["mono_400"], right_lab, 10.5, W - 40, ly, anchor="end", attrs=f'fill="{p["muted"]}"')
    parts.append(rg)

    defs_xml = f"<defs>{gs.defs_xml()}</defs>"
    parts.insert(1, defs_xml)
    style = (
        "<style>"
        + "".join(kf_blocks)
        + "@media (prefers-reduced-motion: reduce){[style*='animation']{animation:none !important;opacity:1 !important;}}"
        + "</style>"
    )
    parts.insert(2, style)
    parts.append("</svg>")
    return "".join(parts)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs(out, exist_ok=True)
    for mode, p in (("dark", DARK), ("light", LIGHT)):
        svg = build(p, mode)
        with open(os.path.join(out, f"banner-{mode}.svg"), "w") as f:
            f.write(svg)
        print(f"wrote banner-{mode}.svg ({len(svg)} bytes)")
