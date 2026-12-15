#!/usr/bin/env python3
"""Footer banner: the same transaction-to-stamp pipeline at a smaller scale
with a tagline. Run `python3 make_footer.py` to regenerate
footer-dark.svg / footer-light.svg."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from svgtext import Font, GlyphSheet
from make_banner import DARK, LIGHT, FONT_FILES, _num, receipt_icon, stamp_ring

W, H = 1200, 200

TXN = (60, 110)
NULLV = (190, 110)
FEAT = (320, 110)
NORM = (450, 110)
BAL = (580, 110)
LANE_X0, LANE_X1 = 700, 840
RF_Y = 90
LGBM_Y = 130
OUT = (940, 110)


def build(p, mode):
    gs = GlyphSheet()
    fonts = {k: Font(v, f"f-{mode}-{k}") for k, v in FONT_FILES.items()}

    parts = [
        f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
        f'role="img" aria-label="CreditFraudDetection footer">'
    ]
    parts.append(
        f'<defs><linearGradient id="{mode}-fv" x1="0" y1="0" x2="0.1" y2="1">'
        f'<stop offset="0" stop-color="{p["bg1"]}"/><stop offset="1" stop-color="{p["bg0"]}"/></linearGradient></defs>'
    )
    parts.append(f'<rect width="{W}" height="{H}" fill="url(#{mode}-fv)"/>')
    parts.append(f'<rect x="0.5" y="0.5" width="{W-1}" height="{H-1}" rx="12" fill="none" stroke="{p["line"]}"/>')

    base = [
        f"M {TXN[0]+14} {TXN[1]} H {NULLV[0]-6}",
        f"M {NULLV[0]+6} {NULLV[1]} H {FEAT[0]-6}",
        f"M {FEAT[0]+6} {FEAT[1]} H {NORM[0]-6}",
        f"M {NORM[0]+6} {NORM[1]} H {BAL[0]-6}",
        f"M {BAL[0]+6} {BAL[1]} L {LANE_X0} {RF_Y}",
        f"M {BAL[0]+6} {BAL[1]} L {LANE_X0} {LGBM_Y}",
        f"M {LANE_X0} {RF_Y} H {LANE_X1}",
        f"M {LANE_X0} {LGBM_Y} H {LANE_X1}",
        f"M {LANE_X1} {RF_Y} L {OUT[0]-16} {OUT[1]}",
        f"M {LANE_X1} {LGBM_Y} L {OUT[0]-16} {OUT[1]}",
    ]
    parts.append(f'<path d="{" ".join(base)}" fill="none" stroke="{p["gold"]}" stroke-width="1.5" opacity="0.85"/>')

    parts.append(receipt_icon(*TXN, p, scale=0.5))
    for pt in (NULLV, FEAT, NORM):
        parts.append(f'<circle cx="{pt[0]}" cy="{pt[1]}" r="3.2" fill="{p["node_fill"]}" stroke="{p["gold"]}" stroke-width="1.1"/>')
    parts.append(f'<circle cx="{BAL[0]}" cy="{BAL[1]}" r="3.6" fill="{p["node_fill"]}" stroke="{p["gold"]}" stroke-width="1.1"/>')
    parts.append(stamp_ring(OUT[0], OUT[1], p, scale=0.45))

    tag, _ = gs.text(
        fonts["mono_400"],
        "200,000 transactions, 18.8:1 imbalanced -- balanced, trained, verified in parallel",
        13, W / 2, H - 34, anchor="middle", attrs=f'fill="{p["sub"]}"',
    )
    parts.append(tag)
    name, _ = gs.text(
        fonts["display"], "CreditFraudDetection", 15, W / 2, H - 12,
        anchor="middle", attrs=f'fill="{p["muted"]}"',
    )
    parts.append(name)

    parts.insert(1, f"<defs>{gs.defs_xml()}</defs>")
    parts.append("</svg>")
    return "".join(parts)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs(out, exist_ok=True)
    for mode, p in (("dark", DARK), ("light", LIGHT)):
        svg = build(p, mode)
        with open(os.path.join(out, f"footer-{mode}.svg"), "w") as f:
            f.write(svg)
        print(f"wrote footer-{mode}.svg ({len(svg)} bytes)")
