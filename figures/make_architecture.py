"""Sinh sơ đồ kiến trúc mô hình (SVG) theo đúng code trong method/ và train.py.

Chạy:  python3 figures/make_architecture.py
Render PNG:  google-chrome --headless --screenshot=figures/model_architecture.png \
             --window-size=1900,1220 --force-device-scale-factor=2 figures/model_architecture.svg
"""
import os

W, H = 1900, 1220
out = []

FONT = "Arial, 'Liberation Sans', 'DejaVu Sans', sans-serif"

# ---------------------------------------------------------------- colours
G_PANEL, G_PANEL_S = "#eefae6", "#8cc56b"
G_BAR, G_BAR_S = "#a8e38a", "#5e9e3e"
G_TOK, G_TOK_S = "#3f9a2a", "#2c6e1d"
B_PANEL, B_PANEL_S = "#d4e8f7", "#6aa6d6"
B_BAR, B_BAR_S = "#9fd0f2", "#4a8cc4"
B_TOK, B_TOK_S = "#1f7fe0", "#155ca8"
Y_TOK, Y_TOK_S = "#ffe14d", "#c9a600"
PINK, PINK_S = "#fde3e3", "#e48a8a"
BEIGE, BEIGE_S = "#f7f0dc", "#b9a06a"
CREAM, CREAM_S = "#fff4cc", "#c9a84a"
MLP_F, MLP_S = "#c9edb6", "#5e9e3e"
CONV_F, CONV_S = "#7fd65a", "#3f8f25"
GRAY_F, GRAY_S = "#eeeeee", "#8c8c8c"
FROZEN_F, FROZEN_S = "#ffe7a6", "#c27c0e"
LAV_F, LAV_S = "#ddd4f7", "#7d6bc2"
DETACH_F, DETACH_S = "#8ecbf0", "#3d88bf"


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def rect(x, y, w, h, fill, stroke, rx=6, sw=1.4, dash=None, opacity=1.0):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" '
               f'stroke="{stroke}" stroke-width="{sw}"{d} fill-opacity="{opacity}"/>')


def text(x, y, s, size=12, anchor="middle", weight="normal", color="#1a1a1a", italic=False, rotate=None):
    st = ' font-style="italic"' if italic else ""
    rot = f' transform="rotate({rotate} {x} {y})"' if rotate is not None else ""
    out.append(f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" text-anchor="{anchor}" '
               f'font-weight="{weight}" fill="{color}"{st}{rot} dominant-baseline="middle">{s}</text>')


def box(x, y, w, h, lines, fill, stroke, size=12, weight="normal", rx=6, dash=None, sw=1.4, color="#1a1a1a"):
    rect(x, y, w, h, fill, stroke, rx=rx, dash=dash, sw=sw)
    if isinstance(lines, str):
        lines = [lines]
    lh = size * 1.25
    y0 = y + h / 2 - lh * (len(lines) - 1) / 2
    for i, ln in enumerate(lines):
        text(x + w / 2, y0 + i * lh, ln, size=size, weight=weight, color=color)


def arrow(pts, color="#111", sw=1.6, dash=None, head=True):
    d = "M " + " L ".join(f"{px} {py}" for px, py in pts)
    da = f' stroke-dasharray="{dash}"' if dash else ""
    mk = ' marker-end="url(#ah)"' if head else ""
    if head and color != "#111":
        mk = ' marker-end="url(#ah_g)"'
    out.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw}"{da}{mk} '
               f'stroke-linejoin="round"/>')


def token(x, y, fill, stroke, s=14):
    out.append(f'<rect x="{x}" y="{y}" width="{s}" height="{s}" rx="3" fill="{fill}" stroke="{stroke}" '
               f'stroke-width="1.1"/>')


def op(cx, cy, sym, r=9):
    out.append(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="#fff" stroke="#111" stroke-width="1.5"/>')
    if sym == "+":
        out.append(f'<path d="M {cx-r} {cy} L {cx+r} {cy} M {cx} {cy-r} L {cx} {cy+r}" stroke="#111" stroke-width="1.4"/>')
    else:
        k = r * 0.707
        out.append(f'<path d="M {cx-k} {cy-k} L {cx+k} {cy+k} M {cx-k} {cy+k} L {cx+k} {cy-k}" '
                   f'stroke="#111" stroke-width="1.4"/>')


def flame(x, y, s=1.0):
    """Biểu tượng trainable (ngọn lửa), (x, y) = đáy."""
    out.append(f'<g transform="translate({x} {y}) scale({s})">'
               '<path d="M0 0 C -7 0 -8 -8 -4 -13 C -4 -9 -2 -8 -1 -9 C -3 -14 0 -18 3 -20 '
               'C 2 -15 8 -12 7 -6 C 7 -2 4 0 0 0 Z" fill="#ff6a00" stroke="#c43c00" stroke-width="0.8"/>'
               '<path d="M0 -1 C -3 -1 -4 -4 -2 -7 C -1 -5 1 -5 1 -7 C 3 -5 4 -3 2 -1 Z" fill="#ffd23f"/>'
               '</g>')


def snow(cx, cy, r=7):
    """Biểu tượng frozen (bông tuyết)."""
    segs = []
    for a in (0, 60, 120):
        segs.append(f'<line x1="{-r}" y1="0" x2="{r}" y2="0" transform="rotate({a})"/>')
        for sgn in (1, -1):
            segs.append(f'<path d="M {sgn*r*0.55} -3 L {sgn*r*0.85} 0 L {sgn*r*0.55} 3" fill="none" '
                        f'transform="rotate({a})"/>')
    out.append(f'<g transform="translate({cx} {cy})" stroke="#3a86d4" stroke-width="1.5" '
               f'stroke-linecap="round">{"".join(segs)}</g>')


def vdots(x, y):
    for i in range(3):
        out.append(f'<circle cx="{x}" cy="{y + i*5}" r="1.3" fill="#333"/>')


def hdots(x, y):
    text(x, y, "…", size=18, weight="bold")


# =================================================================== canvas
out.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">')
out.append('<defs>'
           '<marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
           '<path d="M0 0 L10 5 L0 10 z" fill="#111"/></marker>'
           '<marker id="ah_g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
           '<path d="M0 0 L10 5 L0 10 z" fill="#777"/></marker>'
           '<pattern id="dots" width="16" height="16" patternUnits="userSpaceOnUse">'
           '<circle cx="2" cy="2" r="0.9" fill="#e3e3e3"/></pattern>'
           '<radialGradient id="hm" cx="0.62" cy="0.38" r="0.45">'
           '<stop offset="0" stop-color="#ff2a00"/><stop offset="0.35" stop-color="#ffd000"/>'
           '<stop offset="0.65" stop-color="#21c4a5"/><stop offset="1" stop-color="#1a237e" stop-opacity="0"/>'
           '</radialGradient>'
           '<linearGradient id="obj" x1="0" y1="0" x2="1" y2="1">'
           '<stop offset="0" stop-color="#a56a3c"/><stop offset="1" stop-color="#4a2a14"/></linearGradient>'
           '</defs>')
rect(0, 0, W, H, "#ffffff", "#ffffff", rx=0)
rect(0, 0, W, H, "url(#dots)", "none", rx=0)


# =================================================================== input image + patch embedding
def input_image(x, y, s=110):
    rect(x, y, s, s, "#202428", "#111", rx=4)
    out.append(f'<circle cx="{x+s/2}" cy="{y+s/2}" r="{s*0.34}" fill="url(#obj)"/>')
    out.append(f'<path d="M {x+s*0.55} {y+s*0.30} l 8 9 l -5 6 l 9 8" fill="none" stroke="#ff3b30" '
               f'stroke-width="2.2" stroke-linecap="round"/>')


input_image(25, 75)
text(80, 200, "Input image", size=12, weight="bold")
text(80, 215, "518 × 518", size=11, color="#555")

rect(152, 40, 30, 215, G_BAR, G_BAR_S, rx=5)
text(167, 147, "Patch embedding (conv 14×14)", size=12, weight="bold", rotate=-90)
arrow([(135, 130), (150, 130)])

# =================================================================== ViT panel
VX, VY, VW, VH = 245, 18, 815, 285
rect(VX, VY, VW, VH, G_PANEL, G_PANEL_S, rx=12, sw=1.6)
text(VX + 14, VY + 16, "Visual encoder  ·  CLIP ViT-L/14@336, 24 blocks (37×37 patch tokens + CLS)",
     size=12.5, weight="bold", anchor="start", color="#2d5e1a")

for ty in (110, 140, 175):
    token(196, ty, G_TOK, G_TOK_S)
    arrow([(182, ty + 7), (194, ty + 7)], sw=1.2)
vdots(203, 157)
arrow([(212, 142), (258, 142)], sw=1.3)

groups = [("Blocks 1–6", "ℓ = 6"), ("Blocks 7–12", "ℓ = 12"), ("Blocks 13–18", "ℓ = 18"),
          ("Blocks 19–24", "ℓ = 24")]
for gi, (name, tap) in enumerate(groups):
    gx = 262 + gi * 197
    # token columns
    for col, cx in enumerate((gx, gx + 82)):
        for ty in (110, 140, 175):
            token(cx, ty, G_TOK, G_TOK_S)
            arrow([(cx + 15, ty + 7), (cx + 28, ty + 7)], sw=1.2)
        vdots(cx + 7, 157)
    hdots(gx + 55, 142)
    bx = gx + 150
    rect(bx, 72, 22, 185, G_BAR, G_BAR_S, rx=4)
    snow(bx + 11, 248)
    text(bx + 11, 272, name, size=11, weight="bold", color="#2d5e1a")
    text(bx + 11, 287, tap, size=10.5, color="#2d5e1a", italic=True)
    # snowflakes under token columns
    snow(gx + 7, 200)
    arrow([(bx + 22, 142), (bx + 34, 142)], sw=1.3) if gi < 3 else None

# visual prompts in the last group
gx = 262 + 3 * 197
for ty in (210, 232):
    token(gx + 82, ty, Y_TOK, Y_TOK_S)
    arrow([(gx + 97, ty + 7), (gx + 110, ty + 7)], sw=1.2)
flame(gx + 72, 224, 0.75)
flame(gx + 72, 246, 0.75)
text(gx + 28, 228, "V-prompts", size=10, color="#8a6d00", anchor="middle")
text(gx + 28, 241, "(len 2 / block)", size=9.5, color="#8a6d00", anchor="middle")

# prompt-free frozen copy (seg branch)
rect(gx - 6, 38, 196, 26, "#ffffff", "#7a7a7a", rx=5, dash="4 3", opacity=0.85)
text(gx + 92, 51, "prompt-free copy of blocks 19–24 (no_grad)", size=9.5, color="#444")
snow(gx - 14, 51, 5)

# =================================================================== ViT outputs
# Seg tokens (top) -> Detach -> seg head
arrow([(VX + VW, 51), (1092, 51)])
box(1094, 36, 74, 30, "Detach", DETACH_F, DETACH_S, size=12, weight="bold")
text(1180, 30, "S_ℓ  seg tokens (ℓ = 6, 12, 18, 24)", size=10.5, anchor="start", color="#1d4f7a", italic=True)
arrow([(1168, 51), (1378, 51)])

# Patch tokens with visual prompts
arrow([(VX + VW, 142), (1082, 142)])
box(1084, 120, 262, 44, ["Patch tokens F_ℓ (with V-prompts)", "ℓ ∈ {6, 12, 18, 24},  1369 × 1024"],
    "#d9f2cc", G_BAR_S, size=11.5, weight="bold")


# =================================================================== Image-level head (pink)
IX, IY, IW, IH = 1070, 182, 290, 640
rect(IX, IY, IW, IH, PINK, PINK_S, rx=10, sw=1.5)
arrow([(VX + VW, 215), (1082, 215)])
text(IX + IW - 10, IY + IH - 14, "Image-level head", size=12.5, weight="bold", anchor="end", color="#a33")
flame(IX + IW - 128, IY + IH - 6, 0.8)

box(1084, 196, 118, 40, ["Global image", "feature f_g (768)"], "#c3e6b0", G_BAR_S, size=11, weight="bold")
arrow([(1143, 236), (1143, 252)])
box(1084, 254, 118, 50, ["Linear 768→768", "+ Dropout + L2", "(cls_token_layer)"], "#fff7d6", "#c9a84a", size=10.5)
flame(1197, 272, 0.6)

# patch path column
PCX = 1290
arrow([(PCX, 164), (PCX, 194)])
box(1222, 196, 132, 42, ["Linear ×4 (1024→768)", "+ L2 (patch_token_layer)"], "#fff7d6", "#c9a84a", size=10)
arrow([(PCX, 238), (PCX, 268)])
rect(1216, 256, 140, 236, "#ffffff", "#c46a6a", rx=8, dash="5 3", opacity=0.55)
text(1270, 482, "Global_Feature", size=10.5, weight="bold", color="#a33")
box(1226, 270, 120, 28, "Concat → L × 3072", "#fff7d6", "#c9a84a", size=10.5)
arrow([(PCX - 4, 298), (PCX - 4, 312)])
box(1226, 314, 120, 28, "Linear 3072→512", "#fff7d6", "#c9a84a", size=10.5)
arrow([(PCX - 4, 342), (PCX - 4, 356)])
box(1226, 358, 120, 44, ["Attention pooling", "Linear 512→1,", "softmax over L"], "#fff7d6", "#c9a84a", size=10)
arrow([(PCX - 4, 402), (PCX - 4, 416)])
box(1226, 418, 120, 44, ["Linear 512→768", "+ L2"], "#fff7d6", "#c9a84a", size=10.5)

# merge
op(1215, 540, "+")
arrow([(1143, 304), (1143, 540), (1204, 540)])
arrow([(1332, 462), (1332, 540), (1226, 540)])
arrow([(1215, 549), (1215, 566)])
box(1130, 568, 170, 42, ["Linear 768→768 + L2", "(image_mapping)"], "#fff7d6", "#c9a84a", size=10.5)
arrow([(1215, 610), (1215, 641)])
op(1215, 652, "x")
arrow([(1215, 661), (1215, 684)])
box(1130, 686, 170, 32, "100 · cos  →  softmax", "#ffffff", "#c46a6a", size=10.5)
arrow([(1215, 718), (1215, 742)])
token(1194, 744, "#5cc94a", "#2c6e1d", 20)
token(1215, 744, "#f0473b", "#a1221a", 20)
text(1215, 782, "Anomaly score s = P(abnormal)", size=11.5, weight="bold")

# =================================================================== frozen image encoder + MLP b_i
arrow([(80, 222), (80, 345), (243, 345)])
box(245, 322, 200, 46, ["Frozen CLIP Image Encoder", "(no prompt)  →  CLS f_c (768)"],
    FROZEN_F, FROZEN_S, size=11, weight="bold", dash="5 3", sw=1.6)
snow(255, 330, 6)
box(245, 392, 200, 46, ["Image centroids c_n, c_a", "(from Stage 1, MLP-a space)"],
    GRAY_F, GRAY_S, size=11, weight="bold")
snow(255, 400, 6)

arrow([(445, 345), (490, 345)])
arrow([(445, 415), (490, 415)])
rect(492, 318, 236, 124, MLP_F, MLP_S, rx=8)
text(610, 336, "MLP b_i  (i = 1…6, one per text block)", size=11.5, weight="bold")
box(508, 352, 204, 22, "Dropout → Linear 768→512", "#ffffff", MLP_S, size=10.5, rx=4)
box(508, 380, 204, 22, "GELU", "#ffffff", MLP_S, size=10.5, rx=4)
box(508, 408, 204, 22, "Linear 512→2·768 (2 prompt tokens)", "#ffffff", MLP_S, size=10.5, rx=4)
flame(718, 340, 0.75)

arrow([(728, 380), (768, 380)])
rect(770, 318, 245, 124, CREAM, CREAM_S, rx=8)
text(892, 334, "State prompt (StatePromptGenerator)", size=11.5, weight="bold")
text(892, 356, "p_i = b_i(f_c),   Δ_i = b_i(c_a) − b_i(c_n)", size=11)
text(892, 378, "normal sentences:   p_i − ½ Δ_i", size=11, color="#2b7a1f")
text(892, 398, "abnormal sentences: p_i + ½ Δ_i", size=11, color="#c0261b")
text(892, 422, "L_centroid: pull p_i → b_i(c_y), push b_i(c_¬y)", size=10, color="#555", italic=True)

# =================================================================== text branch
# prompt cards
rect(14, 512, 168, 56, "#ffffff", "#9a9a9a", rx=6)
text(98, 530, "a bad photo of a", size=11)
out.append(f'<text x="98" y="548" font-family="{FONT}" font-size="11" text-anchor="middle" dominant-baseline="middle">'
           '<tspan fill="#2b9a1f" font-weight="bold">flawless</tspan> {cls}.</text>')
rect(24, 570, 168, 78, "#ffffff", "#9a9a9a", rx=6)
text(108, 586, "a cropped photo of the", size=11)
out.append(f'<text x="108" y="603" font-family="{FONT}" font-size="11" text-anchor="middle" dominant-baseline="middle">'
           '{cls} <tspan fill="#d2261b" font-weight="bold">with defect</tspan>.</text>')
text(108, 619, "…", size=12)
text(108, 634, "4 templates × (7 normal + 5 abnormal)", size=9.3, color="#555")
arrow([(192, 600), (204, 600)])

rect(206, 470, 28, 250, B_BAR, B_BAR_S, rx=5)
text(220, 595, "Word embedding", size=12, weight="bold", rotate=-90)

TX, TY, TW, TH = 245, 470, 760, 250
rect(TX, TY, TW, TH, B_PANEL, B_PANEL_S, rx=12, sw=1.6)
text(TX + 14, TY + 16, "Text encoder  ·  CLIP transformer, 12 blocks", size=12.5, weight="bold",
     anchor="start", color="#1d4f7a")

for ty in (580, 610, 645):
    token(236 + 2, ty, B_TOK, B_TOK_S) if False else None
arrow([(234, 612), (262, 612)], sw=1.3)

tgroups = [("Blocks 1–6", "frozen, no prompt"), ("Blocks 7–12", "+ dynamic prompts, causal mask")]
for gi, (name, sub) in enumerate(tgroups):
    gx = 268 + gi * 385
    cols = (gx, gx + 120, gx + 240)
    for ci, cx in enumerate(cols):
        for ty in (580, 610, 645):
            token(cx, ty, B_TOK, B_TOK_S)
            arrow([(cx + 15, ty + 7), (cx + 28, ty + 7)], sw=1.2)
        vdots(cx + 7, 627)
        snow(cx + 7, 672)
        if ci < 2:
            hdots(cx + 72, 612)
    bx = gx + 300
    rect(bx, 500, 22, 190, B_BAR, B_BAR_S, rx=4)
    snow(bx + 11, 682)
    text(bx - 6 - 125, 700, "", size=1)
    text(gx + 150, 703, f"{name}  ({sub})", size=11, weight="bold", color="#1d4f7a")
    if gi == 0:
        arrow([(bx + 22, 612), (bx + 50, 612)], sw=1.3)

# yellow text prompts in group 2
gx = 268 + 385
for cx in (gx, gx + 120, gx + 240):
    for ty in (520, 545):
        token(cx, ty, Y_TOK, Y_TOK_S)
        arrow([(cx + 15, ty + 7), (cx + 28, ty + 7)], sw=1.2)
    flame(cx - 8, 536, 0.6)
# prompt arrow from the state-prompt box
arrow([(892, 442), (892, 470), (892, 470)], sw=1.6)
arrow([(892, 470), (892, 486), (gx + 7, 486), (gx + 7, 516)], sw=1.4)
text(880, 478, "prompt tokens replaced at each of blocks 7–12", size=9.8, color="#6b5600",
     italic=True, anchor="end")

# text output
text(TX + TW - 8, 645, "", size=1)
arrow([(TX + TW, 612), (1020, 612)])
token(1022, 603, "#5cc94a", "#2c6e1d", 18)
token(1040, 603, "#f0473b", "#a1221a", 18)
text(1040, 590, "T_p", size=11.5, weight="bold", italic=True)
text(1036, 632, "EOT·proj,", size=9, color="#555")
text(1036, 643, "mean/state", size=9, color="#555")
arrow([(1058, 612), (1100, 612), (1100, 652), (1204, 652)])

# frozen text encoder
arrow([(220, 720), (220, 890), (393, 890)])
box(395, 867, 250, 46, ["Frozen CLIP Text Encoder", "(no prompt, cached per class name)"],
    FROZEN_F, FROZEN_S, size=11, weight="bold", dash="5 3", sw=1.6)
snow(406, 875, 6)
arrow([(645, 890), (668, 890)])
token(670, 881, "#5cc94a", "#2c6e1d", 18)
token(688, 881, "#f0473b", "#a1221a", 18)
text(688, 868, "T_f", size=11.5, weight="bold", italic=True)
arrow([(706, 890), (1420, 890), (1420, 772)])

# =================================================================== Seg head (beige)
SX, SY, SW_, SH = 1380, 18, 505, 690
rect(SX, SY, SW_, SH, BEIGE, BEIGE_S, rx=10, sw=1.5)
text(SX + 14, SY + 16, "SegPatchProjector  (one per layer ℓ, fp32)", size=12.5, weight="bold",
     anchor="start", color="#6b5520")
flame(SX + 325, SY + 24, 0.8)

CX = 1632
arrow([(SX, 51), (CX, 51), (CX, 74)], head=False)
arrow([(CX, 74), (1508, 74), (1508, 82)])
arrow([(CX, 74), (1770, 74), (1770, 76)])
text(CX + 8, 61, "x = S_ℓ[:, 1:]  (drop CLS, 1024-d)", size=9.8, color="#555", italic=True, anchor="start")

box(1414, 84, 188, 30, "Linear 1024→768 (head)", "#fff7d6", "#c9a84a", size=11)
arrow([(1508, 114), (1508, 128)])
box(1414, 130, 188, 30, "L2-norm × √768", "#ffffff", "#c9a84a", size=11)

rect(1668, 76, 204, 182, LAV_F, LAV_S, rx=8)
text(1770, 92, "MLP (residual)", size=11.5, weight="bold", color="#4b3a8f")
for i, lbl in enumerate(["LayerNorm(1024)", "Linear 1024→256", "GELU", "Linear 256→768"]):
    yy = 104 + i * 38
    box(1684, yy, 172, 26, lbl, "#ffffff", LAV_S, size=10.5, rx=4)
    if i < 3:
        arrow([(1770, yy + 26), (1770, yy + 36)], sw=1.2)

op(CX, 284, "+")
arrow([(1508, 160), (1508, 284), (CX - 11, 284)])
arrow([(1770, 258), (1770, 284), (CX + 11, 284)])
arrow([(CX, 293), (CX, 308)])
box(1537, 310, 190, 28, "Reshape  L×768 → 768×37×37", "#ffffff", "#c9a84a", size=10.5)
arrow([(CX, 338), (CX, 368)])

rect(1534, 358, 196, 262, "#ffffff", "#8a8a8a", rx=8, dash="5 3", opacity=0.5)
text(1528, 489, "Conv decoder", size=11, weight="bold", color="#3f6f25", rotate=-90)
conv = [("Conv 1×1  768→128", CONV_F), ("GroupNorm(8)", "#c9f0b6"), ("GeLU", CONV_F),
        ("DW-Conv 3×3 (g=128)", CONV_F), ("GeLU", CONV_F), ("Conv 1×1  128→768", CONV_F)]
for i, (lbl, fc) in enumerate(conv):
    yy = 370 + i * 41
    box(1552, yy, 160, 28, lbl, fc, CONV_S, size=11, weight="bold", rx=5)
    if i < len(conv) - 1:
        arrow([(CX, yy + 28), (CX, yy + 39)], sw=1.2)
op(CX, 642, "+")
arrow([(CX, 603), (CX, 631)])
arrow([(CX, 352), (1800, 352), (1800, 642), (CX + 11, 642)])
text(1806, 500, "skip", size=10, color="#555", italic=True, anchor="start")
arrow([(CX, 651), (CX, 664)])
box(1557, 666, 150, 28, "z_ℓ  →  L2-norm", "#d9f2cc", G_BAR_S, size=11, weight="bold")

# ---- maps
arrow([(CX, 694), (CX, 722), (1420, 722), (1420, 748)])
arrow([(CX, 722), (1765, 722), (1765, 734)])
op(1420, 760, "x")
text(1442, 786, "", size=1)
arrow([(1429, 760), (1448, 760)])
box(1450, 744, 160, 34, ["100·cos → softmax", "mean over ℓ → M_text"], "#ffffff", "#c9a84a", size=10.3)
box(1655, 736, 220, 46, ["Prototype logits cos(z_ℓ, Proj(c^p_ℓ)) / τ", "softmax, mean over ℓ → M_proto"],
    "#eeeeee", GRAY_S, size=10.2)
arrow([(1530, 778), (1530, 806)])
arrow([(1765, 782), (1765, 794), (1700, 794), (1700, 806)])
box(1450, 808, 290, 40, ["Anomaly map = (1 − w)·M_text + w·M_proto", "(w = proto_map_weight = 0.5, test only)"],
    "#fff4cc", CREAM_S, size=10.5, weight="bold")
arrow([(1740, 828), (1790, 828)])
rect(1792, 792, 84, 84, "#0d1b4c", "#111", rx=4)
out.append('<circle cx="1834" cy="834" r="40" fill="url(#hm)"/>')
text(1834, 888, "Anomaly map", size=11.5, weight="bold")

# =================================================================== Stage 1 panel
S1X, S1Y, S1W, S1H = 14, 940, 890, 265
rect(S1X, S1Y, S1W, S1H, "#f5f5f5", "#9a9a9a", rx=12, sw=1.5)
text(S1X + 14, S1Y + 18, "Stage 1  ·  Prior learning on cached frozen-CLIP features  (train.py --stage 1)",
     size=12.5, weight="bold", anchor="start", color="#333")
box(30, 990, 220, 110, ["Frozen CLIP features", "• CLS f_c  (768-d, image label)", "• patch tokens of layer ℓ",
                        "  (1024-d, label from mask:", "  0 if clean, 1 if > 25% defect)"],
    FROZEN_F, FROZEN_S, size=10.5, dash="5 3", sw=1.5)
snow(42, 1000, 6)
arrow([(250, 1045), (290, 1045)])
rect(292, 978, 270, 140, MLP_F, MLP_S, rx=8)
text(427, 994, "MLP a  (1 for CLS + 1 per layer ℓ)", size=11.5, weight="bold")
flame(548, 1000, 0.75)
for i, lbl in enumerate(["LayerNorm → Linear d→512", "GELU → Dropout(0.1)", "Linear 512→d"]):
    yy = 1006 + i * 30
    box(310, yy, 234, 22, lbl, "#ffffff", MLP_S, size=10.5, rx=4)
    if i < 2:
        arrow([(427, yy + 22), (427, yy + 30)], sw=1.1)
text(427, 1104, "z = x + MLP(x)   (residual)", size=10.5, italic=True)

arrow([(562, 1010), (606, 1010)])
box(608, 990, 280, 38, ["Linear d→1  →  BCE (pos-weighted)"], "#ffffff", "#888", size=10.5)
arrow([(562, 1050), (606, 1050)])
box(608, 1036, 280, 30, "SupCon loss (τ = 0.1) on z", "#ffffff", "#888", size=10.5)
arrow([(562, 1095), (606, 1095)])
box(608, 1076, 280, 50, ["class mean of z on train set →", "c_n, c_a (image, 768)   c^p_{ℓ,n}, c^p_{ℓ,a} (1024)"],
    GRAY_F, GRAY_S, size=10.5, weight="bold")
text(459, 1150, "Centroids are frozen buffers in Stage 2: they feed MLP b_i (state prompt + L_centroid) and the",
     size=10.5, color="#444", italic=True)
text(459, 1166, "SegPatchProjector (prototype logits → L_patch and M_proto).  Losses: BCE + SupCon, AdamW + cosine LR.",
     size=10.5, color="#444", italic=True)

# =================================================================== Stage 2 objective + legend
LX, LY, LW, LH = 920, 940, 966, 265
rect(LX, LY, LW, LH, "#fbfbfb", "#9a9a9a", rx=12, sw=1.5)
text(LX + 14, LY + 18, "Stage 2  ·  Training objective  (TwoStageTrainer, AdamW lr 1e-4)", size=12.5,
     weight="bold", anchor="start", color="#333")
lines = [
    ("L = L_cls + L_seg + λ_c·L_centroid + λ_p·L_patch + λ_t·L_text + λ_v·L_img", True),
    ("• L_cls = Focal(s, y)                                     — image-level score", False),
    ("• L_seg = Σ_ℓ [ Focal(M_ℓ, G) + Dice(M_ℓ^abn, G) + Dice(M_ℓ^nor, 1 − G) ]   — per-layer text-seg maps", False),
    ("• L_centroid = CE( [cos(p_i, b_i(c_n)), cos(p_i, b_i(c_a))] / 0.07, y )   — averaged over the 6 MLP b_i", False),
    ("• L_patch = class-balanced CE of patch-vs-centroid logits, patch labels from the GT mask", False),
    ("• L_text, L_img = 1 − cos(prompted feature, frozen-CLIP feature)   — consistency regularisers", False),
]
for i, (ln, bold) in enumerate(lines):
    text(LX + 18, LY + 46 + i * 21, esc(ln), size=11.3 if not bold else 12, weight="bold" if bold else "normal",
         anchor="start", color="#222")

# legend
ly = LY + 186
rect(LX + 12, ly - 6, LW - 24, 68, "#ffffff", "#c8c8c8", rx=8)
flame(LX + 34, ly + 20, 0.9)
text(LX + 46, ly + 12, "trainable", size=11, anchor="start")
snow(LX + 132, ly + 12)
text(LX + 146, ly + 12, "frozen (CLIP weights)", size=11, anchor="start")
token(LX + 286, ly + 5, Y_TOK, Y_TOK_S)
text(LX + 306, ly + 12, "prompt tokens", size=11, anchor="start")
token(LX + 410, ly + 5, G_TOK, G_TOK_S)
text(LX + 430, ly + 12, "visual tokens", size=11, anchor="start")
token(LX + 528, ly + 5, B_TOK, B_TOK_S)
text(LX + 548, ly + 12, "text tokens", size=11, anchor="start")
token(LX + 640, ly + 5, "#5cc94a", "#2c6e1d")
token(LX + 655, ly + 5, "#f0473b", "#a1221a")
text(LX + 676, ly + 12, "[normal | abnormal] embedding", size=11, anchor="start")
op(LX + 32, ly + 40, "+", r=7)
text(LX + 46, ly + 40, "element-wise add", size=11, anchor="start")
op(LX + 172, ly + 40, "x", r=7)
text(LX + 186, ly + 40, "cosine similarity with [T_normal, T_abnormal]", size=11, anchor="start")
rect(LX + 470, ly + 32, 30, 16, "#ffffff", "#777", rx=3, dash="4 3")
text(LX + 508, ly + 40, "frozen / no-grad module", size=11, anchor="start")
box(LX + 680, ly + 30, 60, 20, "Detach", DETACH_F, DETACH_S, size=10.5, weight="bold", rx=4)
text(LX + 748, ly + 40, "stop-gradient", size=11, anchor="start")

out.append("</svg>")

path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_architecture.svg")
with open(path, "w", encoding="utf-8") as f:
    f.write("\n".join(out))
print("saved", path)
