"""Sinh sơ đồ luồng code (SVG): train.sh -> stage 1 -> stage 2 -> test, theo cấu hình trong train.sh.

Chạy:  /usr/bin/python3.10 figures/make_code_flow.py
Render PNG:  google-chrome --headless --screenshot=figures/code_flow.png \
             --window-size=1800,1900 --force-device-scale-factor=2 figures/code_flow.svg
"""
import os
import sys

from PIL import ImageFont

W, H = 1800, 1900
SANS = "'Liberation Sans', Arial, 'DejaVu Sans', sans-serif"
MONO = "'DejaVu Sans Mono', 'Liberation Mono', monospace"
INK, MUTED, LINE = "#1c2430", "#5b6675", "#3a4656"

# loại khối: (nền, viền)
KIND = {
    "step": ("#ffffff", "#7d8a9a"),     # bước code, không có tham số học
    "train": ("#dcf1df", "#3f8f52"),    # có tham số học
    "frozen": ("#dfeaf8", "#4a7fb8"),   # CLIP đóng băng
    "file": ("#f6ecd2", "#a98632"),     # file trên đĩa
    "out": ("#1c2430", "#1c2430"),      # đầu ra
}
out, problems = [], []


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


_fonts = {}


def width(s, size, mono=False, bold=False):
    key = (size, mono, bold)
    if key not in _fonts:
        name = ("DejaVuSansMono" + ("-Bold" if bold else "")) if mono else \
               ("LiberationSans-" + ("Bold" if bold else "Regular"))
        _fonts[key] = ImageFont.truetype(name + ".ttf", size * 10)
    return _fonts[key].getlength(s) / 10


def text(x, y, s, size=13, anchor="start", bold=False, mono=False, color=INK, maxw=None):
    w = width(s, size, mono, bold)
    if maxw is not None and w > maxw:
        problems.append(f"{w:.0f} > {maxw:.0f}: {s}")
    out.append(f'<text x="{x}" y="{y}" font-family="{MONO if mono else SANS}" font-size="{size}" '
               f'text-anchor="{anchor}" font-weight="{"bold" if bold else "normal"}" fill="{color}" '
               f'dominant-baseline="central">{esc(s)}</text>')


def rect(x, y, w, h, fill, stroke, rx=6, sw=1.4, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" '
               f'stroke-width="{sw}"{d}/>')


def node(x, y, w, h, title, lines=(), kind="step", tsize=13):
    """Khối: tên hàm / file (mono, đậm) + các dòng giải thích, canh giữa theo chiều dọc."""
    fill, stroke = KIND[kind]
    if kind == "file":
        c = 13
        out.append(f'<path d="M {x} {y} H {x+w-c} L {x+w} {y+c} V {y+h} H {x} Z" fill="{fill}" stroke="{stroke}" '
                   f'stroke-width="1.4"/><path d="M {x+w-c} {y} V {y+c} H {x+w}" fill="none" stroke="{stroke}" '
                   f'stroke-width="1.4"/>')
    else:
        rect(x, y, w, h, fill, stroke)
    col = "#ffffff" if kind == "out" else INK
    sub = "#d5dbe3" if kind == "out" else "#3a4656"
    lh = 18
    y0 = y + h / 2 - lh * len(lines) / 2
    text(x + w / 2, y0, title, tsize, "middle", True, True, col, maxw=w - 14)
    for i, ln in enumerate(lines):
        text(x + w / 2, y0 + (i + 1) * lh, ln, 13, "middle", color=sub, maxw=w - 14)


def arrow(*pts, dash=None):
    d = "M " + " L ".join(f"{a} {b}" for a, b in pts)
    da = f' stroke-dasharray="{dash}"' if dash else ""
    out.append(f'<path d="{d}" fill="none" stroke="{LINE}" stroke-width="1.6"{da} stroke-linejoin="round" '
               f'marker-end="url(#ah)"/>')


def panel(x, y, w, h, title, where):
    rect(x, y, w, h, "#fafbfc", "#c9d0d9", rx=10, sw=1.2)
    text(x + 20, y + 25, title, 17, bold=True)
    text(x + 20 + width(title, 17, bold=True) + 16, y + 26, where, 13, color=MUTED,
         maxw=w - 60 - width(title, 17, bold=True))


out.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">'
           '<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
           f'orient="auto"><path d="M0 0 L10 5 L0 10 z" fill="{LINE}"/></marker></defs>')
rect(0, 0, W, H, "#ffffff", "none", rx=0)

# ------------------------------------------------------------------ tiêu đề + chú giải
text(30, 34, "Luồng code BaselineAnomaly", 24, bold=True)
text(30, 62, "Số liệu theo train.sh hiện tại (exp 20: train VisA, test MVTec). B = batch size.", 14, color=MUTED)
lx = 960
for kind, name in (("step", "bước code"), ("train", "có tham số học"), ("frozen", "CLIP đóng băng"),
                   ("file", "file trên đĩa"), ("out", "đầu ra")):
    rect(lx, 36, 24, 16, *KIND[kind], rx=3)
    text(lx + 32, 45, name, 13)
    lx += 32 + width(name, 13) + 34

# ------------------------------------------------------------------ 1. toàn cảnh
panel(30, 86, 1740, 186, "1 · Toàn cảnh", "train.sh gọi train.py một lần, sau đó gọi test.py cho 6 dataset còn lại; test.sh chỉ chạy lại phần test")
nodes = [
    ("train.sh", ["cờ của thí nghiệm"], "step"),
    ("train.py", ["đọc cờ, mở file log", "--stage all"], "step"),
    ("train_prior()", ["Stage 1", "MLP a → centroid"], "train"),
    ("prior-visa-….pth", ["centroid mức ảnh", "và mức patch"], "file"),
    ("train()", ["Stage 2", "10 epoch, giữ bản tốt nhất"], "train"),
    ("20s-…_best.pth", ["tham số đã học", "+ centroid"], "file"),
    ("test.py", ["btad · dagm · dtd", "mpdd · ksdd2 · rsdd2"], "step"),
    ("csvs/ · logs/", ["7 chỉ số cho mỗi lớp", "và trung bình"], "file"),
]
bw, gap, x0, y0, bh = 183, 33.7, 50, 134, 80
for i, (t, ls, k) in enumerate(nodes):
    x = x0 + i * (bw + gap)
    node(x, y0, bw, bh, t, ls, k)
    if i:
        arrow((x - gap, y0 + bh / 2), (x, y0 + bh / 2))
px, tx = x0 + 3 * (bw + gap) + bw / 2, x0 + 6 * (bw + gap) + bw / 2
arrow((px, y0 + bh), (px, 242), (tx, 242), (tx, y0 + bh))
text((px + tx) / 2, 256, "test.py cũng cần --prior_ckpt để dựng model", 13, "middle", color=MUTED)

# ------------------------------------------------------------------ 2. stage 1
Y = 292
panel(30, Y, 1740, 286, "2 · Stage 1: train_prior()", "train.py, method/prior.py")
l1, l2, bh = Y + 54, Y + 152, 80
mid, full = (l1 + l2 + bh) / 2, l2 + bh - l1
node(50, l1, 200, full, "get_data('visa')", ["2162 ảnh, không augment", "chỉ đọc meta['test']"])
node(292, l1, 300, bh, "extract_features()", ["CLS của CLIP gốc", "(N, 768)"], "frozen")
node(292, l2, 300, bh, "extract_patch_features()", ["token tầng 6, 12, 18, 24, tối đa 32 patch/ảnh", "(N′, 4, 1024)"], "frozen")
node(634, l1, 184, full, "features/*.pt", ["cache, lần sau", "đọc lại từ đĩa"], "file")
node(860, l1, 300, bh, "fit_prior('image')", ["1 PriorMLP, 5 epoch", "Focal + SupCon"], "train")
node(860, l2, 300, bh, "fit_prior('patch-layer…')", ["4 PriorMLP, mỗi tầng một cái, 5 epoch", "Focal + SupCon"], "train")
node(1202, l1, 224, full, "compute_centroids()", ["gọi trong fit_prior():", "trung bình embedding", "của từng nhãn"])
node(1468, l1, 282, full, "prior-visa-….pth", ["centroid_normal (768)", "centroid_abnormal (768)", "patch_centroids (4, 2, 1024)"], "file")
for y in (l1 + bh / 2, l2 + bh / 2):
    for a, b in ((250, 292), (592, 634), (818, 860), (1160, 1202)):
        arrow((a, y), (b, y))
arrow((1426, mid), (1468, mid))
text(50, Y + 262, "MVTec cũng được trích đặc trưng ở bước này, nhưng chỉ để in AUROC ra log, không dùng để chọn epoch.",
     13, color=MUTED)

# ------------------------------------------------------------------ 3. stage 2
Y = 598
panel(30, Y, 1740, 232, "3 · Stage 2: train()", "train.py, method/trainer_two_stage.py, method/trainer.py")
t, bh = Y + 72, 98
c = t + bh / 2
node(50, t, 290, bh, "TwoStageTrainer(…)", ["dựng Baseline trên CLIP đóng băng", "nạp centroid từ prior-visa-….pth",
                                            "gắn StatePromptGenerator và 3 hook"], "train")
node(376, t, 240, bh, "get_data() × 2", ["train: VisA + PairAugment", "test: MVTec, không augment"])
rect(652, Y + 46, 1100, 170, "none", "#7d8a9a", rx=8, dash="6 5")
text(668, Y + 59, "for epoch in range(10)", 13, bold=True, mono=True, color=MUTED)
node(676, t + 4, 270, 90, "train_epoch()", ["mỗi batch: train_one_batch()", "forward (mục 4) → loss (mục 5)"], "train")
node(986, t + 4, 230, 90, "evaluation()", ["chạy hết MVTec", "(mục 6)"])
node(1256, t + 4, 210, 90, "f1_px > best_f1 ?", ["P-F1 trung bình", "trên các lớp MVTec"])
node(1540, t + 4, 190, 90, "20s-…_best.pth", ["model.save()", "+ write2csv()"], "file")
for a, b in ((340, 376), (616, 676), (946, 986), (1216, 1256), (1466, 1540)):
    arrow((a, c), (b, c))
text(1503, c - 12, "có", 13, "middle", color=MUTED)
arrow((1361, t + 94), (1361, Y + 198), (811, Y + 198), (811, t + 94))
text(1086, Y + 187, "epoch tiếp theo", 13, "middle", color=MUTED)

# ------------------------------------------------------------------ 4. forward
Y = 850
panel(30, Y, 1740, 546, "4 · Một lần forward: Baseline.forward() → extract_feat()", "method/adaclip.py, method/fushion.py")
XE, WE, XP, WP, XS, WS, XO, WO = 210, 260, 660, 390, 1190, 340, 1572, 178
r1, r2, r3, r4 = Y + 94, Y + 222, Y + 334, Y + 446
# đầu vào
node(50, r2, 118, 92, "image", ["(B, 3, 518, 518)"], "step")
# nhánh text có prompt
node(XE, r1, WE, 84, "visual(image)", ["ViT gốc, không prompt", "no_grad"], "frozen")
node(XP, r1, WP, 84, "text_encoder()", ["prompt cho câu normal: pᵢ − ½Δᵢ, câu abnormal: pᵢ + ½Δᵢ", "chèn vào block 8–12 của text CLIP"], "train")
node(XP + 20, Y + 40, 110, 30, "cls_name")
node(XP + 180, Y + 40, 190, 30, "prior_centroids", kind="file")
arrow((XP + 75, Y + 70), (XP + 75, r1))
arrow((XP + 275, Y + 70), (XP + 275, r1))
arrow((109, r2), (109, r1 + 42), (XE, r1 + 42))
arrow((XE + WE, r1 + 42), (XP, r1 + 42))
text((XE + WE + XP) / 2, r1 + 28, "frozen_cls", 13, "middle", maxw=180)
text((XE + WE + XP) / 2, r1 + 57, "(B, 768)", 13, "middle", color=MUTED)
# encode_image: hai đầu ra
rect(XE - 8, r2 - 26, WE + 16, r3 + 92 - r2 + 34, "#ffffff", "#7d8a9a")
text(XE + WE / 2, r2 - 12, "encode_image()", 13, "middle", True, True)
node(XE, r2 + 2, WE, 90, "nhánh có prompt", ["visual prompt ở block 20–24", "học được"], "train")
node(XE, r3, WE, 90, "nhánh không prompt", ["bản sao block 20–24", "no_grad, chặn gradient"], "frozen")
arrow((168, r2 + 46), (XE - 8, r2 + 46))
arrow((XE + WE + 8, r2 + 46), (XP, r2 + 46))
text((XE + WE + XP) / 2 + 2, r2 + 14, "image_features", 13, "middle")
text((XE + WE + XP) / 2 + 2, r2 + 31, "(B, 768)", 13, "middle", color=MUTED)
text((XE + WE + XP) / 2 + 2, r2 + 61, "patch_tokens", 13, "middle")
text((XE + WE + XP) / 2 + 2, r2 + 78, "4 × (B, 1370, 1024)", 13, "middle", color=MUTED)
arrow((XE + WE + 8, r3 + 45), (XP, r3 + 45))
text((XE + WE + XP) / 2 + 2, r3 + 31, "seg_tokens", 13, "middle")
text((XE + WE + XP) / 2 + 2, r3 + 60, "4 × (B, 1370, 1024)", 13, "middle", color=MUTED)
# mức ảnh
node(XP, r2 + 2, WP, 90, "proj_visual_tokens()", ["cls_token_layer → proj_cls (B, 768)",
                                                 "patch_token_layer → proj_patch 4 × (B, 1369, 768)"], "train")
node(XS, r2 + 2, WS, 90, "visual_text_similarity()", ["image_mapping(proj_cls + fuse(proj_patch))",
                                                     "100 · cos với text_features → softmax"], "train")
node(XO, r2 + 2, WO, 90, "anomaly_score", ["(B, 2)"], "out")
arrow((XP + WP, r2 + 47), (XS, r2 + 47))
arrow((XS + WS, r2 + 47), (XO, r2 + 47))
arrow((XP + WP, r1 + 42), (XS + WS / 2, r1 + 42), (XS + WS / 2, r2 + 2))
text(XP + WP + 18, r1 + 28, "text_features (B, 768, 2)", 13)
# mức pixel
node(XP, r3, WP, 90, "seg_patch_token_layer", ["SegPatchProjector: linear + MLP + conv 3×3", "mỗi tầng một bộ riêng"], "train")
node(XS, r3, WS, 90, "patch_text_maps()", ["100 · cos với seg_text", "nội suy lên 518 × 518 → softmax"])
node(XO, r3, WO, 90, "seg_maps", ["4 × (B, 2, 518, 518)"], "out")
arrow((XP + WP, r3 + 45), (XS, r3 + 45))
arrow((XS + WS, r3 + 45), (XO, r3 + 45))
text((XP + WP + XS) / 2, r3 + 31, "seg_patch", 13, "middle")
text((XP + WP + XS) / 2, r3 + 60, "4 × (B, 1369, 768)", 13, "middle", color=MUTED)
# text gốc
node(XE + 75, r4 + 14, 110, 30, "cls_name")
node(XP, r4, WP, 58, "frozen_text_encoder()", ["text CLIP gốc, cache theo tên lớp"], "frozen")
arrow((XE + 185, r4 + 29), (XP, r4 + 29))
arrow((XP + WP, r4 + 29), (XS + WS / 2, r4 + 29), (XS + WS / 2, r3 + 90))
text(XP + WP + 18, r4 + 15, "seg_text (B, 768, 2)", 13)
text(50, Y + 528, "pᵢ = bᵢ(frozen_cls),  Δᵢ = bᵢ(centroid abnormal) − bᵢ(centroid normal), với bᵢ là MLP sinh prompt cho từng block. "
     "Forward còn trả về aux_maps, nhưng loss không dùng.", 13, color=MUTED, maxw=1700)

# ------------------------------------------------------------------ 5. loss
Y = 1416
panel(30, Y, 860, 456, "5 · Khi train: train_one_batch()", "aggregation=False; method/trainer_two_stage.py, loss.py")
cols = (50, 200, 812)
hy = Y + 62
text(cols[0], hy, "Tên trong log", 13, bold=True, color=MUTED)
text(cols[1], hy, "Cách tính", 13, bold=True, color=MUTED)
text(870, hy, "Trọng số", 13, "end", bold=True, color=MUTED)
rows = [
    ("cls_loss", "Focal(anomaly_score, nhãn ảnh)", "1"),
    ("seg_loss", "tổng 4 tầng: Focal + Dice abnormal + Dice normal, trên seg_maps", "1"),
    ("centroid_loss", "kéo bᵢ(frozen_cls) về bᵢ(centroid cùng nhãn), đẩy khỏi nhãn kia", "1"),
    ("patch_loss", "kéo từng patch của nhánh seg về centroid patch cùng nhãn", "1"),
    ("text_reg", "1 − cos(text_features, seg_text)", "1"),
    ("rep_loss", "Focal(đầu ra của visual prompt ở block 24 so với text_features)", "0.43"),
    ("image_reg", "1 − cos(image_features, frozen_cls)", "0 (tắt)"),
]
for i, (a, b, wgt) in enumerate(rows):
    y = hy + 32 + i * 34
    out.append(f'<path d="M 50 {y-17} H 870" stroke="#dde2e8" stroke-width="1"/>')
    col = MUTED if wgt.startswith("0 ") else INK
    text(cols[0], y, a, 13, bold=True, mono=True, color=col, maxw=145)
    text(cols[1], y, b, 13, color=col, maxw=590)
    text(870, y, wgt, 13, "end", color=col)
yb = Y + 356
for i, (t_, ls, k) in enumerate([("loss", ["tổng có trọng số"], "step"), ("zero_grad()", ["backward()"], "step"),
                                 ("optimizer.step()", ["AdamW, lr 1e-4, chỉ các tham số học"], "train")]):
    x, w = ((50, 200), (292, 200), (534, 336))[i]
    node(x, yb, w, 64, t_, ls, k)
    if i:
        arrow((x - 42, yb + 32), (x, yb + 32))

# ------------------------------------------------------------------ 6. test
panel(910, Y, 860, 456, "6 · Khi test: evaluation()", "aggregation=True; method/trainer.py, tools/metrics.py")
xs, w = [930, 1141, 1352, 1563], 187
m1, m2, bh = Y + 98, Y + 236, 98
text(930, Y + 78, "Mức pixel", 13, bold=True, color=MUTED)
text(930, Y + 216, "Mức ảnh", 13, bold=True, color=MUTED)
node(xs[0], m1, w, bh, "seg_maps", ["gộp trung bình 4 tầng", "→ (B, 518, 518)"])
node(xs[1], m1, w, bh, "_blend_prototype_map()", ["hook: 0.5 · map text", "+ 0.5 · map theo", "centroid patch"])
node(xs[2], m1, w, bh, "gaussian_filter()", ["sigma = 4"])
node(xs[3], m1, w, m2 + bh - m1, "calculate_metric()", ["tính riêng từng lớp", "", "calculate_average_metric()", "lấy trung bình các lớp"])
node(xs[0], m2, w, bh, "anomaly_score", ["lấy cột abnormal [:, 1]", "→ (B)"])
node(xs[1], m2, xs[2] + w - xs[1], bh, "fuse_score()", ["0.5 · anomaly_score", "+ 0.5 · trung bình 2% pixel cao nhất của map"])
for a, b in ((0, 1), (1, 2), (2, 3)):
    arrow((xs[a] + w, m1 + bh / 2), (xs[b], m1 + bh / 2))
arrow((xs[0] + w, m2 + bh / 2), (xs[1], m2 + bh / 2))
arrow((xs[2] + w, m2 + bh / 2), (xs[3], m2 + bh / 2))
arrow((xs[2] + w / 2, m1 + bh), (xs[2] + w / 2, m2))
node(930, Y + 372, 820, 56, "metric_dict", ["P-AUROC, P-F1, P-AP, P-AUPRO (từ map)  ·  I-AUROC, I-F1, I-AP (từ điểm ảnh)"], "out")
arrow((xs[3] + w / 2, m2 + bh), (xs[3] + w / 2, Y + 372))

out.append("</svg>")
if problems:
    sys.exit("Chữ tràn khối:\n" + "\n".join(problems))
path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "code_flow.svg")
with open(path, "w", encoding="utf-8") as f:
    f.write("\n".join(out))
print("Saved", path)
