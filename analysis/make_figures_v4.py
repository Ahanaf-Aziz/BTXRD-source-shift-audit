"""Figures 1 to 5 of the paper, computed from the saved outputs.

    python make_figures_v4.py <out_dir> <example_cache_jpg> <example_annotation_json> <fig_dir>

Writes fig1_design, fig2_leakage, fig3_probe, fig4_shift and fig5_uncertainty as PNG (1200 dpi) and PDF. The example
image in Fig. 3a is IMG000232 (center 1, CC BY 4.0), read from the image cache with its annotation file. Every source
has its own colour and marker shape, so no information is carried by colour alone.
"""
import glob
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from sklearn.metrics import roc_auc_score, roc_curve

OUT, EX_IMG, EX_JSON, FIG = map(Path, sys.argv[1:5])
FIG.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID, BOXFILL, BOXEDGE = "#0b0b0b", "#52514e", "#e6e5e0", "#f4f4f1", "#9a9993"
SRC = {1: ("Center 1, home", AQUA, "o"), 2: ("Center 2, Radiopaedia", BLUE, "s"), 3: ("Center 3, MedPix", ORANGE, "^")}
W = 4.80                                  # LNCS text width in inches (12.2 cm)

plt.rcParams.update({
    "font.family": "Liberation Sans", "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.edgecolor": "#8a8984", "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK,
    "text.color": INK, "pdf.fonttype": 42, "savefig.dpi": 1200, "lines.linewidth": 1.4,
})


def style(ax, grid="x"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=1200)
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)


P = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(OUT / "preds" / "*.csv")))], ignore_index=True)
meta = pd.read_csv(OUT / "meta.csv")
splits = pd.read_csv(OUT / "splits.csv")
D = meta.merge(splits, on="image_id")
T1 = pd.read_csv(OUT / "results" / "table1_leakage.csv")
T2 = pd.read_csv(OUT / "results" / "table2_source_shift.csv")
probe = pd.read_csv(OUT / "probe_results.csv")
numbers = {}

# Fig. 1: study design
fig, ax = plt.subplots(figsize=(W, 2.40))
ax.set_xlim(0, 100)
ax.set_ylim(-0.3, 45.6)
ax.axis("off")


def box(x, y, w, h, title, body, edge=BOXEDGE, fill=BOXFILL):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.0", linewidth=0.7,
                                edgecolor=edge, facecolor=fill))
    ax.text(x + 1.2, y + h - 1.0, title, ha="left", va="top", fontsize=6.5, fontweight="bold", color=INK)
    ax.text(x + 1.2, y + h - 3.6, body, ha="left", va="top", fontsize=6.0, color=INK, linespacing=1.12)


def arrow(x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.7, shrinkA=0, shrinkB=0, mutation_scale=6))


green, gfill = "#1a9e6f", "#eef7f2"
R1, R2, R3, R4, H = 34.8, 23.2, 11.6, 0.0, 10.6
box(0.3, 0.0, 19.5, 45.4, "BTXRD", "3,746 radiographs\nno patient IDs\n\nC1 3 hospitals: 2,938\nC2 Radiopaedia: 549\n"
    "C3 MedPix: 259\n\nTwo tasks\ntumor vs normal\n(3,746 images)\nmalignant vs benign\n(1,867 tumor images)\n\n"
    "40 training runs\n5 folds, 1 seed")
box(22.5, R1, 26.0, H, "Relatives and duplicates", "1,128 groups (source, age, sex,\ndiagnosis, subtype, region)\n"
    "MD5, r \u2265 0.98 and hash checks")
box(51.5, R1, 22.0, H, "Random vs grouped", "5-fold, all sources\nResNet18, 2 tasks\n20 runs")
box(22.5, R2, 51.0, H, "Source probe (no tumor labels)", "logistic regression on 6 file features or on frozen\n"
    "ResNet18 features of 7 image versions (full, lesion\nhidden, border, 32\u00d732; 3 of them without padding)")
box(22.5, R4, 51.0, R3 + H, "Center 1 only (home source)", "grouped 5-fold inside C1; C2 and C3 (808 images)\n"
    "are never trained on and join every test fold\nResNet18 and DenseNet121, 2 tasks, 20 runs\n\n"
    "each test image: one ordinary pass and\n30 Monte Carlo dropout passes")
box(76.5, R1, 23.2, H, "RQ1 Leakage", "relatives, duplicates,\nAUC gain (random split)", edge=green, fill=gfill)
box(76.5, R2, 23.2, H, "RQ2 Source signature", "source from non-tumor\ncues, balanced accuracy", edge=green, fill=gfill)
box(76.5, R3, 23.2, H, "RQ3 Home vs unseen", "AUC; specificity at the\ncut-off fixed at home", edge=green, fill=gfill)
box(76.5, R4, 23.2, H, "RQ4 Uncertainty", "shift and error detection,\nMC dropout vs one pass", edge=green, fill=gfill)
arrow(19.8, R1 + H / 2, 22.5, R1 + H / 2)
arrow(48.5, R1 + H / 2, 51.5, R1 + H / 2)
arrow(73.5, R1 + H / 2, 76.5, R1 + H / 2)
arrow(19.8, R2 + H / 2, 22.5, R2 + H / 2)
arrow(73.5, R2 + H / 2, 76.5, R2 + H / 2)
arrow(19.8, R3, 22.5, R3)
arrow(73.5, R3 + H / 2, 76.5, R3 + H / 2)
arrow(73.5, R4 + H / 2, 76.5, R4 + H / 2)
fig.subplots_adjust(left=0.003, right=0.997, top=0.995, bottom=0.005)
save(fig, "fig1_design")

# Fig. 2: leakage


def share(test_mask, col="group_coarse", sel=None):
    tr = set(D.loc[~test_mask, col])
    m = test_mask if sel is None else test_mask & sel
    return float(D.loc[m, col].isin(tr).mean())


rnd = {}
for name, sel in (("all", None), ("normal", D.cls3.values == 0), ("benign", D.cls3.values == 1),
                  ("malignant", D.cls3.values == 2)):
    rnd[name] = float(np.mean([share(D.random_fold.values == k, sel=sel) for k in range(5)]))
val = (D.official == "val").values
off_all = share(val)
off_tumor = share(val, sel=D.tumor.values == 1)
grp = float(np.mean([share(D.grouped_fold.values == k) for k in range(5)]))
numbers["leakage_share"] = dict(random=rnd, official_all=off_all, official_tumor=off_tumor, grouped=grp)

fig = plt.figure(figsize=(W, 1.8))
a1 = fig.add_axes([0.235, 0.265, 0.215, 0.625])
a2 = fig.add_axes([0.655, 0.265, 0.335, 0.625])
labels = ["Random 5-fold, all images", "normal", "benign", "malignant", "Authors' 80:20 split, all",
          "Authors' split, tumor", "Grouped 5-fold, all images"]
vals = [rnd["all"], rnd["normal"], rnd["benign"], rnd["malignant"], off_all, off_tumor, grp]
y = np.arange(len(vals))[::-1]
a1.barh(y, np.array(vals) * 100, height=0.62, color=BLUE, edgecolor="white", linewidth=0.8)
for yi, v in zip(y, vals):
    a1.text(v * 100 + 2, yi, f"{100 * v:.1f}", va="center", fontsize=6.2, color=INK)
a1.set_yticks(y)
a1.set_yticklabels(labels)
for t, lab in zip(a1.get_yticklabels(), labels):
    if lab in ("normal", "benign", "malignant"):
        t.set_fontstyle("italic")
a1.set_xlim(0, 115)
a1.set_xticks([0, 25, 50, 75, 100])
a1.set_xlabel("Test images with a pseudo-patient\nrelative on the training side (%)")
a1.set_title("(a) Likely relatives across the split", loc="right")
style(a1)
a1.tick_params(axis="y", length=0)

rows = []
for task in ("tumor", "malig"):
    for c in ("all", 1, 2, 3):
        r = T1[(T1.task == task) & (T1.note.isna() if c == "all" else T1.note == f"center {c} only")].iloc[0]
        lab = "all sources" if c == "all" else f"C{c} only"
        if task == "tumor" and c == 3:
            lab += " (27 normal)"
        rows.append((task, lab, r.inflation, r.inflation_lo, r.inflation_hi))
pos = [8.6, 7.6, 6.6, 5.6, 3.4, 2.4, 1.4, 0.4]
for yi, (task, lab, v, lo, hi) in zip(pos, rows):
    col, mk = (BLUE, "o") if task == "tumor" else (ORANGE, "s")
    a2.plot([lo, hi], [yi, yi], color=col, lw=1.0, solid_capstyle="butt")
    a2.plot(v, yi, mk, color=col, ms=4.0, mec="white", mew=0.6)
    a2.text(0.262, yi, f"{v:+.3f}", va="center", ha="right", fontsize=6.0, color=INK)
a2.text(-0.02, 9.6, "Tumor vs normal", fontsize=6.4, fontweight="bold", ha="right", va="center", transform=a2.get_yaxis_transform())
a2.text(-0.02, 4.4, "Malignant vs benign", fontsize=6.4, fontweight="bold", ha="right", va="center", transform=a2.get_yaxis_transform())
a2.axvline(0, color=MUTED, lw=0.7)
a2.set_yticks(pos)
a2.set_yticklabels([r[1] for r in rows])
a2.set_ylim(-0.2, 10.1)
a2.set_xlim(-0.075, 0.265)
a2.set_xticks([-0.05, 0, 0.05, 0.10, 0.15])
a2.set_xticklabels(["\u22120.05", "0", "0.05", "0.10", "0.15"])
a2.set_xlabel("AUC, random minus grouped split\n(ResNet18, 95% interval)")
a2.set_title("(b) AUC gain from the random split", loc="right")
style(a2)
a2.tick_params(axis="y", length=0)
save(fig, "fig2_leakage")

# Fig. 3: source probe
# example strip (center 1 image, CC BY 4.0 via BTXRD)
sz = pd.read_csv(OUT / "sizes.csv").set_index("image_id")
iid = EX_IMG.stem + ".jpeg"
r = sz.loc[iid]
img = Image.open(EX_IMG).convert("L")
fill = int(np.asarray(img).mean())
shapes = json.loads(EX_JSON.read_text())["shapes"]
boxes = []
for s in shapes:
    pts = np.asarray(s["points"], float)
    boxes.append((pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()))
cb = [(x0 * r.scale + r.pad_x, y0 * r.scale + r.pad_y, x1 * r.scale + r.pad_x, y1 * r.scale + r.pad_y)
      for x0, y0, x1, y1 in boxes]


def nopad(im):
    w, h = round(r.width * r.scale), round(r.height * r.scale)
    return im.crop((r.pad_x, r.pad_y, r.pad_x + w, r.pad_y + h)).resize(im.size, Image.BILINEAR)


def border(im):
    im = im.copy()
    w, h = im.size
    m = int(0.15 * w)
    f = int(np.asarray(im).mean())
    ImageDraw.Draw(im).rectangle([m, m, w - m, h - m], fill=f)
    return im


def nolesion(im):
    im = im.copy()
    d = ImageDraw.Draw(im)
    for x0, y0, x1, y1 in cb:
        gx, gy = 0.1 * (x1 - x0), 0.1 * (y1 - y0)
        d.rectangle([x0 - gx, y0 - gy, x1 + gx, y1 + gy], fill=fill)
    return im


strip = [("Full image", img), ("Lesion hidden", nolesion(img)), ("Border only", border(img)),
         ("32×32 thumbnail", img.resize((32, 32), Image.BILINEAR).resize(img.size, Image.NEAREST)),
         ("Full, no padding", nopad(img))]

fig = plt.figure(figsize=(W, 2.75))
side = 0.66 / 2.75                                     # image height as a fraction of the figure
iw = side * 3.0 / W                                   # same size in width units
x0 = 0.5 - (5 * iw + 4 * 0.012) / 2
for k, (t, im) in enumerate(strip):
    ax = fig.add_axes([x0 + k * (iw + 0.012), 0.695, iw, side])
    ax.imshow(np.asarray(im), cmap="gray", vmin=0, vmax=255)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(t, fontsize=6.4, pad=2)
fig.text(0.035, 0.82, "(a)", fontsize=7.5, va="center")

conds = [("shape", "File-level numbers*"), ("full", "Full image"), ("full_nopad", "Full, no padding"),
         ("nolesion", "Lesion hidden"), ("border", "Border only"), ("border_nopad", "Border, no padding"),
         ("thumb", "32\u00d732 thumbnail"), ("thumb_nopad", "Thumbnail, no padding")]
subsets = [("normal images only, center 1 vs 2", "(b) Normal images: C1 vs C2 (n = 1,852)", 0.5),
           ("tumor images only, 3 sources", "(c) Tumor images: C1, C2, C3 (n = 1,867)", 1 / 3)]
for k, (sub, title, chance) in enumerate(subsets):
    ax = fig.add_axes([0.235 + k * 0.385, 0.19, 0.365, 0.42])
    yy = np.arange(len(conds))[::-1]
    for yi, (c, lab) in zip(yy, conds):
        q = probe[(probe.condition == c) & (probe.subset == sub)]
        if c == "nolesion" and k == 0:
            ax.text(chance + 0.015, yi, "n/a (no lesion box)", va="center", fontsize=6.0, color=MUTED)
            continue
        q = q.iloc[0]
        ax.plot([q.balanced_acc_lo, q.balanced_acc_hi], [yi, yi], color=BLUE, lw=1.0)
        ax.plot(q.balanced_acc, yi, "o", color=BLUE, ms=3.8, mec="white", mew=0.6)
        ax.plot(q.shuffled_balanced_acc, yi, "x", color=MUTED, ms=3.0, mew=0.7)
        ax.text(q.balanced_acc_hi + 0.012, yi, f"{q.balanced_acc:.3f}", va="center", fontsize=6.0, color=INK)
    ax.axvline(chance, color=MUTED, lw=0.7, ls=(0, (2, 2)))
    ax.set_xlim(0.25, 1.0)
    ax.set_ylim(-0.6, len(conds) - 0.4)
    ax.set_yticks(yy)
    ax.set_yticklabels([lab for _, lab in conds] if k == 0 else [])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Balanced accuracy of the source probe", labelpad=1.5)
    ax.set_title(title, loc="left", fontsize=7)
    style(ax)
h = [plt.Line2D([], [], marker="o", color=BLUE, ms=3.8, lw=1.0, mec="white"),
     plt.Line2D([], [], marker="x", color=MUTED, ms=3.0, lw=0, mew=0.7),
     plt.Line2D([], [], color=MUTED, lw=0.7, ls=(0, (2, 2)))]
fig.legend(h, ["probe (95% interval)", "shuffled labels (mean of 10)", "chance"],
           loc="lower center", bbox_to_anchor=(0.6, -0.025), ncol=3, frameon=False, handlelength=1.6,
           columnspacing=1.2)
save(fig, "fig3_probe")

# Fig. 4: source shift
C1R = P[P.regime == "c1"]
SPEC_CI = json.loads((OUT / "posthoc_checks.json").read_text())["specificity_intervals"]
fig = plt.figure(figsize=(W, 2.1))
gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.05, 0.95], wspace=0.12)
ax = fig.add_subplot(gs[0])
A = C1R[(C1R.task == "tumor") & (C1R.arch == "densenet121")]
IN = A[A.role == "in_source"]
thr = np.quantile(IN.p_det[IN.y == 1], 0.10)
grid_f = np.linspace(0, 1, 201)
op = {}
for c in (1, 2, 3):
    tprs, pts = [], []
    for f, F in A.groupby("fold"):
        G = F[(F.center == c) & ((F.role == "in_source") if c == 1 else (F.role == "out_of_source"))]
        fpr, tpr, _ = roc_curve(G.y, G.p_det)
        tprs.append(np.interp(grid_f, fpr, tpr))
        pts.append(((G.p_det[G.y == 0] >= thr).mean(), (G.p_det[G.y == 1] >= thr).mean()))
    lab, col, mk = SRC[c]
    aucs = [roc_auc_score(G2.y, G2.p_det) for _, G2 in
            A[(A.center == c) & ((A.role == "in_source") if c == 1 else (A.role == "out_of_source"))].groupby("fold")]
    ax.plot(grid_f, np.mean(tprs, 0), color=col, lw=1.3, ls={1: "-", 2: "--", 3: ":"}[c],
            label=f"C{c}{' home' if c == 1 else ''}, AUC {np.mean(aucs):.3f}")
    fx, ty = np.mean(pts, 0)
    op[c] = (fx, ty)
    ax.plot(fx, ty, mk, color=col, ms=5, mec="white", mew=0.7, zorder=5)
ax.plot([0, 1], [0, 1], color=GRID, lw=0.7)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1.02)
ax.set_aspect("equal")
ax.set_xlabel("False positive rate")
ax.set_ylabel("True positive rate")
ax.set_title("(a) ROC, tumor vs normal,\nDenseNet121", loc="left")
ax.legend(loc="lower right", frameon=False, handlelength=1.2, borderaxespad=0.1, fontsize=6.0)
style(ax, grid=None)
numbers["roc_operating_points_densenet_tumor"] = {int(k): [float(v[0]), float(v[1])] for k, v in op.items()}

combos = [("tumor", "resnet18", "Tumor vs normal\nResNet18"), ("tumor", "densenet121", "Tumor vs normal\nDenseNet121"),
          ("malig", "resnet18", "Malignant vs benign\nResNet18"), ("malig", "densenet121", "Malignant vs benign\nDenseNet121")]
axb = fig.add_subplot(gs[1])
axc = fig.add_subplot(gs[2], sharey=axb)
base = np.arange(len(combos))[::-1] * 1.0
off = {1: 0.25, 2: 0.0, 3: -0.25}
for b, (task, arch, lab) in zip(base, combos):
    R = T2[(T2.task == task) & (T2.arch == arch)]
    home = R[R.test_set.str.startswith("center 1")].iloc[0]
    for c in (1, 2, 3):
        name, col, mk = SRC[c]
        if c == 1:
            v, lo, hi, sp = home.auc, home.auc_lo, home.auc_hi, home.specificity_at_home_threshold
        else:
            q = R[R.test_set.str.startswith(f"center {c} ")].iloc[0]
            v, lo, hi, sp = q.auc_single_model_mean, q.auc_single_model_lo, q.auc_single_model_hi, \
                q.specificity_at_home_threshold
        axb.plot([lo, hi], [b + off[c]] * 2, color=col, lw=1.0)
        axb.plot(v, b + off[c], mk, color=col, ms=4.0, mec="white", mew=0.6, label=name if b == base[0] else None)
        si = SPEC_CI[f"{task}_{arch}"][{1: "home", 2: "C2", 3: "C3"}[c]]
        assert abs(si["specificity"] - sp) < 1e-4, (task, arch, c, si, sp)
        axc.plot([si["lo"], si["hi"]], [b + off[c]] * 2, color=col, lw=1.0)
        axc.plot(sp, b + off[c], mk, color=col, ms=4.0, mec="white", mew=0.6)
        numbers.setdefault("specificity_intervals_fig4c", {})[f"{task}_{arch}_C{c}"] = [si["lo"], si["hi"]]
axb.axvline(0.5, color=MUTED, lw=0.7, ls=(0, (2, 2)))
axb.set_xlim(0.42, 1.0)
axb.set_xticks([0.5, 0.7, 0.9])
axb.set_yticks(base)
axb.set_yticklabels([c[2] for c in combos], fontsize=6.0)
axb.tick_params(axis="y", length=0)
axb.set_xlabel("AUC (95% interval)")
axb.set_title("(b) AUC at home and on\nunseen sources", loc="left")
style(axb)
axc.set_xlim(0, 0.9)
axc.set_xticks([0, 0.4, 0.8])
axc.tick_params(axis="y", length=0, labelleft=False)
axc.set_xlabel("Specificity (95% interval)")
axc.set_title("(c) Specificity at the\nhome cut-off", loc="left")
style(axc)
h, l = axb.get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.62, 0.0), handletextpad=0.3,
           columnspacing=1.2)
fig.subplots_adjust(left=0.08, right=0.99, top=0.86, bottom=0.27)
pa, pb, pc = ax.get_position(), axb.get_position(), axc.get_position()
ax.set_position([0.075, pb.y0, 0.24, pb.height])
axb.set_position([0.52, pb.y0, 0.245, pb.height])
axc.set_position([0.78, pb.y0, 0.205, pb.height])
save(fig, "fig4_shift")

# Fig. 5: uncertainty
fig = plt.figure(figsize=(W, 1.85))
edges = np.linspace(0, np.log(2), 11)
ent = {}
LS = {1: "-", 2: (0, (3, 1.5)), 3: (0, (1, 1))}
axes = [fig.add_axes([0.085, 0.31, 0.235, 0.57]), fig.add_axes([0.355, 0.31, 0.235, 0.57])]
for k, (task, title) in enumerate((("tumor", "(a) Tumor vs normal"), ("malig", "(b) Malignant vs benign"))):
    ax = axes[k]
    A = C1R[(C1R.task == task) & (C1R.arch == "densenet121")]
    ent[task] = {}
    for c in (1, 2, 3):
        v = A[A.center == c].unc_mc.values
        name, col, mk = SRC[c]
        hist, _ = np.histogram(v, bins=edges)
        hist = hist / hist.sum()
        ax.step(np.r_[edges[:-1], edges[-1]], np.r_[hist, hist[-1]], where="post", color=col, lw=1.1, ls=LS[c],
                label=name if k == 0 else None)
        ent[task][c] = float(v.mean())
    ax.set_xlim(0, np.log(2))
    ax.set_ylim(0, 0.42)
    ax.set_xticks([0, 0.2, 0.4, 0.6])
    ax.set_xlabel("MC dropout entropy")
    if k == 0:
        ax.set_ylabel("Share of images")
    else:
        ax.tick_params(labelleft=False)
    ax.set_title(title, loc="left")
    style(ax, grid="y")
numbers["mean_entropy_densenet"] = ent
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.35, -0.01), ncol=3, frameon=False, handlelength=2.0,
           columnspacing=1.0, fontsize=6.0)

ax = fig.add_axes([0.69, 0.31, 0.175, 0.57])
cov_grid = np.linspace(0.1, 1.0, 91)
rc, ends = {}, []
for task, ls in (("tumor", "-"), ("malig", (0, (3, 1.5)))):
    A = C1R[(C1R.task == task) & (C1R.arch == "densenet121")]
    for role, col in (("in_source", AQUA), ("out_of_source", MUTED)):
        curves = []
        for f, F in A.groupby("fold"):
            G = F[F.role == role]
            err = ((G.p_mc.values >= 0.5).astype(int) != G.y.values).astype(float)
            o = np.argsort(G.unc_mc.values, kind="stable")
            risk = np.cumsum(err[o]) / np.arange(1, len(o) + 1)
            cov = np.arange(1, len(o) + 1) / len(o)
            curves.append(np.interp(cov_grid, cov, risk))
        m = np.mean(curves, 0)
        rc[f"{task}_{role}"] = float(np.interp(0.2, cov_grid, m))
        ax.plot(cov_grid, m, color=col, ls=ls, lw=1.2)
        ends.append([m[-1], f"{'Tumor' if task == 'tumor' else 'Malig.'}, {'home' if role == 'in_source' else 'unseen'}", col])
ends.sort(key=lambda e: e[0])
ypos = [e[0] for e in ends]
for i in range(1, len(ypos)):
    ypos[i] = max(ypos[i], ypos[i - 1] + 0.036)
for (yv, lab, col), yp in zip(ends, ypos):
    ax.text(1.03, yp, lab, fontsize=6.0, color=INK, va="center", transform=ax.get_yaxis_transform() if False else ax.transData,
            clip_on=False)
ax.axvline(0.2, color=MUTED, lw=0.6, ls=(0, (1, 1.5)))
ax.set_xlim(0.1, 1.0)
ax.set_ylim(0, 0.32)
ax.set_xticks([0.2, 0.6, 1.0])
ax.set_xlabel("Coverage")
ax.set_ylabel("Error rate")
ax.set_title("(c) Risk\u2013coverage", loc="left")
style(ax, grid="y")
fig.text(0.69, 0.035, "solid: tumor; dashed: malignant", fontsize=6.0, color=MUTED)
numbers["risk_at_20pct_densenet_mc"] = rc
save(fig, "fig5_uncertainty")

(FIG / "figure_numbers.json").write_text(json.dumps(numbers, indent=1))
print(json.dumps(numbers, indent=1))
