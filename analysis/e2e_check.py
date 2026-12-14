"""End-to-end recomputation of the paper's claims from the per-image files only (preds, splits, meta, probe_preds,
duplicates); no summary table is read. Prints each claim, the recomputed value, the value in the paper and PASS/FAIL.

    python e2e_check.py <out_dir>
"""
import glob, json, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as auc, balanced_accuracy_score as bacc

OUT = sys.argv[1]
m = pd.read_csv(f"{OUT}/meta.csv"); s = pd.read_csv(f"{OUT}/splits.csv"); d = m.merge(s, on="image_id")
P = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{OUT}/preds/*.csv"))], ignore_index=True)
res = []
def chk(name, val, paper, tol=0.0006):
    ok = all(abs(a - b) <= tol for a, b in zip(np.atleast_1d(val), np.atleast_1d(paper)))
    res.append(ok); print(f"{'PASS' if ok else 'FAIL'}  {name}: recomputed {np.round(val, 4).tolist()}  paper {paper}")

def ece(y, p, bins=15):
    conf, pred = np.maximum(p, 1 - p), (p >= 0.5).astype(int); e = np.linspace(0.5, 1, bins + 1); t = 0
    for lo, hi in zip(e[:-1], e[1:]):
        k = (conf > lo) & (conf <= hi) if lo > 0.5 else (conf >= lo) & (conf <= hi)
        if k.any(): t += k.mean() * abs((pred[k] == y[k]).mean() - conf[k].mean())
    return t

# RQ1
def overlap(col, mask_all=None):
    hit, cls = [], []
    for k in range(5):
        te = d[col] == k; g = set(d.loc[d[col] != k, "group_coarse"])
        hit += list(d.loc[te, "group_coarse"].isin(g)); cls += list(d.loc[te, "cls3"])
    hit, cls = np.array(hit), np.array(cls)
    return [100 * hit.mean()] + [100 * hit[cls == c].mean() for c in (0, 1, 2)]
hit3 = []
for k in range(5):
    tr3 = d[(d.random_fold != k) & (d.random_fold != (k + 1) % 5)]; hit3 += list(d[d.random_fold == k].group_coarse.isin(set(tr3.group_coarse)))
chk("RQ1 overlap, three training folds only (%)", 100 * np.mean(hit3), 82.2, 0.06)
chk("RQ1 overlap random (all/normal/benign/malig, %)", overlap("random_fold"), [88.0, 94.6, 83.0, 74.3], 0.06)
tr = d[d.official == "train"]; va = d[d.official == "val"]; g = set(tr.group_coarse)
h = va.group_coarse.isin(g)
chk("RQ1 authors' split overlap (all, tumor %)", [100 * h.mean(), 100 * h[va.tumor == 1].mean()], [86.6, 77.8], 0.06)
chk("RQ1 authors' split size", [len(tr), len(va)], [2995, 751], 0)
for task, a, b in (("tumor", 0.920, 0.902), ("malig", 0.908, 0.873)):
    R = P[(P.task == task) & (P.regime == "random")]; G = P[(P.task == task) & (P.regime == "grouped")]
    ar, ag = auc(R.y, R.p_det), auc(G.y, G.p_det)
    chk(f"RQ1 {task} AUC random/grouped", [ar, ag], [a, b])
R = P[(P.task == "tumor") & (P.regime == "random") & (P.center == 3)]; G = P[(P.task == "tumor") & (P.regime == "grouped") & (P.center == 3)]
chk("RQ1 C3 tumor random-split gain", auc(R.y, R.p_det) - auc(G.y, G.p_det), 0.094)
dup = pd.read_csv(f"{OUT}/duplicates.csv"); si = s.set_index("image_id")
cnt = lambda col: int(sum(si.loc[a, col] != si.loc[b, col] for a, b in zip(dup.image_a, dup.image_b)))
chk("RQ1 duplicate pairs / split by random, authors', grouped", [len(dup), cnt("random_fold"), cnt("official"), cnt("grouped_fold")], [21, 15, 7, 8], 0)
chk("RQ1 conflicting-label pairs", int((dup.label_a != dup.label_b).sum()), 2, 0)

# RQ2 (saved out-of-fold probe probabilities)
def pb(cond, sub):
    z = np.load(f"{OUT}/probe_preds/{cond}__{sub}.npz", allow_pickle=True)
    return bacc(z["y"], z["classes"][z["proba"].argmax(1)])
chk("RQ2 normal C1 vs C2: full/no padding/border/thumbnail/file features",
    [pb("full", "normal12"), pb("full_nopad", "normal12"), pb("border", "normal12"), pb("thumb", "normal12"), pb("shape", "normal12")],
    [0.855, 0.863, 0.781, 0.777, 0.865])
chk("RQ2 tumor 3 sources: full/lesion hidden/no padding", [pb("full", "tumor3"), pb("nolesion", "tumor3"), pb("full_nopad", "tumor3")], [0.712, 0.705, 0.744])
prev = m.groupby("center").tumor.mean(); sc = m.center.map(prev)
chk("RQ2 source-only tumor AUC / accuracy", [auc(m.tumor, sc), 100 * ((sc > 0.5).astype(int) == m.tumor).mean()], [0.571, 56.5], 0.06)

# RQ3
C1 = P[P.regime == "c1"]
drops_src, drops_23, spec_tab, sens_src, ens_gain, ens_spec, pm_spec = {}, {}, {}, [], [], [], {}
for task in ("tumor", "malig"):
    for arch in ("resnet18", "densenet121"):
        A = C1[(C1.task == task) & (C1.arch == arch)]
        H = A[A.role == "in_source"]; U = A[A.role == "out_of_source"]
        home = auc(H.y, H.p_det); thr = np.quantile(H.p_det[H.y == 1], 0.10)
        hs, hsp = (H.p_det[H.y == 1] >= thr).mean(), (H.p_det[H.y == 0] < thr).mean()
        key = (task, arch)
        for nm, cs in (("C2", [2]), ("C3", [3]), ("C23", [2, 3])):
            O = U[U.center.isin(cs)]
            single = np.mean([auc(f.y, f.p_det) for _, f in O.groupby("fold")])
            sp = np.mean([(f.p_det[f.y == 0] < thr).mean() for _, f in O.groupby("fold")])
            se = np.mean([(f.p_det[f.y == 1] >= thr).mean() for _, f in O.groupby("fold")])
            E = O.groupby("image_id").agg(y=("y", "first"), p=("p_det", "mean"))
            if nm == "C23":
                drops_23[key] = home - single; spec_tab[key] = (hsp, sp)
                ens_gain.append(auc(E.y, E.p) - single)
                pf = []
                for f, gq in O.groupby("fold"):
                    hh = H[H.fold == f]; th = np.quantile(hh.p_det[hh.y == 1], 0.10); pf.append((gq.p_det[gq.y == 0] < th).mean())
                pm_spec[key] = np.mean(pf)
            else:
                drops_src[(task, arch, nm)] = home - single
                if task == "tumor": sens_src.append(se)
                spec_tab[(task, arch, nm)] = sp
            if nm == "C23": ens_spec.append(((E.p[E.y == 0] < thr).mean()))
        spec_tab[(task, arch, "home_sens")] = hs
v = list(drops_src.values())
chk("RQ3 per-source drop min/max", [min(v), max(v)], [0.105, 0.314])
chk("RQ3 C2+C3 drop min/max", [min(drops_23.values()), max(drops_23.values())], [0.134, 0.205])
chk("RQ3 home sensitivity (all four models)", [spec_tab[(t, a, "home_sens")] for t in ("tumor", "malig") for a in ("resnet18", "densenet121")], [0.90] * 4, 0.006)
chk("RQ3 tumor specificity home -> C2+C3 (ResNet18, DenseNet121)",
    [spec_tab[("tumor", "resnet18")][0], spec_tab[("tumor", "densenet121")][0], spec_tab[("tumor", "resnet18")][1], spec_tab[("tumor", "densenet121")][1]],
    [0.566, 0.680, 0.177, 0.255])
chk("RQ3 min tumor sensitivity on C2/C3", min(sens_src), 0.887)
chk("RQ3 DenseNet121 FPR home/C2/C3", [1 - spec_tab[("tumor", "densenet121")][0], 1 - spec_tab[("tumor", "densenet121", "C2")], 1 - spec_tab[("tumor", "densenet121", "C3")]], [0.32, 0.73, 0.84], 0.006)
chk("RQ3 malignancy home specificity (ResNet18, DenseNet121)", [spec_tab[("malig", "resnet18")][0], spec_tab[("malig", "densenet121")][0]], [0.583, 0.797])
ms = {k: v for k, v in spec_tab.items() if len(k) == 3 and k[0] == "malig" and k[2] in ("C2", "C3")}
lo_k, hi_k = min(ms, key=ms.get), max(ms, key=ms.get)
chk(f"RQ3 malignancy unseen specificity range {lo_k[1:]}..{hi_k[1:]}", [ms[lo_k], ms[hi_k]], [0.340, 0.581])
print("      (paper names: ResNet18 C2 and DenseNet121 C3)", lo_k, hi_k)
chk("RQ3 per-model cut-off tumor spec C2+C3 (ResNet18, DenseNet121)", [pm_spec[("tumor", "resnet18")], pm_spec[("tumor", "densenet121")]], [0.185, 0.249])
chk("RQ3 five-model average AUC gain min/max", [min(ens_gain), max(ens_gain)], [0.021, 0.042])
chk("RQ3 five-model average specificity min/max (C2+C3)", [min(ens_spec), max(ens_spec)], [0.066, 0.472])
md = []; allpos = True
for task in ("tumor", "malig"):
    for arch in ("resnet18", "densenet121"):
        A = C1[(C1.task == task) & (C1.arch == arch)]
        dd = [auc(f[f.role == "in_source"].y, f[f.role == "in_source"].p_det) - auc(f[f.role == "out_of_source"].y, f[f.role == "out_of_source"].p_det) for _, f in A.groupby("fold")]
        md.append(np.mean(dd)); allpos &= all(x > 0 for x in dd)
chk("RQ3 matched drop min/max", [min(md), max(md)], [0.134, 0.222]); chk("RQ3 all 20 per-model drops positive", float(allpos), 1.0, 0)
Gr = P[(P.regime == "grouped") & (P.arch == "resnet18")]
chk("RQ3 grouped ResNet18 AUC tumor C2/C3, malig C2/C3",
    [auc(Gr[(Gr.task == t) & (Gr.center == c)].y, Gr[(Gr.task == t) & (Gr.center == c)].p_det) for t in ("tumor", "malig") for c in (2, 3)], [0.869, 0.755, 0.827, 0.700])
sizes = [len(d[(d.grouped_fold != k) & (d.grouped_fold != (k + 1) % 5)]) for k in range(5)]
c1s = [len(d[(d.center == 1) & (d.c1_fold != k) & (d.c1_fold != (k + 1) % 5)]) for k in range(5)]
web = [int(((d.grouped_fold != k) & (d.grouped_fold != (k + 1) % 5) & (d.center > 1)).sum()) for k in range(5)]
chk("RQ3 tumor-detection training sizes grouped min/max, c1 min/max", [min(sizes), max(sizes), min(c1s), max(c1s)], [2247, 2248, 1762, 1764], 0)
dt = d[d.tumor == 1]
msz = [len(dt[(dt.grouped_fold != k) & (dt.grouped_fold != (k + 1) % 5)]) for k in range(5)]
mc1 = [len(dt[(dt.center == 1) & (dt.c1_fold != k) & (dt.c1_fold != (k + 1) % 5)]) for k in range(5)]
chk("RQ3 malignancy training sizes grouped min/max, c1 min/max", [min(msz), max(msz), min(mc1), max(mc1)], [1120, 1121, 807, 807], 0)
ad = []
for arch in ("resnet18", "densenet121"):
    A = C1[(C1.task == "tumor") & (C1.arch == arch)].merge(m[["image_id", "age"]], on="image_id")
    H = A[A.role == "in_source"]; U = A[A.role == "out_of_source"]; thr = np.quantile(H.p_det[H.y == 1], 0.10)
    Ha, Ua = H[H.age >= 18], U[U.age >= 18]
    ad.append(((Ua.p_det[Ua.y == 0] < thr).groupby(Ua.fold[Ua.y == 0]).mean().mean(), (Ha.p_det[Ha.y == 0] < thr).mean()))
chk("RQ3 adults: unseen spec R/D, home spec R/D", [ad[0][0], ad[1][0], ad[0][1], ad[1][1]], [0.216, 0.321, 0.572, 0.696])

# RQ4 (single models, means over the five)
rows = {}
for task in ("tumor", "malig"):
    for arch in ("resnet18", "densenet121"):
        A = C1[(C1.task == task) & (C1.arch == arch)]
        r = {k: [] for k in ("shift", "shift_pos", "shift1", "mi", "acc_mc", "acc_1", "ece_u1", "ece_umc", "ece_hmc", "e20u", "e20h", "erru", "errh", "shareu", "shareh")}
        for f, F in A.groupby("fold"):
            H, U = F[F.role == "in_source"], F[F.role == "out_of_source"]
            lab = np.r_[np.zeros(len(H)), np.ones(len(U))]
            r["shift"].append(auc(lab, np.r_[H.unc_mc, U.unc_mc])); r["shift1"].append(auc(lab, np.r_[H.unc_det, U.unc_det]))
            r["mi"].append(auc(lab, np.r_[H.mi_mc, U.mi_mc]))
            Hp, Up = H[H.y == 1], U[U.y == 1]
            r["shift_pos"].append(auc(np.r_[np.zeros(len(Hp)), np.ones(len(Up))], np.r_[Hp.unc_mc, Up.unc_mc]))
            r["acc_mc"].append(((U.p_mc >= .5) == U.y).mean()); r["acc_1"].append(((U.p_det >= .5) == U.y).mean())
            r["ece_u1"].append(ece(U.y.values, U.p_det.values)); r["ece_umc"].append(ece(U.y.values, U.p_mc.values)); r["ece_hmc"].append(ece(H.y.values, H.p_mc.values))
            for X, a, b, c in ((U, "e20u", "erru", "shareu"), (H, "e20h", "errh", "shareh")):
                err = ((X.p_mc.values >= .5).astype(int) != X.y.values); k = int(round(0.2 * len(X)))
                top = np.argsort(X.unc_mc.values, kind="stable")[:k]
                r[a].append(100 * err[top].mean()); r[b].append(100 * err.mean()); r[c].append(err[top].sum() / err.sum())
        rows[(task, arch)] = {k: np.mean(v) for k, v in r.items()} | {"shareu_all": r["shareu"], "shareh_all": r["shareh"]}
V = lambda k: [rows[x][k] for x in rows]
chk("RQ4 MC shift-detection AUROC min/max", [min(V("shift")), max(V("shift"))], [0.582, 0.680])
tp = [rows[("tumor", a)]["shift_pos"] for a in ("resnet18", "densenet121")]
chk("RQ4 within tumor images (tumor task) min/max", [min(tp), max(tp)], [0.542, 0.573])
chk("RQ4 max |accuracy MC - one pass|", max(abs(a - b) for a, b in zip(V("acc_mc"), V("acc_1"))), 0.007, 0.0006)
g = [a - b for a, b in zip(V("shift"), V("shift1"))]
chk("RQ4 shift AUROC gain MC vs one pass min/max", [min(g), max(g)], [0.004, 0.009])
e = [a - b for a, b in zip(V("ece_u1"), V("ece_umc"))]
chk("RQ4 unseen ECE reduction min/max", [min(e), max(e)], [0.017, 0.033])
chk("RQ4 unseen MC ECE min/max, home MC ECE min/max", [min(V("ece_umc")), max(V("ece_umc")), min(V("ece_hmc")), max(V("ece_hmc"))], [0.133, 0.205, 0.073, 0.090])
chk("RQ4 MI shift AUROC min/max", [min(V("mi")), max(V("mi"))], [0.593, 0.679])
chk("RQ4 errors in most certain 20%: unseen min/max, home min/max", [min(V("e20u")), max(V("e20u")), min(V("e20h")), max(V("e20h"))], [7.5, 22.5, 1.9, 5.4], 0.06)
chk("RQ4 overall error unseen min/max, home min/max", [min(V("erru")), max(V("erru")), min(V("errh")), max(V("errh"))], [27.2, 36.3, 12.5, 19.0], 0.06)
n_sh = sum(u > h for x in rows for u, h in zip(rows[x]["shareu_all"], rows[x]["shareh_all"])); chk("RQ4 models whose most certain fifth holds a larger error share unseen", n_sh, 19, 0)
sh = all(u > h for x in rows for u, h in zip(rows[x]["shareu_all"], rows[x]["shareh_all"]))
shm = all(rows[x]["shareu"] > rows[x]["shareh"] for x in rows)
print(f"      share of errors in most certain fifth larger unseen than home: mean per network/task {shm}, every one of 20 models {sh}")
print("      ", {f"{t}/{a}": (round(rows[(t, a)]['shareu'], 3), round(rows[(t, a)]['shareh'], 3)) for t, a in rows})
chk("RQ4 accuracy MC: malig unseen R/D, ResNet18 tumor unseen", [rows[("malig", "resnet18")]["acc_mc"], rows[("malig", "densenet121")]["acc_mc"], rows[("tumor", "resnet18")]["acc_mc"]], [0.657, 0.728, 0.637])
U1 = C1[(C1.role == "out_of_source") & (C1.fold == 0)]
chk("RQ4 always-majority unseen: tumor, benign", [U1[U1.task == "tumor"].y.mean(), 1 - U1[U1.task == "malig"].y.mean()], [0.646, 0.795])
D = C1[(C1.arch == "densenet121")]
ent = []
for task in ("tumor", "malig"):
    X = D[D.task == task]
    ent += [X[X.role == "in_source"].unc_mc.mean(), X[(X.role == "out_of_source") & (X.center == 2)].unc_mc.mean(), X[(X.role == "out_of_source") & (X.center == 3)].unc_mc.mean()]
chk("RQ4 DenseNet121 mean MC entropy home/C2/C3 tumor, malig", ent, [0.244, 0.324, 0.297, 0.208, 0.346, 0.335])

# Seen-source control at home, out-of-sample cut-off, home accuracy and Fig. 4c intervals
Gr = P[(P.regime == "grouped") & (P.arch == "resnet18")]
gain = []
for t in ("tumor", "malig"):
    g1 = Gr[(Gr.task == t) & (Gr.center == 1)]
    c1h = C1[(C1.task == t) & (C1.arch == "resnet18") & (C1.role == "in_source")]
    assert set(g1.image_id) == set(c1h.image_id)                     # the same C1 images in both regimes
    gain.append(auc(g1.y, g1.p_det) - auc(c1h.y, c1h.p_det))
chk("RQ3 grouped minus c1 ResNet18 AUC on the same C1 images (tumor, malig)", gain, [0.033, 0.023])
sm = []
for t in ("tumor", "malig"):
    A = C1[(C1.task == t) & (C1.arch == "resnet18") & (C1.role == "out_of_source")]
    sm += [np.mean([auc(f.y, f.p_det) for _, f in A[A.center == c].groupby("fold")]) for c in (2, 3)]
chk("RQ3 c1 ResNet18 single-model mean AUC tumor C2/C3, malig C2/C3", sm, [0.712, 0.562, 0.687, 0.633])
oos = {}
for arch in ("resnet18", "densenet121"):
    A = C1[(C1.task == "tumor") & (C1.arch == arch)]
    hs, hp, up = [], [], []
    for k, F in A.groupby("fold"):
        oth = A[(A.role == "in_source") & (A.fold != k)]
        thr = np.quantile(oth.p_det[oth.y == 1], 0.10)
        own, un = F[F.role == "in_source"], F[F.role == "out_of_source"]
        hs.append((own.p_det[own.y == 1] >= thr).mean()); hp.append((own.p_det[own.y == 0] < thr).mean())
        up.append((un.p_det[un.y == 0] < thr).mean())
    oos[arch] = (np.mean(hs), np.mean(hp), np.mean(up))
chk("RQ3 out-of-sample cut-off, tumor: home sens R/D, home spec R/D, unseen spec R/D",
    [oos["resnet18"][0], oos["densenet121"][0], oos["resnet18"][1], oos["densenet121"][1], oos["resnet18"][2], oos["densenet121"][2]],
    [0.900, 0.902, 0.569, 0.682, 0.182, 0.266])
ha = []
for arch in ("resnet18", "densenet121"):
    A = C1[(C1.task == "malig") & (C1.arch == arch) & (C1.role == "in_source")]
    ha.append(np.mean([((F.p_mc >= .5) == F.y).mean() for _, F in A.groupby("fold")]))
Hm = C1[(C1.task == "malig") & (C1.arch == "resnet18") & (C1.role == "in_source")]
chk("RQ4 home accuracy MC, malignancy R/D, and always answering benign at home", ha + [1 - Hm.y.mean()], [0.839, 0.875, 0.825])
# Fig. 4c: specificity intervals recomputed by explicit duplication of resampled groups (same random draws as
# posthoc_checks.py), compared with the saved values that the figure plots
saved = json.load(open(f"{OUT}/posthoc_checks.json"))["specificity_intervals"]
rng = np.random.default_rng(2027); dev = 0.0; pts_ok = True
for task in ("tumor", "malig"):
    for arch in ("resnet18", "densenet121"):
        A = C1[(C1.task == task) & (C1.arch == arch)]
        H = A[A.role == "in_source"].reset_index(drop=True)
        gl = {1: sorted(H.group_coarse.unique())}
        U0 = A[(A.role == "out_of_source") & (A.fold == A.fold.min())]
        for c in (2, 3):
            gl[c] = sorted(U0[U0.center == c].group_coarse.unique())
        hidx = H.groupby("group_coarse").indices
        hidx = [hidx[g] for g in gl[1]]
        neg = {}
        for c in (2, 3):
            neg[c] = []
            for k, F in A[(A.role == "out_of_source") & (A.center == c)].groupby("fold"):
                Fn = F[F.y == 0].reset_index(drop=True); ix = Fn.groupby("group_coarse").indices
                neg[c].append(([ix.get(g, np.array([], int)) for g in gl[c]], Fn.p_det.values))
        def once(picks):
            r = np.concatenate([hidx[g] for g in picks[1]])
            y, p = H.y.values[r], H.p_det.values[r]
            thr = np.quantile(p[y == 1], 0.10)
            out = [(p[y == 0] < thr).mean()]
            for c in (2, 3):
                v = []
                for ix, pv in neg[c]:
                    rr = np.concatenate([ix[g] for g in picks[c]])
                    if len(rr):
                        v.append((pv[rr] < thr).mean())
                out.append(np.mean(v))
            return out
        est = once({c: np.arange(len(gl[c])) for c in (1, 2, 3)})
        B = np.array([once({c: rng.integers(0, len(gl[c]), len(gl[c])) for c in (1, 2, 3)}) for _ in range(2000)])
        lo, hi = np.percentile(B, 2.5, axis=0), np.percentile(B, 97.5, axis=0)
        for j, nm in enumerate(("home", "C2", "C3")):
            sv = saved[f"{task}_{arch}"][nm]
            dev = max(dev, abs(sv["lo"] - lo[j]), abs(sv["hi"] - hi[j]), abs(sv["specificity"] - est[j]))
chk("Fig. 4c specificity intervals: max |saved - recomputed| (12 points, 36 values)", dev, 0.0, 0.0001)
ens_ece, lower = [], []
for task in ("tumor", "malig"):
    for arch in ("resnet18", "densenet121"):
        A = C1[(C1.task == task) & (C1.arch == arch)]
        H = A[A.role == "in_source"]; U = A[A.role == "out_of_source"]; thr = np.quantile(H.p_det[H.y == 1], 0.10)
        E = U.groupby("image_id").agg(y=("y", "first"), p=("p_det", "mean"))
        ens_ece.append(ece(E.y.values, E.p.values))
        lower.append((E.p[E.y == 0] < thr).mean() < np.mean([(f.p_det[f.y == 0] < thr).mean() for _, f in U.groupby("fold")]))
chk("Limitations: five-model average unseen ECE min/max", [min(ens_ece), max(ens_ece)], [0.064, 0.139])
chk("RQ3: five-model average lowers C2+C3 specificity for all four models", float(all(lower)), 1.0, 0)
mi_err = []
for arch in ("resnet18", "densenet121"):
    A = C1[(C1.task == "tumor") & (C1.arch == arch) & (C1.role == "out_of_source")]
    dd = []
    for _, F in A.groupby("fold"):
        e_mc = ((F.p_mc >= .5).astype(int) != F.y).astype(int); e_1 = ((F.p_det >= .5).astype(int) != F.y).astype(int)
        dd.append(auc(e_mc, F.mi_mc) - auc(e_1, F.unc_det))
    mi_err.append(-np.mean(dd))
chk("RQ4 MI minus one pass, unseen error-detection AUROC, tumor (ResNet18, DenseNet121), as decreases", mi_err, [0.020, 0.021])
print(f"\n{sum(res)} of {len(res)} checks pass")
