"""Independent recomputation of the audit numbers from the raw files, written separately from the kit.

    python indep_check.py <out_dir> <dataset.xlsx> <train.xlsx> <val.xlsx>
"""
import sys, glob, hashlib, json, os, re
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

OUT, XLSX, TRX, VAX = sys.argv[1:5]
R = {}
def say(k, v):
    R[k] = v
    print(f"{k}: {v}")

# 1. Metadata against the original spreadsheet
x = pd.read_excel(XLSX)
m = pd.read_csv(f"{OUT}/meta.csv")
assert len(x) == len(m) == 3746
xm = x.set_index("image_id").loc[m.image_id]
say("meta_vs_xlsx_center_equal", bool((xm.center.values == m.center.values).all()))
say("meta_vs_xlsx_tumor_equal", bool((xm.tumor.values == m.tumor.values).all()))
say("meta_vs_xlsx_malig_equal", bool((xm.malignant.values == m.malignant.values).all()))
say("meta_vs_xlsx_age_equal", bool((xm.age.values == m.age.values).all()))
cnt = x.assign(c=x.tumor + x.malignant).groupby(["center", "c"]).size().unstack()
say("counts_by_center_normal_benign_malig", cnt.values.tolist())
say("n_normal_tumor_benign_malig", [int((x.tumor == 0).sum()), int(x.tumor.sum()), int(x.benign.sum()), int(x.malignant.sum())])
say("tumor_eq_benign_plus_malig", bool(((x.benign + x.malignant) == x.tumor).all()))

# own pseudo-patient key: center, age, gender, cls3, subtype tags, region tags
sub_cols = ['osteochondroma', 'multiple osteochondromas', 'simple bone cyst', 'giant cell tumor', 'osteofibroma',
            'synovial osteochondroma', 'other bt', 'osteosarcoma', 'other mt']
reg_cols = ['upper limb', 'lower limb', 'pelvis']
def tagkey(row, cols):
    return "+".join(c for c in cols if row[c] == 1) or "none"
xk = x.copy()
xk["cls3"] = xk.tumor + xk.malignant
xk["sub"] = [tagkey(r, sub_cols) for _, r in xk[sub_cols].iterrows()]
xk["reg"] = [tagkey(r, reg_cols) for _, r in xk[reg_cols].iterrows()]
xk["key"] = (xk.center.astype(str) + "|" + xk.age.astype(str) + "|" + xk.gender.astype(str) + "|" + xk.cls3.astype(str)
             + "|" + xk["sub"] + "|" + xk["reg"])
own = xk.set_index("image_id").loc[m.image_id, "key"].values
pairs = pd.DataFrame({"own": own, "kit": m.group_coarse.values})
say("own_groups", int(pairs.own.nunique()))
say("kit_groups", int(pairs.kit.nunique()))
say("partition_identical", bool(pairs.groupby("own").kit.nunique().max() == 1 and pairs.groupby("kit").own.nunique().max() == 1))
gs = pairs.groupby("own").size()
say("groups_with_2plus", int((gs > 1).sum())); say("images_in_2plus_groups", int(gs[gs > 1].sum())); say("largest_group", int(gs.max()))
mm = m.assign(gsize=m.groupby("group_coarse").image_id.transform("size"))
say("mean_group_size_by_cls3_per_image", mm.groupby("cls3").gsize.mean().round(2).to_dict())
say("mean_images_per_group_by_cls3", m.groupby(["cls3", "group_coarse"]).size().groupby("cls3").mean().round(2).to_dict())

# 2. Splits
s = pd.read_csv(f"{OUT}/splits.csv")
d = m.merge(s, on="image_id")
say("splits_rows", len(s))
say("grouped_groups_cross_folds", int((d.groupby("group_coarse").grouped_fold.nunique() > 1).sum()))
c1 = d[d.c1_fold >= 0]
say("c1_fold_only_center1", bool((c1.center == 1).all() and (d[d.center != 1].c1_fold == -1).all() and len(c1) == 2938))
say("c1_groups_cross_folds", int((c1.groupby("group_coarse").c1_fold.nunique() > 1).sum()))
def share(test_mask, col="group_coarse"):
    tr = set(d.loc[~test_mask, col]); return float(d.loc[test_mask, col].isin(tr).mean())
rs = [share(d.random_fold.values == k) for k in range(5)]
say("random_share_with_relative_mean", round(float(np.mean(rs)), 4))
say("random_share_with_relative_folds", [round(v, 4) for v in rs])
rsf = [share(d.random_fold.values == k, "group_fine") for k in range(5)]
say("random_share_fine_mean", round(float(np.mean(rsf)), 4))
for c, nm in ((0, "normal"), (1, "benign"), (2, "malig")):
    v = []
    for k in range(5):
        te = d.random_fold.values == k
        tr = set(d.loc[~te, "group_coarse"])
        sel = te & (d.cls3.values == c)
        v.append(d.loc[sel, "group_coarse"].isin(tr).mean())
    say(f"random_share_{nm}", round(float(np.mean(v)), 4))
v = []
for k in range(5):
    te = d.random_fold.values == k; tr = set(d.loc[~te, "group_coarse"]); sel = te & (d.tumor.values == 1)
    v.append(d.loc[sel, "group_coarse"].isin(tr).mean())
say("random_share_tumor_images", round(float(np.mean(v)), 4))
# official split from the authors' files
tr_ids = set(pd.read_excel(TRX).iloc[:, 0].astype(str).map(lambda z: os.path.splitext(z)[0]))
va_ids = set(pd.read_excel(VAX).iloc[:, 0].astype(str).map(lambda z: os.path.splitext(z)[0]))
stem = d.image_id.map(lambda z: os.path.splitext(z)[0])
say("official_train_val_sizes", [int(stem.isin(tr_ids).sum()), int(stem.isin(va_ids).sum())])
say("official_overlap", len(tr_ids & va_ids))
val = stem.isin(va_ids).values
say("official_val_share_with_relative", round(share(val), 4))
say("official_matches_splitscsv", bool(((d.official == "val").values == val).all()))
trg = set(d.loc[~val, "group_coarse"]); selt = val & (d.tumor.values == 1)
say("official_val_tumor_share", round(float(d.loc[selt, "group_coarse"].isin(trg).mean()), 4))

prev = d.groupby("center").tumor.mean(); sc = d.center.map(prev)
say("tumor_rate_by_center", prev.round(4).to_dict())
say("center_only_tumor_auc", round(roc_auc_score(d.tumor, sc), 4))
say("center_only_tumor_acc", round(float(((sc > 0.5).astype(int) == d.tumor).mean()), 4))

# 3. Predictions
P = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{OUT}/preds/*.csv"))], ignore_index=True)
say("n_pred_files", len(glob.glob(f"{OUT}/preds/*.csv")))
say("runs", P.groupby(["task", "regime", "arch"]).fold.nunique().to_dict().__repr__())
bad = 0
for (t, r, a, f), g in P.groupby(["task", "regime", "arch", "fold"]):
    dd = d[d.tumor == 1] if t == "malig" else d
    col = {"random": "random_fold", "grouped": "grouped_fold", "c1": "c1_fold"}[r]
    want = set(dd.image_id[(dd[col] == f) | (dd[col] == -1)])
    if set(g.image_id) != want: bad += 1
    yy = dd.set_index("image_id").loc[g.image_id]
    ytrue = (yy.malignant if t == "malig" else yy.tumor).values
    if not (ytrue == g.y.values).all(): bad += 1
say("pred_files_with_wrong_test_set_or_label", bad)

def auc(y, p): return roc_auc_score(y, p)
for t in ("tumor", "malig"):
    A = P[(P.task == t) & (P.arch == "resnet18")]
    Rr = A[A.regime == "random"].set_index("image_id"); Gg = A[A.regime == "grouped"].set_index("image_id").loc[Rr.index]
    say(f"T1_{t}_random_auc", round(auc(Rr.y, Rr.p_det), 4)); say(f"T1_{t}_grouped_auc", round(auc(Gg.y, Gg.p_det), 4))
    say(f"T1_{t}_inflation", round(auc(Rr.y, Rr.p_det) - auc(Gg.y, Gg.p_det), 4))
    for c in (1, 2, 3):
        mk = Rr.center == c
        say(f"T1_{t}_c{c}_random_grouped", [round(auc(Rr.y[mk], Rr.p_det[mk]), 4), round(auc(Gg.y[mk], Gg.p_det[mk]), 4)])
    say(f"T1_{t}_random_perfold", [round(auc(g.y, g.p_det), 3) for _, g in A[A.regime == "random"].groupby("fold")])
    say(f"T1_{t}_grouped_perfold", [round(auc(g.y, g.p_det), 3) for _, g in A[A.regime == "grouped"].groupby("fold")])

T2 = {}
for (t, a), A in P[P.regime == "c1"].groupby(["task", "arch"]):
    IN = A[A.role == "in_source"]; OU = A[A.role == "out_of_source"]
    home = auc(IN.y, IN.p_det)
    perfold = [auc(g.y, g.p_det) for _, g in IN.groupby("fold")]
    thr = np.quantile(IN.p_det[IN.y == 1], 0.10)
    hs = float((IN.p_det[IN.y == 1] >= thr).mean()); hsp = float((IN.p_det[IN.y == 0] < thr).mean())
    row = dict(home=round(home, 4), home_perfold_mean=round(float(np.mean(perfold)), 4), thr=round(float(thr), 4),
               home_sens=round(hs, 4), home_spec=round(hsp, 4))
    for nm, cs in (("c2", [2]), ("c3", [3]), ("c23", [2, 3])):
        O = OU[OU.center.isin(cs)]
        per = [auc(g.y, g.p_det) for _, g in O.groupby("fold")]
        sens = [float((g.p_det[g.y == 1] >= thr).mean()) for _, g in O.groupby("fold")]
        spec = [float((g.p_det[g.y == 0] < thr).mean()) for _, g in O.groupby("fold")]
        spec_pf, sens_pf, home_spec_pf = [], [], []
        for f, g in O.groupby("fold"):
            h = IN[IN.fold == f]; th = np.quantile(h.p_det[h.y == 1], 0.10)
            spec_pf.append(float((g.p_det[g.y == 0] < th).mean())); sens_pf.append(float((g.p_det[g.y == 1] >= th).mean()))
            home_spec_pf.append(float((h.p_det[h.y == 0] < th).mean()))
        E = O.groupby("image_id").agg(y=("y", "first"), p=("p_det", "mean"))
        row[nm] = dict(n=int(O.image_id.nunique()), pos=int(E.y.sum()), auc_single_mean=round(float(np.mean(per)), 4),
                       auc_single_sd=round(float(np.std(per)), 4), auc_ens=round(auc(E.y, E.p), 4),
                       drop=round(home - float(np.mean(per)), 4), sens=round(float(np.mean(sens)), 4),
                       spec=round(float(np.mean(spec)), 4), spec_perfold_thr=round(float(np.mean(spec_pf)), 4),
                       sens_perfold_thr=round(float(np.mean(sens_pf)), 4),
                       home_spec_perfold_thr=round(float(np.mean(home_spec_pf)), 4))
    T2[f"{t}_{a}"] = row
    say(f"T2_{t}_{a}", row)

def ece(y, p, bins=15):
    conf = np.maximum(p, 1 - p); pred = (p >= .5).astype(int); edges = np.linspace(.5, 1, bins + 1); tot = 0
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        mk = (conf >= lo) & (conf <= hi) if i == 0 else (conf > lo) & (conf <= hi)
        if mk.any(): tot += mk.mean() * abs((pred[mk] == y[mk]).mean() - conf[mk].mean())
    return tot
for (t, a), A in P[P.regime == "c1"].groupby(["task", "arch"]):
    out = {}
    for meth, pc, uc in (("det", "p_det", "unc_det"), ("mc", "p_mc", "unc_mc"), ("mi", "p_mc", "mi_mc")):
        acc = {"in_source": [], "out_of_source": []}; ec = {"in_source": [], "out_of_source": []}
        ed = {"in_source": [], "out_of_source": []}; sh = []; shp = []; shn = []; top20 = {"in_source": [], "out_of_source": []}
        for f, F in A.groupby("fold"):
            for role in acc:
                g = F[F.role == role]; y = g.y.values; p = g[pc].values; u = g[uc].values
                err = ((p >= .5).astype(int) != y).astype(int)
                acc[role].append(1 - err.mean()); ec[role].append(ece(y, p)); ed[role].append(roc_auc_score(err, u))
                k = int(round(0.2 * len(y))); o = np.argsort(u, kind="stable")[:k]; top20[role].append(err[o].mean())
            lab = (F.role == "out_of_source").astype(int)
            sh.append(roc_auc_score(lab, F[uc]))
            for cls, Fc in F.groupby("y"):
                (shp if cls == 1 else shn).append(roc_auc_score((Fc.role == "out_of_source").astype(int), Fc[uc]))
        out[meth] = dict(acc_in=round(np.mean(acc["in_source"]), 4), acc_out=round(np.mean(acc["out_of_source"]), 4),
                         ece_in=round(np.mean(ec["in_source"]), 4), ece_out=round(np.mean(ec["out_of_source"]), 4),
                         errdet_in=round(np.mean(ed["in_source"]), 4), errdet_out=round(np.mean(ed["out_of_source"]), 4),
                         shift_auroc=round(np.mean(sh), 4), shift_pos=round(np.mean(shp), 4), shift_neg=round(np.mean(shn), 4),
                         err_top20_in=round(np.mean(top20["in_source"]), 4), err_top20_out=round(np.mean(top20["out_of_source"]), 4))
    out["mean_entropy_by_center"] = {int(c): round(float(g.unc_mc.mean()), 4) for c, g in A.groupby("center")}
    OU = A[A.role == "out_of_source"]
    out["majority_out"] = round(float(max(OU.y.mean(), 1 - OU.y.mean())), 4)
    say(f"T3_{t}_{a}", out)

# 4. Probe predictions
for f in sorted(glob.glob(f"{OUT}/probe_preds/*.npz")):
    z = np.load(f)
    pred = z["classes"][z["proba"].argmax(1)]
    say("probe_" + os.path.basename(f)[:-4], round(balanced_accuracy_score(z["y"], pred), 4))
json.dump(R, open("/home/claude/work/verify/indep_results.json", "w"), indent=1, default=str)
