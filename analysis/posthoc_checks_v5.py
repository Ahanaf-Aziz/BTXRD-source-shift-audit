"""Post hoc results added in the camera-ready revision, from the saved predictions. No retraining.

    python posthoc_checks_v5.py <out_dir>

Reads only the saved per-image predictions (<out_dir>/preds), meta.csv and splits.csv, and writes
<out_dir>/posthoc_checks_v5.json with:

1. Specificity at the home cut-off on C2+C3 combined (Table 2 definition: each model's specificity on all C2 and C3
   normal or benign images, averaged over the five models), the home specificity (pooled held-out C1 folds) and their
   difference, with 95% cluster-bootstrap intervals: pseudo-patients resampled within each source (C1, C2, C3), 2,000
   replicates, cut-off re-estimated from the resampled home predictions in every replicate. The replicates are the SAME
   random draws as section 10 of posthoc_checks.py (one default_rng(2027) stream, same order), so the home, C2 and C3
   intervals reproduce those of Fig. 4c exactly (checked below) and C2+C3 and the drop come from the same replicates.
2. Error rate among the 20% most certain answers (MC predictive entropy, 0.5 threshold; Table 3, last column) at home
   and on the unseen sources, mean over the five models, with 95% cluster-bootstrap intervals and the paired interval
   of unseen minus home: 1,000 replicates, groups resampled separately among home and among unseen rows, exactly as
   unc_bootstrap in 06_evaluate.py.
3. Seen-source control with intervals: grouped ResNet18 minus c1 ResNet18 AUC on the same C1 images (both pooled out
   of fold) and on C2 and C3 (grouped pooled out of fold, c1 mean of the five models), paired cluster bootstrap within
   the source, 2,000 replicates.
4. Spread over the five c1 models of each network and task, which share the unseen test images (a partial view of
   training variation; the models differ in training folds and seed 2027 + fold): per-model C2+C3 AUC, its SD (ddof 0,
   as auc_single_model_sd in table2_source_shift.csv), and per-model C2+C3 specificity at the pooled home cut-off.
5. Training-set label mix of the seen-source control: tumor share of the tumor-detection training sets and malignant
   share of the malignancy training sets, grouped versus c1 regime (three training folds per model).
6. Further post hoc calibration of the one-pass predictions, cross-fitted like the temperature scaling of
   posthoc_checks.py (fitted on the pooled held-out C1 predictions of the OTHER four models): Platt scaling (logistic
   regression on the logit) and isotonic regression. Unlike temperature scaling these can move the 0.5 crossing, so
   besides ECE (home = own fold, unseen) we recompute, from the entropy of the calibrated probability, shift-detection
   AUROC and the error among the 20% most certain answers at the 0.5 threshold. Means over the five models.

Every bootstrap draws from its own stream, numpy default_rng([2027, crc32(name)]), as in 06_evaluate.py.
"""
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score as auc

OUT = Path(sys.argv[1])
P = OUT / "preds"
SEED = 2027
COMBOS = [(t, a) for t in ("tumor", "malig") for a in ("resnet18", "densenet121")]


def rng_for(key):
    return np.random.default_rng([SEED, zlib.crc32(key.encode())])


def group_index(groups):
    codes, _ = pd.factorize(pd.Series(groups).values)
    order = np.argsort(codes, kind="stable")
    return np.split(order, np.flatnonzero(np.diff(codes[order])) + 1)


def ece(y, p, bins=15):
    y, p = np.asarray(y), np.asarray(p)
    conf, pred = np.maximum(p, 1 - p), (p >= 0.5).astype(int)
    edges = np.linspace(0.5, 1.0, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0.5 else (conf >= lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return total


def top20_error(y, p, unc):
    err = ((np.asarray(p) >= 0.5).astype(int) != np.asarray(y))
    k = int(round(0.2 * len(y)))
    return float(err[np.argsort(unc, kind="stable")[:k]].mean())


def logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def interval(v):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    return [round(float(np.percentile(v, 2.5)), 6), round(float(np.percentile(v, 97.5)), 6)]


def load(task, arch, regime="c1"):
    return [pd.read_csv(P / f"{task}_{regime}_{arch}_s2027_f{k}.csv") for k in range(5)]


res = {"specificity_c23": {}, "top20_error": {}, "seen_source_ci": {}, "five_model_spread": {},
       "training_label_mix": {}, "extra_calibration": {}}

# 1. specificity at the home cut-off: home, C2, C3, C2+C3 and home minus C2+C3, same draws as posthoc_checks.py
saved = json.loads((OUT / "posthoc_checks.json").read_text())["specificity_intervals"]
rng = np.random.default_rng(2027)
for task, arch in COMBOS:
    D = load(task, arch)
    H = pd.concat([d[d.role == "in_source"] for d in D])
    U = [d[d.role == "out_of_source"] for d in D]
    gid = {1: np.array(sorted(H.group_coarse.unique()))}
    for c in (2, 3):
        gid[c] = np.array(sorted(U[0][U[0].center == c].group_coarse.unique()))
    pos = {c: {g: i for i, g in enumerate(gid[c])} for c in gid}
    hg, hy, hp = H.group_coarse.map(pos[1]).values, H.y.values, H.p_det.values
    UN = {c: [(u[(u.center == c) & (u.y == 0)].group_coarse.map(pos[c]).values,
               u[(u.center == c) & (u.y == 0)].p_det.values) for u in U] for c in (2, 3)}

    def spec(w):
        wh = w[1][hg]
        thr = np.quantile(np.repeat(hp[hy == 1], wh[hy == 1]), 0.10)
        neg = hy == 0
        out = [np.sum(wh[neg] * (hp[neg] < thr)) / np.sum(wh[neg])]
        for c in (2, 3):                                    # per source, exactly as posthoc_checks.py
            v = [np.sum(w[c][g] * (p < thr)) / w[c][g].sum() for g, p in UN[c] if w[c][g].sum() > 0]
            out.append(np.mean(v) if v else np.nan)
        both = []                                           # C2+C3 combined per model (Table 2), then mean
        for k in range(len(U)):
            (g2, p2), (g3, p3) = UN[2][k], UN[3][k]
            wt = np.r_[w[2][g2], w[3][g3]]
            both.append(np.sum(wt * (np.r_[p2, p3] < thr)) / wt.sum())
        out.append(float(np.mean(both)))
        out.append(out[0] - out[3])
        return out

    est = spec({c: np.ones(len(gid[c]), int) for c in gid})
    boot = np.array([spec({c: np.bincount(rng.integers(0, len(gid[c]), len(gid[c])), minlength=len(gid[c]))
                           for c in (1, 2, 3)}) for _ in range(2000)])
    lo, hi = np.nanpercentile(boot, 2.5, axis=0), np.nanpercentile(boot, 97.5, axis=0)
    key = f"{task}_{arch}"
    for j, nm in enumerate(("home", "C2", "C3")):        # must equal the saved Fig. 4c values
        sv = saved[key][nm]
        assert abs(sv["lo"] - round(float(lo[j]), 4)) < 1e-9 and abs(sv["hi"] - round(float(hi[j]), 4)) < 1e-9, (key, nm)
    res["specificity_c23"][key] = {
        nm: dict(value=round(float(est[j]), 6), ci=[round(float(lo[j]), 6), round(float(hi[j]), 6)])
        for j, nm in enumerate(("home", "C2", "C3", "C2C3", "home_minus_C2C3"))}
res["specificity_c23"]["check"] = "home, C2 and C3 intervals equal posthoc_checks.json specificity_intervals (Fig. 4c)"

# 2. error among the 20% most certain answers (MC entropy), home and unseen, with paired intervals
for task, arch in COMBOS:
    Cc = pd.concat(load(task, arch), ignore_index=True)
    roles = ("in_source", "out_of_source")
    R = {r: Cc[Cc.role == r].reset_index(drop=True) for r in roles}
    gi = {r: group_index(R[r].group_coarse.values) for r in roles}

    def stat(sel):
        out = []
        for r in roles:
            X = R[r].iloc[sel[r]] if sel is not None else R[r]
            out.append(100 * np.mean([top20_error(F.y.values, F.p_mc.values, F.unc_mc.values)
                                      for _, F in X.groupby("fold")]))
        return out[0], out[1], out[1] - out[0]

    est = stat(None)
    rng = rng_for(f"v5|top20|{task}|{arch}")
    boot = []
    for _ in range(1000):
        sel = {}
        for r in roles:
            pick = rng.integers(0, len(gi[r]), len(gi[r]))
            sel[r] = np.concatenate([gi[r][i] for i in pick])
        boot.append(stat(sel))
    boot = np.array(boot)
    res["top20_error"][f"{task}_{arch}"] = {
        name: dict(value=round(float(e), 6), ci=interval(boot[:, j]))
        for j, (name, e) in enumerate(zip(("home_pct", "unseen_pct", "unseen_minus_home_pct"), est))}

# 3. seen-source control: grouped minus c1 ResNet18 AUC on C1, C2 and C3, paired intervals
for task in ("tumor", "malig"):
    G = pd.concat(load(task, "resnet18", "grouped"), ignore_index=True)
    Cc = pd.concat(load(task, "resnet18", "c1"), ignore_index=True)
    out = {}
    for c in (1, 2, 3):
        g = G[G.center == c].set_index("image_id")
        if c == 1:
            h = Cc[Cc.role == "in_source"].set_index("image_id").loc[g.index]
            M = h.p_det.values[:, None]
        else:
            h = Cc[(Cc.role == "out_of_source") & (Cc.center == c)].pivot(index="image_id", columns="fold",
                                                                           values="p_det").loc[g.index]
            M = h.values
        y, pg, grp = g.y.values, g.p_det.values, g.group_coarse.values

        def diff(i):
            if len(np.unique(y[i])) < 2:
                return np.nan
            return auc(y[i], pg[i]) - np.mean([auc(y[i], M[i, j]) for j in range(M.shape[1])])

        idx = group_index(grp)
        rng = rng_for(f"v5|seen_source|{task}|C{c}")
        boot = [diff(np.concatenate([idx[k] for k in rng.integers(0, len(idx), len(idx))])) for _ in range(2000)]
        out[f"C{c}"] = dict(value=round(float(diff(np.arange(len(y)))), 6), ci=interval(boot))
    res["seen_source_ci"][task] = out

# 4. spread over the five c1 models (same unseen images)
for task, arch in COMBOS:
    D = load(task, arch)
    H = pd.concat([d[d.role == "in_source"] for d in D])
    thr = np.quantile(H.p_det[H.y == 1], 0.10)
    home_spec = float((H.p_det[H.y == 0] < thr).mean())
    U = [d[d.role == "out_of_source"] for d in D]
    a = [auc(u.y, u.p_det) for u in U]
    s = [float((u.p_det[u.y == 0] < thr).mean()) for u in U]
    res["five_model_spread"][f"{task}_{arch}"] = dict(
        c23_auc_per_model=[round(x, 6) for x in a], c23_auc_sd=round(float(np.std(a)), 6),
        c23_spec_per_model=[round(x, 6) for x in s], home_spec_pooled=round(home_spec, 6),
        min_spec_drop=round(home_spec - max(s), 6))
dr = [v["min_spec_drop"] for k, v in res["five_model_spread"].items()]
sd = [v["c23_auc_sd"] for v in res["five_model_spread"].values()]
res["five_model_spread"]["ranges"] = dict(c23_auc_sd=[min(sd), max(sd)], min_spec_drop_over_20=min(dr))

# 5. training-set label mix (three training folds per model)
m = pd.read_csv(OUT / "meta.csv").merge(pd.read_csv(OUT / "splits.csv"), on="image_id")
for regime, col in (("grouped", "grouped_fold"), ("c1", "c1_fold")):
    tum, mal = [], []
    for k in range(5):
        tr = m[(m[col] != k) & (m[col] != (k + 1) % 5) & (m[col] != -1)]
        tum.append(100 * tr.tumor.mean())
        mal.append(100 * tr[tr.tumor == 1].malignant.mean())
    res["training_label_mix"][regime] = dict(tumor_pct=[round(min(tum), 4), round(max(tum), 4)],
                                             malignant_pct=[round(min(mal), 4), round(max(mal), 4)])

# 6. Platt scaling and isotonic regression, cross-fitted on the other four models' home predictions
def bin_entropy(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


for task, arch in COMBOS:
    D = load(task, arch)
    H = [d[d.role == "in_source"] for d in D]
    U = [d[d.role == "out_of_source"] for d in D]
    r = {f"{m}_{s}": [] for m in ("platt", "isotonic") for s in
         ("ece_home", "ece_unseen", "shift_auroc", "top20_home_pct", "top20_unseen_pct")}
    for k in range(5):
        o = pd.concat([H[j] for j in range(5) if j != k])
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(logit(o.p_det.values)[:, None], o.y.values)
        iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(o.p_det.values, o.y.values)
        for m, f in (("platt", lambda p: lr.predict_proba(logit(p)[:, None])[:, 1]), ("isotonic", iso.predict)):
            ph, pu = f(H[k].p_det.values), f(U[k].p_det.values)
            uh, uu = bin_entropy(ph), bin_entropy(pu)
            r[f"{m}_ece_home"].append(ece(H[k].y.values, ph))
            r[f"{m}_ece_unseen"].append(ece(U[k].y.values, pu))
            r[f"{m}_shift_auroc"].append(auc(np.r_[np.zeros(len(uh)), np.ones(len(uu))], np.r_[uh, uu]))
            r[f"{m}_top20_home_pct"].append(100 * top20_error(H[k].y.values, ph, uh))
            r[f"{m}_top20_unseen_pct"].append(100 * top20_error(U[k].y.values, pu, uu))
    res["extra_calibration"][f"{task}_{arch}"] = {k: round(float(np.mean(v)), 6) for k, v in r.items()}
ec = {k: v for k, v in res["extra_calibration"].items()}
names = sorted({n.split("_", 1)[1] for v in ec.values() for n in v})
res["extra_calibration"]["ranges_platt_and_isotonic"] = {
    n: [min(v[f"{m}_{n}"] for v in ec.values() for m in ("platt", "isotonic")),
        max(v[f"{m}_{n}"] for v in ec.values() for m in ("platt", "isotonic"))] for n in names}

(OUT / "posthoc_checks_v5.json").write_text(json.dumps(res, indent=1))
for k, v in res.items():
    print(k, json.dumps(v))
