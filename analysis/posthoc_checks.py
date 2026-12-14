"""Post hoc checks from the saved predictions. No retraining.

    python posthoc_checks.py <out_dir>

Reads the saved per-image predictions in <out_dir>/preds and writes <out_dir>/posthoc_checks.json with:

1. Temperature scaling of the one-pass (dropout off) predictions of each c1 model. The temperature for
   model k is fitted by negative log-likelihood on the pooled held-out C1 predictions of the OTHER four
   models (cross-fitted, so model k's own home fold is not used to fit it), then applied to model k's home
   fold and to its unseen-source (C2+C3) predictions. A single temperature rescales the logit and cannot
   change any ranking, so AUC, shift detection, error detection and fixed-coverage error are unchanged;
   only calibration (ECE) changes. Validation-fold predictions were not saved, so they could not be used.
2. The average of the five c1 models on the unseen sources (each unseen image is scored by all five
   models). Home images are scored by one model only, so no home ensemble exists.
3. Grouped-regime ResNet18 AUC on C2 and C3 as the mean of per-fold AUCs (the paper reports the pooled
   out-of-fold AUC).
4. Metadata of the byte-identical pairs that the grouped folds split.
5. Error rate among the 20% most certain answers of each single model with MC dropout, at home and unseen
   (Table 3, last column), and in how many of the 20 models the most certain fifth holds a larger share of the
   model's errors on the unseen sources than at home.
6. Random-split overlap counted against only the three folds each model trains on (the paper's 88.0% counts the
   other four folds, the 80% training side of an 80:20 split).
7. Adults-only (18 and over) tumor-detection specificity at the home cut-off, with home pooled over the five
   held-out folds as in Table 2 and unseen averaged over the five models.
8. Seen-source control: grouped ResNet18 minus c1 ResNet18 AUC on the same C1 images (both pooled out of fold) and
   on C2 and C3 (grouped pooled out of fold, c1 mean of the five models, as in the paper).
9. Out-of-sample cut-off: each c1 model gets the 10th percentile of the positive-class scores of the OTHER four
   models' held-out C1 predictions, then home (its own fold) and unseen sensitivity and specificity are read.
10. 95% cluster-bootstrap intervals for the specificity at the home cut-off, at home (pooled) and on C2 and C3
   (mean of the five models): pseudo-patients resampled within each source (C1, C2, C3 separately, as for the
   per-source AUC intervals of 06_evaluate.py), 2,000 replicates, seed 2027, with the cut-off re-estimated from the
   resampled home predictions in every replicate. Used for Fig. 4c.

ECE (15 bins over confidence 0.5 to 1) and the fixed-coverage error follow 06_evaluate.py exactly.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score as auc

OUT = Path(sys.argv[1])
P = OUT / "preds"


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


def entropy(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def error_at_coverage(y, p, unc, coverage=0.2):
    order = np.argsort(unc, kind="stable")
    k = int(round(coverage * len(y)))
    err = ((np.asarray(p) >= 0.5).astype(int) != np.asarray(y))
    return float(err[order[:k]].mean())


def logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def fit_temperature(z, y):
    def nll(t):
        q = 1 / (1 + np.exp(-z / t))
        return -np.mean(y * np.log(q + 1e-12) + (1 - y) * np.log(1 - q + 1e-12))
    return float(minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x)


res = {"temperature_scaling": {}, "five_model_average_unseen": {}, "single_model_mc_unseen": {},
       "single_model_mc_home": {},
       "grouped_resnet18_perfold_mean_auc": {}, "split_duplicate_pairs": []}
for task in ("tumor", "malig"):
    for arch in ("resnet18", "densenet121"):
        D = [pd.read_csv(P / f"{task}_c1_{arch}_s2027_f{k}.csv") for k in range(5)]
        H = [d[d.role == "in_source"] for d in D]
        U = [d[d.role == "out_of_source"] for d in D]
        T, hb, ha, ub, ua = [], [], [], [], []
        for k in range(5):
            other = pd.concat([H[j] for j in range(5) if j != k])
            t = fit_temperature(logit(other.p_det.values), other.y.values)
            T.append(t)
            sig = lambda p: 1 / (1 + np.exp(-logit(p) / t))
            hb.append(ece(H[k].y.values, H[k].p_det.values)); ha.append(ece(H[k].y.values, sig(H[k].p_det.values)))
            ub.append(ece(U[k].y.values, U[k].p_det.values)); ua.append(ece(U[k].y.values, sig(U[k].p_det.values)))
        key = f"{task}_{arch}"
        res["temperature_scaling"][key] = dict(
            temperatures=[round(t, 3) for t in T], home_ece_one_pass=round(float(np.mean(hb)), 4),
            home_ece_scaled=round(float(np.mean(ha)), 4), unseen_ece_one_pass=round(float(np.mean(ub)), 4),
            unseen_ece_scaled=round(float(np.mean(ua)), 4))
        # single models with MC dropout on the unseen sources (reproduces Table 3)
        res["single_model_mc_unseen"][key] = dict(
            accuracy=round(float(np.mean([((u.p_mc >= .5) == u.y).mean() for u in U])), 4),
            ece=round(float(np.mean([ece(u.y.values, u.p_mc.values) for u in U])), 4),
            error_detection_auroc=round(float(np.mean([auc(((u.p_mc >= .5) != u.y).astype(int), u.unc_mc)
                                                       for u in U])), 4),
            error_pct_most_certain_20=round(100 * float(np.mean([error_at_coverage(u.y.values, u.p_mc.values,
                                                                                   u.unc_mc.values) for u in U])), 1))
        # single models with MC dropout at home (each on its own held-out C1 fold; Table 3, last column)
        res["single_model_mc_home"][key] = dict(
            error_pct_most_certain_20=round(100 * float(np.mean([error_at_coverage(h.y.values, h.p_mc.values,
                                                                                   h.unc_mc.values) for h in H])), 1))
        # five-model average of the one-pass probabilities on the unseen sources
        A = pd.concat([u[["image_id", "y", "p_det"]] for u in U]).groupby("image_id")
        y, pe, sd = A.y.first().values, A.p_det.mean().values, A.p_det.std().values
        err = ((pe >= 0.5) != y).astype(int)
        res["five_model_average_unseen"][key] = dict(
            n_images=int(len(y)), accuracy=round(float(1 - err.mean()), 4), ece=round(ece(y, pe), 4),
            error_detection_auroc_entropy=round(auc(err, entropy(pe)), 4),
            error_detection_auroc_model_disagreement=round(auc(err, sd), 4),
            error_pct_most_certain_20=round(100 * error_at_coverage(y, pe, entropy(pe)), 1))

G = pd.concat([pd.read_csv(f) for f in sorted(P.glob("*_grouped_resnet18_s2027_f*.csv"))])
for task in ("tumor", "malig"):
    for c in (2, 3):
        g = G[(G.task == task) & (G.center == c)]
        res["grouped_resnet18_perfold_mean_auc"][f"{task}_C{c}"] = dict(
            pooled_out_of_fold=round(auc(g.y, g.p_det), 4),
            mean_of_folds=round(float(np.mean([auc(x.y, x.p_det) for _, x in g.groupby("fold")])), 4))

meta = pd.read_csv(OUT / "meta.csv").set_index("image_id")
splits = pd.read_csv(OUT / "splits.csv").set_index("image_id")
dup = pd.read_csv(OUT / "duplicates.csv")
age_gaps = []
for _, r in dup.iterrows():
    a, b = r.image_a, r.image_b
    if splits.loc[a, "grouped_fold"] != splits.loc[b, "grouped_fold"]:
        diff = {c: [str(meta.loc[a, c]), str(meta.loc[b, c])] for c in
                ("center", "age", "gender", "cls3", "view", "subtype", "site") if meta.loc[a, c] != meta.loc[b, c]}
        res["split_duplicate_pairs"].append(dict(pair=[a, b], same_group=bool(
            meta.loc[a, "group_coarse"] == meta.loc[b, "group_coarse"]), differs=diff))
        age_gaps.append(abs(int(meta.loc[a, "age"]) - int(meta.loc[b, "age"])))
res["split_duplicate_summary"] = dict(
    n_pairs=len(res["split_duplicate_pairs"]),
    n_age_differs=sum("age" in p["differs"] for p in res["split_duplicate_pairs"]),
    n_sex_differs=sum("gender" in p["differs"] for p in res["split_duplicate_pairs"]),
    n_label_differs=sum("cls3" in p["differs"] for p in res["split_duplicate_pairs"]),
    age_gap_min=min(age_gaps), age_gap_max=max(age_gaps))

# 5b. share of each model's errors in its most certain fifth: unseen vs home
larger, total = 0, 0
for task in ("tumor", "malig"):
    for arch in ("resnet18", "densenet121"):
        for k in range(5):
            d = pd.read_csv(P / f"{task}_c1_{arch}_s2027_f{k}.csv")
            share = []
            for role in ("out_of_source", "in_source"):
                x = d[d.role == role]
                err = ((x.p_mc.values >= 0.5).astype(int) != x.y.values)
                top = np.argsort(x.unc_mc.values, kind="stable")[:int(round(0.2 * len(x)))]
                share.append(err[top].sum() / err.sum())
            larger += int(share[0] > share[1]); total += 1
res["error_share_most_certain_fifth"] = dict(models_larger_unseen=larger, models=total)
# 6. random-split overlap against the three training folds only
m2 = meta.reset_index().merge(splits.reset_index(), on="image_id")
hits = []
for k in range(5):
    tr = m2[(m2.random_fold != k) & (m2.random_fold != (k + 1) % 5)]
    hits += list(m2[m2.random_fold == k].group_coarse.isin(set(tr.group_coarse)))
res["random_overlap_three_training_folds_pct"] = round(100 * float(np.mean(hits)), 4)
# 7. adults only, tumor detection, home cut-off
res["adults_tumor_specificity"] = {}
for arch in ("resnet18", "densenet121"):
    A = pd.concat([pd.read_csv(P / f"tumor_c1_{arch}_s2027_f{k}.csv") for k in range(5)]).merge(
        meta.reset_index()[["image_id", "age"]], on="image_id")
    H, U = A[A.role == "in_source"], A[A.role == "out_of_source"]
    thr = np.quantile(H.p_det[H.y == 1], 0.10)
    Ha, Ua = H[(H.age >= 18) & (H.y == 0)], U[(U.age >= 18) & (U.y == 0)]
    res["adults_tumor_specificity"][arch] = dict(
        home_pooled=round(float((Ha.p_det < thr).mean()), 4),
        unseen_mean_of_models=round(float(Ua.groupby("fold").p_det.apply(lambda v: (v < thr).mean()).mean()), 4))

# 8. seen-source control at home
res["grouped_minus_c1_auc"] = {}
for task in ("tumor", "malig"):
    G = pd.concat([pd.read_csv(f) for f in sorted(P.glob(f"{task}_grouped_resnet18_s2027_f*.csv"))])
    C = pd.concat([pd.read_csv(P / f"{task}_c1_resnet18_s2027_f{k}.csv") for k in range(5)])
    gh, ch = G[G.center == 1], C[C.role == "in_source"]
    out = {"C1": round(float(auc(gh.y, gh.p_det) - auc(ch.y, ch.p_det)), 4)}
    for c in (2, 3):
        g, u = G[G.center == c], C[(C.role == "out_of_source") & (C.center == c)]
        out[f"C{c}"] = round(float(auc(g.y, g.p_det) - np.mean([auc(f.y, f.p_det) for _, f in u.groupby("fold")])), 4)
    res["grouped_minus_c1_auc"][task] = out
# 9. out-of-sample cut-off from the other four models' home predictions
res["cutoff_from_other_four_models"] = {}
for task in ("tumor", "malig"):
    for arch in ("resnet18", "densenet121"):
        D = [pd.read_csv(P / f"{task}_c1_{arch}_s2027_f{k}.csv") for k in range(5)]
        H = [d[d.role == "in_source"] for d in D]; U = [d[d.role == "out_of_source"] for d in D]
        hs, hp, us, up = [], [], [], []
        for k in range(5):
            o = pd.concat([H[j] for j in range(5) if j != k]); thr = np.quantile(o.p_det[o.y == 1], 0.10)
            hs.append((H[k].p_det[H[k].y == 1] >= thr).mean()); hp.append((H[k].p_det[H[k].y == 0] < thr).mean())
            us.append((U[k].p_det[U[k].y == 1] >= thr).mean()); up.append((U[k].p_det[U[k].y == 0] < thr).mean())
        res["cutoff_from_other_four_models"][f"{task}_{arch}"] = dict(
            home_sensitivity=round(float(np.mean(hs)), 4), home_specificity=round(float(np.mean(hp)), 4),
            unseen_sensitivity=round(float(np.mean(us)), 4), unseen_specificity=round(float(np.mean(up)), 4))
# 10. bootstrap intervals for specificity at the home cut-off (Fig. 4c), resampling within each source
rng = np.random.default_rng(2027)
res["specificity_intervals"] = {}
for task in ("tumor", "malig"):
    for arch in ("resnet18", "densenet121"):
        D = [pd.read_csv(P / f"{task}_c1_{arch}_s2027_f{k}.csv") for k in range(5)]
        H = pd.concat([d[d.role == "in_source"] for d in D])
        U = [d[d.role == "out_of_source"] for d in D]
        gid = {1: np.array(sorted(H.group_coarse.unique()))}
        for c in (2, 3):
            gid[c] = np.array(sorted(U[0][U[0].center == c].group_coarse.unique()))
        pos = {c: {g: i for i, g in enumerate(gid[c])} for c in gid}
        hg = H.group_coarse.map(pos[1]).values
        hy, hp = H.y.values, H.p_det.values
        UN = {c: [(u[(u.center == c) & (u.y == 0)].group_coarse.map(pos[c]).values,
                   u[(u.center == c) & (u.y == 0)].p_det.values) for u in U] for c in (2, 3)}

        def spec(w):
            wh = w[1][hg]
            thr = np.quantile(np.repeat(hp[hy == 1], wh[hy == 1]), 0.10)
            neg = hy == 0
            out = [np.sum(wh[neg] * (hp[neg] < thr)) / np.sum(wh[neg])]
            for c in (2, 3):
                v = [np.sum(w[c][g] * (p < thr)) / w[c][g].sum() for g, p in UN[c] if w[c][g].sum() > 0]
                out.append(np.mean(v) if v else np.nan)
            return out

        est = spec({c: np.ones(len(gid[c]), int) for c in gid})
        boot = np.array([spec({c: np.bincount(rng.integers(0, len(gid[c]), len(gid[c])), minlength=len(gid[c]))
                               for c in (1, 2, 3)}) for _ in range(2000)])
        lo, hi = np.nanpercentile(boot, 2.5, axis=0), np.nanpercentile(boot, 97.5, axis=0)
        res["specificity_intervals"][f"{task}_{arch}"] = {
            name: dict(specificity=round(float(e), 4), lo=round(float(l), 4), hi=round(float(h), 4),
                       replicates_without_negatives=int(np.isnan(boot[:, k]).sum()))
            for k, (name, e, l, h) in enumerate(zip(("home", "C2", "C3"), est, lo, hi))}

ts = res["temperature_scaling"].values()
ens = res["five_model_average_unseen"].values()
res["ranges"] = dict(
    temperature=[min(min(v["temperatures"]) for v in ts), max(max(v["temperatures"]) for v in ts)],
    home_ece_scaled=[min(v["home_ece_scaled"] for v in ts), max(v["home_ece_scaled"] for v in ts)],
    unseen_ece_one_pass=[min(v["unseen_ece_one_pass"] for v in ts), max(v["unseen_ece_one_pass"] for v in ts)],
    unseen_ece_scaled=[min(v["unseen_ece_scaled"] for v in ts), max(v["unseen_ece_scaled"] for v in ts)],
    ensemble_error_pct_most_certain_20=[min(v["error_pct_most_certain_20"] for v in ens),
                                        max(v["error_pct_most_certain_20"] for v in ens)],
    ensemble_error_detection_auroc=[min(v["error_detection_auroc_entropy"] for v in ens),
                                    max(v["error_detection_auroc_entropy"] for v in ens)])
(OUT / "posthoc_checks.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res["ranges"], indent=1))
print(json.dumps(res["split_duplicate_summary"]))
print(json.dumps(res["single_model_mc_unseen"]))
print(json.dumps(res["single_model_mc_home"]))
print(res["error_share_most_certain_fifth"], res["random_overlap_three_training_folds_pct"], res["adults_tumor_specificity"])
print(json.dumps(res["grouped_minus_c1_auc"]))
print(json.dumps(res["cutoff_from_other_four_models"]))
print(json.dumps(res["specificity_intervals"]))
