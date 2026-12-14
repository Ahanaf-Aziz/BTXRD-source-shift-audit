"""Turn the saved predictions into the result tables and figures.

    python 06_evaluate.py [--boot 2000] [--boot_unc 1000]

Writes to out/results/: table1_leakage.csv, table2_source_shift.csv, table3_uncertainty.csv,
table3_paired_differences.csv, fig1_auc_by_regime.png, fig2_risk_coverage.png, fig3_uncertainty_by_source.png and
results.md.

  * Every AUC and every difference carries a 95% cluster-bootstrap interval (pseudo-patients are resampled, not single
    images). Each bootstrap call draws from its own seeded stream (seed + a hash of its name), so adding or reordering
    calls never changes the other intervals.
  * Table 2: the main unseen-source AUC is the mean of the five single center-1 models (like-for-like with home, where
    each image is scored by one model), and unseen sensitivity and specificity are the mean over the five single
    models at the center-1 cut-off. Five-model-average values are kept as secondary columns, and the home rows also
    give the mean of the per-fold AUCs.
  * Table 3: accuracy, balanced accuracy, the always-majority baseline, ECE, error detection, AURC, accuracy at 80%
    coverage and source-shift detection (also inside each true class), with paired intervals for each Monte Carlo
    method minus one ordinary pass (same resamples for both).
  * results.md writes "no difference detected" whenever a difference's interval includes zero.

ECE levels get no interval (ECE is biased upward under resampling, so a bootstrap interval would not contain the point
estimate); the paired ECE differences do. The intervals reflect resampling of test images only: there is one training
seed per fold, so run-to-run training variation is not inside them.
"""
import argparse
import glob
import warnings
import zlib
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
import config as C
from common import start_log

warnings.filterwarnings("ignore", category=RuntimeWarning)

BLUE, ORANGE, AQUA, INK, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b", "#52514e"

BASELINE = "one ordinary pass (softmax entropy)"
PAIRED_METRICS = ["accuracy", "ece", "error_detection_auroc", "aurc", "accuracy_at_80pct_coverage"]
METRICS = PAIRED_METRICS + ["balanced_accuracy"]   # balanced accuracy: interval only, no paired difference
LOWER_IS_BETTER = {"ece", "aurc"}
UNC_COLS = ["y", "p_det", "unc_det", "p_mc", "unc_mc", "mi_mc"]


def auc(y, p):
    y = np.asarray(y)
    return roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan


def group_index(groups):
    codes, _ = pd.factorize(pd.Series(groups).values)
    order = np.argsort(codes, kind="stable")
    bounds = np.flatnonzero(np.diff(codes[order])) + 1
    return np.split(order, bounds)


def rng_for(key):
    return np.random.default_rng([C.SEED, zlib.crc32(key.encode())])


def boot_ci(groups, fn, B, key):
    """Cluster bootstrap: resample pseudo-patients (not single images) with replacement.
    Returns (2.5th percentile, 97.5th percentile, all replicate values)."""
    rng = rng_for(key)
    idx = group_index(groups)
    vals = []
    for _ in range(B):
        pick = rng.integers(0, len(idx), len(idx))
        v = fn(np.concatenate([idx[i] for i in pick]))
        if not np.isnan(v):
            vals.append(v)
    if not vals:
        return np.nan, np.nan, np.array([])
    vals = np.asarray(vals)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)), vals


def ci(v):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    if not len(v):
        return np.nan, np.nan
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def diff_ci(b1, b2):
    """Interval for b1 - b2 when the two replicate sets come from independent resamples (home vs away:
    their pseudo-patient groups never overlap, because the group key contains the source)."""
    k = min(len(b1), len(b2))
    if k == 0:
        return np.nan, np.nan
    d = np.asarray(b1)[:k] - np.asarray(b2)[:k]
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def verdict(lo, hi):
    if lo is None or hi is None or np.isnan(lo) or np.isnan(hi):
        return "interval not available"
    return "no difference detected" if lo <= 0 <= hi else "difference detected (interval excludes zero)"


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


def risk_coverage(y, p, unc):
    """Keep the most certain cases first. Returns coverage, error rate among kept cases."""
    err = ((np.asarray(p) >= 0.5).astype(int) != np.asarray(y)).astype(float)
    order = np.argsort(unc, kind="stable")
    risk = np.cumsum(err[order]) / np.arange(1, len(err) + 1)
    return np.arange(1, len(err) + 1) / len(err), risk


def unc_metrics(y, p, unc):
    y, p, unc = map(np.asarray, (y, p, unc))
    err = ((p >= 0.5).astype(int) != y).astype(int)
    cov, risk = risk_coverage(y, p, unc)
    k80 = max(1, int(round(0.8 * len(y))))
    pos, neg = y == 1, y == 0
    bacc = 0.5 * ((err[pos] == 0).mean() + (err[neg] == 0).mean()) if pos.any() and neg.any() else np.nan
    return dict(accuracy=1 - err.mean(), ece=ece(y, p),
                error_detection_auroc=auc(err, unc), aurc=risk.mean(),
                accuracy_at_80pct_coverage=1 - risk[k80 - 1],
                balanced_accuracy=bacc,
                majority_baseline_accuracy=max(y.mean(), 1 - y.mean()))   # always answer the commoner class


def fmt(v, lo=None, hi=None):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "n/a"
    if lo is None or hi is None or np.isnan(lo) or np.isnan(hi):
        return f"{v:.3f}"
    return f"{v:.3f} [{lo:.3f}, {hi:.3f}]"


def single_model_boot(O, B, key):
    """Mean AUC of the five single models on one away set, with a cluster-bootstrap interval.
    O has one row per (image, fold-model). Returns point, lo, hi, replicates, per-model AUCs."""
    if O.duplicated(["image_id", "fold"]).any():
        raise SystemExit("More than one prediction per image and fold: this script expects one seed. "
                         "Keep only one seed in out/preds before evaluating.")
    P = O.pivot(index="image_id", columns="fold", values="p_det")
    meta = O.groupby("image_id").agg(y=("y", "first"), g=("group_coarse", "first")).loc[P.index]
    y, g, M = meta.y.values, meta.g.values, P.values
    per_model = [auc(y, M[:, j]) for j in range(M.shape[1])]

    def fn(i):
        return float(np.nanmean([auc(y[i], M[i, j]) for j in range(M.shape[1])]))

    lo, hi, vals = boot_ci(g, fn, B, key)
    return float(np.nanmean(per_model)), lo, hi, vals, per_model


def unc_bootstrap(Cc, methods, B, key):
    """Cluster bootstrap for Table 3. For each replicate, pseudo-patients are resampled separately inside
    the in-source rows and inside the out-of-source rows (their groups never overlap). The metrics are then
    computed per model (fold) and averaged over the five models, exactly like the point estimates.
    Every method sees the SAME resamples, so differences between methods are paired.
    Returns (metric replicates per (method, role), source-shift replicates per method)."""
    rng = rng_for(key)
    roles = ("in_source", "out_of_source")
    D = {r: Cc[Cc.role == r].reset_index(drop=True) for r in roles}
    if any(len(D[r]) == 0 for r in roles):
        return None, None
    arr = {r: {c: D[r][c].values for c in UNC_COLS} for r in roles}
    fold_of = {r: D[r].fold.values for r in roles}
    gi = {r: group_index(D[r].group_coarse.values) for r in roles}
    folds = sorted(Cc.fold.unique())
    out = {(m, r): {c: [] for c in METRICS} for m in methods for r in roles}
    shift = {m: [] for m in methods}
    for _ in range(B):
        sel = {}
        for r in roles:
            pick = rng.integers(0, len(gi[r]), len(gi[r]))
            s = np.concatenate([gi[r][i] for i in pick])
            sel[r] = {f: s[fold_of[r][s] == f] for f in folds}
        for m, (pc, uc) in methods.items():
            acc = {r: [] for r in roles}
            sh = []
            for f in folds:
                for r in roles:
                    s = sel[r][f]
                    if len(s):
                        acc[r].append(unc_metrics(arr[r]["y"][s], arr[r][pc][s], arr[r][uc][s]))
                si, so = sel["in_source"][f], sel["out_of_source"][f]
                if len(si) and len(so):
                    u = np.concatenate([arr["in_source"][uc][si], arr["out_of_source"][uc][so]])
                    lab = np.concatenate([np.zeros(len(si)), np.ones(len(so))])
                    sh.append(auc(lab, u))
            for r in roles:
                for c in METRICS:
                    out[(m, r)][c].append(np.nanmean([x[c] for x in acc[r]]) if acc[r] else np.nan)
            shift[m].append(np.nanmean(sh) if sh else np.nan)
    return ({k: {c: np.asarray(v) for c, v in d.items()} for k, d in out.items()},
            {m: np.asarray(v) for m, v in shift.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=2000, help="bootstrap replicates for the AUC tables")
    ap.add_argument("--boot_unc", type=int, default=1000, help="bootstrap replicates for Table 3 (slower)")
    args = ap.parse_args()
    start_log("step6_evaluate")
    files = sorted(glob.glob(str(C.OUT / "preds" / "*.csv")))
    if not files:
        raise SystemExit("No prediction files. Run 05_run_all.py first.")
    P = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    if P.seed.nunique() > 1:
        raise SystemExit(f"Found several training seeds {sorted(P.seed.unique())} in out/preds. This script "
                         "expects one seed per fold; keep one seed or evaluate them in separate folders.")
    res = C.OUT / "results"
    res.mkdir(parents=True, exist_ok=True)
    md = ["# Results (generated by 06_evaluate.py, version 3)", "",
          "Intervals are 95% cluster-bootstrap intervals over test images (pseudo-patients resampled). "
          "They do not include training-run variation; there is one training seed per fold. "
          "ECE levels are shown without an interval, because ECE is biased upward when images are resampled; "
          "the paired ECE differences in Table 3b (where that bias cancels) do carry intervals.", ""]
    t1, t2, t3, t3d, bars, curves, hists, notes = [], [], [], [], [], {}, {}, {}

    for (task, arch), A in P.groupby(["task", "arch"]):
        print(f"[{task} / {arch}] Table 1 bootstraps (random vs grouped) ...", flush=True)
        neg_name, pos_name = ("normal", "tumor") if task == "tumor" else ("benign", "malignant")
        # table1_leakage.csv: random versus grouped split
        R = A[A.regime == "random"].drop_duplicates("image_id").set_index("image_id")
        G = A[A.regime == "grouped"].drop_duplicates("image_id").set_index("image_id")
        if len(R) and len(G):
            ids = R.index.intersection(G.index)
            R, G = R.loc[ids], G.loc[ids]
            y, pr, pg, grp, cen = R.y.values, R.p_det.values, G.p_det.values, R.group_coarse.values, R.center.values
            key = f"t1|{task}|{arch}"
            a_r, a_g = auc(y, pr), auc(y, pg)
            lo_r, hi_r, _ = boot_ci(grp, lambda i: auc(y[i], pr[i]), args.boot, key + "|random")
            lo_g, hi_g, _ = boot_ci(grp, lambda i: auc(y[i], pg[i]), args.boot, key + "|grouped")
            lo_d, hi_d, d = boot_ci(grp, lambda i: auc(y[i], pr[i]) - auc(y[i], pg[i]), args.boot, key + "|infl")
            t1.append(dict(task=task, arch=arch, n=len(ids), positives=int(y.sum()), negatives=int((y == 0).sum()),
                           auc_random=a_r, random_lo=lo_r, random_hi=hi_r,
                           auc_grouped=a_g, grouped_lo=lo_g, grouped_hi=hi_g, inflation=a_r - a_g,
                           inflation_lo=lo_d, inflation_hi=hi_d,
                           share_of_resamples_above_zero=float((d > 0).mean()) if len(d) else np.nan,
                           bacc_random=balanced_accuracy_score(y, pr >= 0.5),
                           bacc_grouped=balanced_accuracy_score(y, pg >= 0.5)))
            bars += [(task, arch, "Random\nsplit", a_r, lo_r, hi_r, BLUE),
                     (task, arch, "Grouped\nsplit", a_g, lo_g, hi_g, BLUE)]
            for c in sorted(R.center.unique()):
                m = cen == c
                ym, prm, pgm, gm = y[m], pr[m], pg[m], grp[m]
                k2 = f"{key}|c{c}"
                ar, ag = auc(ym, prm), auc(ym, pgm)
                l1, h1, _ = boot_ci(gm, lambda i: auc(ym[i], prm[i]), args.boot, k2 + "|random")
                l2, h2, _ = boot_ci(gm, lambda i: auc(ym[i], pgm[i]), args.boot, k2 + "|grouped")
                l3, h3, _ = boot_ci(gm, lambda i: auc(ym[i], prm[i]) - auc(ym[i], pgm[i]), args.boot, k2 + "|infl")
                t1.append(dict(task=task, arch=arch, n=int(m.sum()), positives=int(ym.sum()),
                               negatives=int((ym == 0).sum()), auc_random=ar, random_lo=l1, random_hi=h1,
                               auc_grouped=ag, grouped_lo=l2, grouped_hi=h2, inflation=ar - ag,
                               inflation_lo=l3, inflation_hi=h3, note=f"center {c} only"))

        # table2_source_shift.csv: train on center 1, test at home and on unseen sources
        Cc = A[A.regime == "c1"]
        if len(Cc):
            print(f"[{task} / {arch}] Table 2 bootstraps (center 1 vs unseen sources) ...", flush=True)
            key = f"t2|{task}|{arch}"
            IN = Cc[Cc.role == "in_source"].drop_duplicates("image_id")
            OUTS = Cc[Cc.role == "out_of_source"]
            y_in, p_in = IN.y.values, IN.p_det.values
            a_in = auc(y_in, p_in)
            lo, hi, b_in = boot_ci(IN.group_coarse.values, lambda i: auc(y_in[i], p_in[i]), args.boot, key + "|home")
            thr = np.quantile(p_in[y_in == 1], 0.10) if (y_in == 1).any() else 0.5   # 90% sensitivity at home
            sens = lambda y, p: float((p[y == 1] >= thr).mean()) if (y == 1).any() else np.nan
            spec = lambda y, p: float((p[y == 0] < thr).mean()) if (y == 0).any() else np.nan
            # per-fold home AUC next to the pooled one (pooling mixes five models' calibrations)
            home_per_fold = [auc(F.y.values, F.p_det.values) for _, F in IN.groupby("fold")]
            t2.append(dict(task=task, arch=arch, test_set="center 1 (held-out folds)", n=len(IN),
                           positives=int(y_in.sum()), negatives=int((y_in == 0).sum()), auc=a_in, auc_lo=lo, auc_hi=hi,
                           auc_per_fold_mean=float(np.nanmean(home_per_fold)),
                           sensitivity_at_home_threshold=sens(y_in, p_in),
                           specificity_at_home_threshold=spec(y_in, p_in)))
            bars.append((task, arch, "Center 1\n(home)", a_in, lo, hi, AQUA))
            for name, centers in (("center 2", [2]), ("center 3", [3]), ("centers 2+3", [2, 3])):
                O = OUTS[OUTS.center.isin(centers)]
                if not len(O):
                    continue
                k2 = f"{key}|{name}"
                s_pt, s_lo, s_hi, b_s, per_model = single_model_boot(O, args.boot, k2 + "|single")
                E = O.groupby("image_id").agg(y=("y", "first"), p=("p_det", "mean"),
                                              g=("group_coarse", "first")).reset_index()
                y_o, p_o = E.y.values, E.p.values
                a_o = auc(y_o, p_o)
                lo, hi, b_o = boot_ci(E.g.values, lambda i: auc(y_o[i], p_o[i]), args.boot, k2 + "|ens")
                dl_e, dh_e = diff_ci(b_in, b_o)
                dl_s, dh_s = diff_ci(b_in, b_s)
                # The cut-off comes from single-model predictions, so it is applied to single models (mean over the five).
                ss = [(sens(F.y.values, F.p_det.values), spec(F.y.values, F.p_det.values)) for _, F in O.groupby("fold")]
                t2.append(dict(task=task, arch=arch, test_set=name + " (never seen in training)", n=len(E),
                               positives=int(y_o.sum()), negatives=int((y_o == 0).sum()),
                               # main: mean of the five single-model AUCs
                               auc_single_model_mean=s_pt, auc_single_model_lo=s_lo, auc_single_model_hi=s_hi,
                               auc_single_model_sd=float(np.nanstd(per_model)),
                               drop_single_model=a_in - s_pt, drop_single_lo=dl_s, drop_single_hi=dh_s,
                               # secondary: average of the five models' probabilities
                               auc=a_o, auc_lo=lo, auc_hi=hi,
                               drop_vs_center1=a_in - a_o, drop_lo=dl_e, drop_hi=dh_e,
                               # main: mean over the five single models at the center-1 cut-off
                               sensitivity_at_home_threshold=float(np.nanmean([s for s, _ in ss])),
                               specificity_at_home_threshold=float(np.nanmean([s for _, s in ss])),
                               # secondary: the five-model average at the same cut-off
                               sensitivity_ensemble_at_home_threshold=sens(y_o, p_o),
                               specificity_ensemble_at_home_threshold=spec(y_o, p_o)))
                bars.append((task, arch, f"{name.capitalize()}\n(unseen)", s_pt, s_lo, s_hi, ORANGE))
                if task == "tumor" and name == "center 3":
                    notes[(task, arch)] = f"Center 3: only {int((y_o == 0).sum())} normal images"

            # table3_uncertainty.csv: uncertainty under source shift
            methods = {BASELINE: ("p_det", "unc_det"),
                       "Monte Carlo dropout (predictive entropy)": ("p_mc", "unc_mc"),
                       "Monte Carlo dropout (mutual information)": ("p_mc", "mi_mc")}
            print(f"[{task} / {arch}] Table 3 bootstraps (uncertainty; the slowest part) ...", flush=True)
            U, S = unc_bootstrap(Cc, methods, args.boot_unc, f"t3|{task}|{arch}")
            points = {}
            for mname, (pc, uc) in methods.items():
                rows = {"in_source": [], "out_of_source": []}
                ood, ood_cls = [], {0: [], 1: []}
                for _, F in Cc.groupby("fold"):
                    for role in rows:
                        g = F[F.role == role]
                        if len(g):
                            rows[role].append(unc_metrics(g.y, g[pc], g[uc]))
                    if F.role.nunique() == 2:
                        ood.append(auc((F.role == "out_of_source").astype(int), F[uc]))
                        # the same detection inside each true class, so a different class mix per source cannot cause the result
                        for cls, Fc in F.groupby("y"):
                            if Fc.role.nunique() == 2:
                                ood_cls[int(cls)].append(auc((Fc.role == "out_of_source").astype(int), Fc[uc]))
                for role, lst in rows.items():
                    if not lst:
                        continue
                    M = pd.DataFrame(lst)
                    row = dict(task=task, arch=arch, method=mname, test_set=role)
                    for col in M.columns:
                        row[col] = M[col].mean()
                        row[col + "_sd"] = M[col].std(ddof=0)
                        if U is not None and col in METRICS:     # the majority baseline is a fixed share: no interval
                            if col == "ece":      # no level interval for ECE: it is biased upward under resampling (see header)
                                row[col + "_lo"] = row[col + "_hi"] = np.nan
                            else:
                                row[col + "_lo"], row[col + "_hi"] = ci(U[(mname, role)][col])
                    row["mean_uncertainty"] = float(Cc[Cc.role == role][uc].mean())
                    if role == "out_of_source" and ood:
                        row["source_shift_detection_auroc"] = float(np.nanmean(ood))
                        row["source_shift_detection_auroc_sd"] = float(np.nanstd(ood))
                        if S is not None:
                            row["source_shift_detection_auroc_lo"], row["source_shift_detection_auroc_hi"] = ci(S[mname])
                        row["source_shift_detection_auroc_within_negatives"] = float(np.nanmean(ood_cls[0]))
                        row["source_shift_detection_auroc_within_positives"] = float(np.nanmean(ood_cls[1]))
                    points[(mname, role)] = row
                    t3.append(row)
                for role in rows:
                    g = Cc[Cc.role == role]
                    if len(g):
                        curves[(task, arch, mname, role)] = risk_coverage(g.y, g[pc], g[uc])
            # paired differences: each Monte Carlo method minus the single ordinary pass, same resamples
            if U is not None:
                for mname in methods:
                    if mname == BASELINE:
                        continue
                    for role in ("in_source", "out_of_source"):
                        for col in PAIRED_METRICS:
                            pm, pb = points.get((mname, role)), points.get((BASELINE, role))
                            if pm is None or pb is None:
                                continue
                            d = U[(mname, role)][col] - U[(BASELINE, role)][col]
                            lo_, hi_ = ci(d)
                            t3d.append(dict(task=task, arch=arch, comparison=f"{mname} minus {BASELINE}",
                                            test_set=role, metric=col, difference=pm[col] - pb[col],
                                            lo=lo_, hi=hi_, verdict=verdict(lo_, hi_),
                                            lower_is_better=col in LOWER_IS_BETTER))
                    pm, pb = points.get((mname, "out_of_source")), points.get((BASELINE, "out_of_source"))
                    if pm is not None and pb is not None and "source_shift_detection_auroc" in pm:
                        lo_, hi_ = ci(S[mname] - S[BASELINE])
                        t3d.append(dict(task=task, arch=arch, comparison=f"{mname} minus {BASELINE}",
                                        test_set="out_of_source", metric="source_shift_detection_auroc",
                                        difference=pm["source_shift_detection_auroc"] - pb["source_shift_detection_auroc"],
                                        lo=lo_, hi=hi_, verdict=verdict(lo_, hi_), lower_is_better=False))
            hists[(task, arch)] = {int(c): g.unc_mc.values for c, g in Cc.groupby("center")}

    T1, T2, T3, T3D = pd.DataFrame(t1), pd.DataFrame(t2), pd.DataFrame(t3), pd.DataFrame(t3d)
    T1.to_csv(res / "table1_leakage.csv", index=False)
    T2.to_csv(res / "table2_source_shift.csv", index=False)
    T3.to_csv(res / "table3_uncertainty.csv", index=False)
    T3D.to_csv(res / "table3_paired_differences.csv", index=False)

    print("Writing tables and figures ...", flush=True)
    md += ["## Table 1. Random split versus grouped split (AUC, 95% bootstrap interval)", ""]
    for r in t1:
        neg_name, pos_name = ("normal", "tumor") if r["task"] == "tumor" else ("benign", "malignant")
        counts = f"{r['negatives']} {neg_name}, {r['positives']} {pos_name}"
        line = (f"random {fmt(r['auc_random'], r['random_lo'], r['random_hi'])}, grouped "
                f"{fmt(r['auc_grouped'], r['grouped_lo'], r['grouped_hi'])}, inflation "
                f"{fmt(r['inflation'], r['inflation_lo'], r['inflation_hi'])}: "
                f"{verdict(r['inflation_lo'], r['inflation_hi'])}")
        if isinstance(r.get("note"), str):
            extra = ""
            if r["task"] == "tumor" and r["note"].startswith("center 3"):
                extra = f" NOTE: center 3 has only {r['negatives']} normal images."
            md.append(f"- {r['task']} / {r['arch']} / {r['note']} (n={r['n']}; {counts}): {line}.{extra}")
        else:
            md.append(f"- **{r['task']} / {r['arch']}** (n={r['n']}; {counts}): {line}.")
    md += ["", "## Table 2. Trained on center 1 only", "",
           "Primary away number = mean AUC of the five single center-1 models. "
           "The five-model average is secondary. Home = pooled held-out center-1 folds (one model per image). "
           "Sensitivity and specificity use the threshold fixed on center 1 (90% sensitivity at home by construction). "
           "On unseen sources they are the mean over the five single models (version 3); the five-model average at "
           "the same threshold is secondary. Version 2 reported only the five-model average, which understated "
           "specificity.", ""]
    for r in t2:
        head = f"- {r['task']} / {r['arch']} / {r['test_set']} (n={r['n']}, positives={r['positives']})"
        tail = (f"; at the center-1 threshold: sensitivity {fmt(r['sensitivity_at_home_threshold'])}, "
                f"specificity {fmt(r['specificity_at_home_threshold'])}")
        if not pd.isna(r.get("specificity_ensemble_at_home_threshold", np.nan)):
            tail += (f" (single-model mean; five-model average: sensitivity "
                     f"{fmt(r['sensitivity_ensemble_at_home_threshold'])}, specificity "
                     f"{fmt(r['specificity_ensemble_at_home_threshold'])})")
        if not pd.isna(r.get("auc_per_fold_mean", np.nan)):
            tail += (f"; mean of the five per-fold AUCs {fmt(r['auc_per_fold_mean'])} "
                     f"(the drops below use the pooled AUC)")
        if "auc_single_model_mean" in r and not pd.isna(r.get("auc_single_model_mean", np.nan)):
            body = (f": PRIMARY single-model mean AUC "
                    f"{fmt(r['auc_single_model_mean'], r['auc_single_model_lo'], r['auc_single_model_hi'])} "
                    f"(sd across the five models {fmt(r['auc_single_model_sd'])}), drop vs center 1 "
                    f"{fmt(r['drop_single_model'], r['drop_single_lo'], r['drop_single_hi'])}: "
                    f"{verdict(r['drop_single_lo'], r['drop_single_hi'])}. Secondary five-model-average AUC "
                    f"{fmt(r['auc'], r['auc_lo'], r['auc_hi'])}, drop "
                    f"{fmt(r['drop_vs_center1'], r['drop_lo'], r['drop_hi'])}")
        else:
            body = f": AUC {fmt(r['auc'], r['auc_lo'], r['auc_hi'])}"
        note = ""
        if r["task"] == "tumor" and r["test_set"].startswith("center 3"):
            note = f" NOTE: center 3 has only {r['negatives']} normal images."
        elif r["task"] == "tumor" and r["test_set"].startswith("centers 2+3"):
            note = " (includes center 3, which has only 27 normal images)."
        md.append(head + body + tail + "." + note)
    md += ["", "## Table 3. Uncertainty (mean over the five center-1 models, 95% bootstrap interval)", "",
           "Accuracy, balanced accuracy and coverage use the 0.5 threshold. The always-majority baseline is the "
           "accuracy of always answering the commoner class of that test set; compare accuracy with it before "
           "claiming anything.", ""]
    for r in t3:
        def mm(col):
            return fmt(r[col], r.get(col + "_lo"), r.get(col + "_hi"))
        s = (f"- {r['task']} / {r['arch']} / {r['method']} / {r['test_set']}: accuracy {mm('accuracy')} "
             f"(always-majority baseline {fmt(r['majority_baseline_accuracy'])}), "
             f"balanced accuracy {mm('balanced_accuracy')}, "
             f"ECE {mm('ece')}, error-detection AUROC {mm('error_detection_auroc')}, "
             f"AURC {mm('aurc')}, accuracy at 80% coverage {mm('accuracy_at_80pct_coverage')}")
        if "source_shift_detection_auroc" in r and not pd.isna(r.get("source_shift_detection_auroc", np.nan)):
            s += (f", source-shift detection AUROC "
                  f"{fmt(r['source_shift_detection_auroc'], r.get('source_shift_detection_auroc_lo'), r.get('source_shift_detection_auroc_hi'))}"
                  f" (within class, no interval: negatives {fmt(r['source_shift_detection_auroc_within_negatives'])}, "
                  f"positives {fmt(r['source_shift_detection_auroc_within_positives'])})")
        md.append(s)
    md += ["", "## Table 3b. Monte Carlo dropout minus one ordinary pass (paired, same resamples)", "",
           "For ECE and AURC lower is better; for the other metrics higher is better.", ""]
    for r in t3d:
        md.append(f"- {r['task']} / {r['arch']} / {r['test_set']} / {r['metric']}: "
                  f"{r['comparison'].split(' minus ')[0]} minus one pass = "
                  f"{fmt(r['difference'], r['lo'], r['hi'])}: {r['verdict']}")
    (res / "results.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    make_figures(res, bars, curves, hists, notes)
    print("\n".join(md))
    print(f"\nWrote tables and figures to {res}")


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c9c8c2")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color="#e9e8e3", linewidth=0.8)
    ax.set_axisbelow(True)


NET_NAMES = {"resnet18": "ResNet18", "densenet121": "DenseNet121"}
TASK_NAMES = {"tumor": "Tumor vs normal", "malig": "Malignant vs benign"}


def make_grid(plt, combos, w, h):
    """One panel per (task, network). Columns = tasks (tumor first), rows = networks (ResNet18 first).
    Returns the figure, {(task, arch): axis}, the number of rows and a helper telling whether an axis is in
    the first column (only those get a y-axis label)."""
    archs = sorted({a for _, a in combos}, key=lambda a: (a != "resnet18", a))
    tasks = sorted({t for t, _ in combos}, key=lambda t: (t != "tumor", t))
    fig, axes = plt.subplots(len(archs), len(tasks), figsize=(w * len(tasks), h * len(archs)), squeeze=False)
    pos = {(t, a): axes[i][j] for i, a in enumerate(archs) for j, t in enumerate(tasks)}
    used = {id(ax) for ax in pos.values()}
    for ax in axes.ravel():
        if id(ax) not in used:
            ax.axis("off")
    first_col = {id(axes[i][0]) for i in range(len(archs))}
    return fig, pos, len(archs), first_col


def panel_title(t, a):
    return f"{TASK_NAMES.get(t, t)} ({NET_NAMES.get(a, a)})"


def make_figures(res, bars, curves, hists, notes):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    combos = sorted({(t, a) for t, a, *_ in bars})
    if combos:
        fig, pos, nr, first = make_grid(plt, combos, 7.6, 4.8)
        lows = [r[4] for r in bars if not np.isnan(r[4])]
        floor = min(0.5, np.floor(min(lows) * 10) / 10) if lows else 0.5
        for (t, a), ax in pos.items():
            rows = [b for b in bars if b[0] == t and b[1] == a]
            x = np.arange(len(rows))
            vals = np.array([r[3] for r in rows])
            lo = np.array([r[3] - r[4] if not np.isnan(r[4]) else 0 for r in rows])
            hi = np.array([r[5] - r[3] if not np.isnan(r[5]) else 0 for r in rows])
            ax.bar(x, vals - 0.5, bottom=0.5, width=0.62, color=[r[6] for r in rows], edgecolor="white", linewidth=2)
            ax.axhline(0.5, color=MUTED, linewidth=1)
            ax.errorbar(x, vals, yerr=[lo, hi], fmt="none", ecolor=INK, elinewidth=1.2, capsize=3)
            for xi, v, h in zip(x, vals, hi):
                ax.text(xi, min(v + h + 0.012, 1.03), f"{v:.3f}", ha="center", va="bottom", fontsize=9, color=INK)
            ax.set_xticks(x)
            ax.set_xticklabels([r[2] for r in rows], fontsize=8.5)
            ax.set_ylim(floor - (0.02 if floor < 0.5 else 0), 1.06)
            if id(ax) in first:
                ax.set_ylabel("AUC (bars start at the 0.5 chance level)", color=MUTED, fontsize=9)
            ax.set_title(panel_title(t, a), fontsize=11, color=INK, loc="left")
            if (t, a) in notes:
                ax.text(0.99, 0.985, notes[(t, a)], transform=ax.transAxes, ha="right", va="top",
                        fontsize=8, color=MUTED)
            style(ax)
        fig.legend(handles=[Patch(color=BLUE, label="Trained and tested on all sources"),
                            Patch(color=AQUA, label="Trained on center 1, tested at home"),
                            Patch(color=ORANGE, label="Trained on center 1, tested on an unseen source")],
                   loc="lower center", bbox_to_anchor=(0.5, 0.045 / nr), ncol=3, frameon=False, fontsize=9)
        fig.text(0.5, 0.008 / nr, "Unseen-source bars: mean AUC of the five single center-1 models. Error bars: 95% "
                 "cluster-bootstrap intervals over test images only; one training seed. Random and grouped bars "
                 "exist only for networks that ran those splits.", ha="center", fontsize=8, color=MUTED)
        fig.tight_layout(rect=(0, 0.11 / nr, 1, 1))
        fig.savefig(res / "fig1_auc_by_regime.png", dpi=200)
        plt.close(fig)

    combos = sorted({(t, a) for t, a, _, _ in curves})
    if combos:
        fig, pos, nr, first = make_grid(plt, combos, 6.2, 4.2)
        ymax = max(r[cov >= 0.2].max() for cov, r in curves.values())
        for (t, a), ax in pos.items():
            for (tt, aa, m, role), (cov, risk) in curves.items():
                if (tt, aa) != (t, a) or "mutual" in m:
                    continue
                keep = cov >= 0.2
                ax.plot(cov[keep], risk[keep], color=AQUA if role == "in_source" else ORANGE, linewidth=2,
                        linestyle="-" if "Monte" in m else "--",
                        label=f"{'Center 1' if role == 'in_source' else 'Unseen sources'}, "
                              f"{'Monte Carlo dropout' if 'Monte' in m else 'one pass'}")
            ax.set_xlabel("Share of cases the model is allowed to answer (most certain first)", color=MUTED, fontsize=9)
            if id(ax) in first:
                ax.set_ylabel("Error rate among answered cases", color=MUTED, fontsize=9)
            ax.set_title(panel_title(t, a), fontsize=11, color=INK, loc="left")
            ax.set_ylim(0, ymax * 1.05)
            style(ax)
        h, l = next(iter(pos.values())).get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.035 / nr), ncol=4, frameon=False, fontsize=9)
        fig.text(0.5, 0.006 / nr, "Curves pool the predictions of the five center-1 models (each unseen image "
                 "appears five times). Coverage below 20% is not shown. No intervals are drawn.",
                 ha="center", fontsize=8, color=MUTED)
        fig.tight_layout(rect=(0, 0.09 / nr, 1, 1))
        fig.savefig(res / "fig2_risk_coverage.png", dpi=200)
        plt.close(fig)

    if hists:
        colors = {1: AQUA, 2: ORANGE, 3: BLUE}
        edges = np.linspace(0, np.log(2), 21)
        ymax = max(np.histogram(v, bins=edges, weights=np.ones_like(v) / max(1, len(v)))[0].max()
                   for by_c in hists.values() for v in by_c.values())
        fig, pos, nr, first = make_grid(plt, sorted(hists), 6.2, 4.2)
        for (t, a), ax in pos.items():
            for c, v in sorted(hists[(t, a)].items()):
                w = np.ones_like(v) / max(1, len(v))
                ax.hist(v, bins=edges, weights=w, histtype="step", linewidth=2, color=colors.get(c, INK),
                        linestyle={1: "-", 2: "--", 3: ":"}.get(c, "-"),
                        label=f"Center {c}{' (training source, held-out folds)' if c == 1 else ' (unseen)'}, "
                              f"mean {v.mean():.3f}")
            ax.set_xlabel("Monte Carlo dropout uncertainty (predictive entropy, max 0.693)", color=MUTED, fontsize=9)
            if id(ax) in first:
                ax.set_ylabel("Share of images", color=MUTED, fontsize=9)
            ax.set_title(panel_title(t, a), fontsize=11, color=INK, loc="left")
            ax.set_ylim(0, ymax * 1.08)
            ax.legend(frameon=False, fontsize=8, loc="upper center")
            style(ax)
        fig.text(0.5, 0.006 / nr, "Unseen sources pool the five models' predictions (each unseen image appears "
                 "five times). Shares are normalised within each source.", ha="center", fontsize=8, color=MUTED)
        fig.tight_layout(rect=(0, 0.04 / nr, 1, 1))
        fig.savefig(res / "fig3_uncertainty_by_source.png", dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    main()
