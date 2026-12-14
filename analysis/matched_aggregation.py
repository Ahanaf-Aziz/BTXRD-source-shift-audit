"""Matched per-model aggregation for RQ3. No retraining.

    python matched_aggregation.py <out_dir>

For each task and network of the c1 regime, model k is scored on its own held-out C1 fold (home) and on all C2+C3
images (unseen). The matched drop is the mean over the five models of (home AUC - unseen AUC), so home and unseen are
aggregated the same way; Table 2 pools the five home folds instead. The point estimates and per-model drops reproduce
out/matched_aggregation.json exactly. The 95% interval is a cluster bootstrap over pseudo-patients (1,000 replicates,
seed 2027) whose draws differ from the original run, so its bounds can differ in the third decimal.
Writes <out_dir>/matched_aggregation_check.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score as auc

OUT = Path(sys.argv[1])
P = OUT / "preds"
rng = np.random.default_rng(2027)
saved = json.loads((OUT / "matched_aggregation.json").read_text())
res = {}
for task in ("tumor", "malig"):
    for arch in ("resnet18", "densenet121"):
        D = [pd.read_csv(P / f"{task}_c1_{arch}_s2027_f{k}.csv") for k in range(5)]
        H = [d[d.role == "in_source"] for d in D]
        U = [d[d.role == "out_of_source"] for d in D]
        home = [auc(h.y, h.p_det) for h in H]
        unseen = [auc(u.y, u.p_det) for u in U]
        drops = [a - b for a, b in zip(home, unseen)]
        # cluster bootstrap over pseudo-patient groups (home and unseen groups never overlap)
        groups = pd.concat([pd.concat(H).group_coarse, U[0].group_coarse]).unique()
        boot = []
        for _ in range(1000):
            pick = pd.Series(rng.choice(groups, size=len(groups), replace=True)).value_counts()
            vals = []
            for h, u in zip(H, U):
                w_h = h.group_coarse.map(pick).fillna(0).astype(int).values
                w_u = u.group_coarse.map(pick).fillna(0).astype(int).values
                yh, ph = np.repeat(h.y.values, w_h), np.repeat(h.p_det.values, w_h)
                yu, pu = np.repeat(u.y.values, w_u), np.repeat(u.p_det.values, w_u)
                if len(np.unique(yh)) < 2 or len(np.unique(yu)) < 2:
                    break
                vals.append(auc(yh, ph) - auc(yu, pu))
            if len(vals) == 5:
                boot.append(float(np.mean(vals)))
        key = f"{task}_{arch}"
        res[key] = dict(matched_drop=float(np.mean(drops)), lo=float(np.percentile(boot, 2.5)),
                        hi=float(np.percentile(boot, 97.5)), home_mean=float(np.mean(home)),
                        unseen_mean=float(np.mean(unseen)), per_model_drops=[round(x, 4) for x in drops],
                        saved_matched_drop=saved[key]["matched_drop"], saved_lo=saved[key]["lo"],
                        saved_hi=saved[key]["hi"], saved_per_model_drops=saved[key]["per_model_drops"])
        print(f"{key}: drop {np.mean(drops):.4f} (saved {saved[key]['matched_drop']:.4f}) "
              f"[{res[key]['lo']:.3f}, {res[key]['hi']:.3f}] (saved [{saved[key]['lo']:.3f}, {saved[key]['hi']:.3f}]) "
              f"per-model {res[key]['per_model_drops']} (saved {saved[key]['per_model_drops']})")
(OUT / "matched_aggregation_check.json").write_text(json.dumps(res, indent=1))
