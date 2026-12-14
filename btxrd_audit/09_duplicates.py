"""Exact duplicate files and near-duplicate images in BTXRD, and their effect on the results.

    python 09_duplicates.py

Needs the dataset images (exact check), out/cache (near check) and out/preds (effect on AUC). No GPU.
Writes duplicates.csv (one row per pair of byte-identical files), near_duplicates.csv and duplicates_report.json.

Near duplicates: Pearson correlation >= 0.98 between 32x32 versions of the image content (black padding removed).
This is a coarse screen. A match does not prove that two images show the same patient, and a miss does not
prove they do not.
"""
import glob
import hashlib
import itertools
import json
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score
import config as C
from common import cache_path, load_splits, start_log

NEAR_R = 0.98


def image_path(image_id, lookup):
    p = C.DATA / "images" / image_id
    if p.exists():
        return p
    if not lookup:
        lookup.update({q.name: q for q in C.DATA.rglob("*.jp*g")})
    return lookup[image_id]


def pair_row(df, a, b):
    ra, rb = df.loc[a], df.loc[b]
    return dict(image_a=a, image_b=b, center_a=int(ra.center), center_b=int(rb.center),
                cross_center=bool(ra.center != rb.center),
                label_a=int(ra.cls3), label_b=int(rb.cls3), label_conflict=bool(ra.cls3 != rb.cls3),
                same_pseudo_patient_group=bool(ra.group_coarse == rb.group_coarse),
                split_by_random_folds=bool(ra.random_fold != rb.random_fold),
                split_by_grouped_folds=bool(ra.grouped_fold != rb.grouped_fold),
                split_by_c1_folds=bool(ra.c1_fold != rb.c1_fold and ra.c1_fold >= 0 and rb.c1_fold >= 0),
                split_by_official=bool({ra.official, rb.official} == {"train", "val"}))


def summary(pairs):
    return {"pairs": len(pairs),
            "images": int(len(set(pairs.image_a) | set(pairs.image_b))) if len(pairs) else 0,
            **{c: int(pairs[c].sum()) for c in pairs.columns if pairs[c].dtype == bool}}


def main():
    start_log("step9_duplicates")
    df = load_splits().set_index("image_id")
    sizes = pd.read_csv(C.OUT / "sizes.csv").set_index("image_id")
    labels = "cls3: 0 normal, 1 benign, 2 malignant"

    by_hash, lookup = {}, {}
    for iid in df.index:
        by_hash.setdefault(hashlib.md5(image_path(iid, lookup).read_bytes()).hexdigest(), []).append(iid)
    exact = pd.DataFrame([pair_row(df, a, b) for ids in by_hash.values() if len(ids) > 1
                          for a, b in itertools.combinations(sorted(ids), 2)])
    exact.to_csv(C.OUT / "duplicates.csv", index=False)

    X = []
    for iid in df.index:
        r = sizes.loc[iid]
        w, h = round(r.width * r.scale), round(r.height * r.scale)
        img = Image.open(cache_path(iid)).convert("L").crop((r.pad_x, r.pad_y, r.pad_x + w, r.pad_y + h))
        a = np.asarray(img.resize((32, 32), Image.BILINEAR), dtype=np.float32).ravel()
        X.append((a - a.mean()) / (a.std() + 1e-6))
    X = np.stack(X) / np.sqrt(X[0].size)
    corr = X @ X.T
    ids = list(df.index)
    ii, jj = np.where(np.triu(corr >= NEAR_R, 1))
    near = pd.DataFrame([dict(pair_row(df, ids[i], ids[j]), r=float(corr[i, j])) for i, j in zip(ii, jj)])
    exact_set = set(zip(exact.image_a, exact.image_b)) if len(exact) else set()
    near["exact_duplicate"] = [(a, b) in exact_set for a, b in zip(near.image_a, near.image_b)] if len(near) else []
    near.to_csv(C.OUT / "near_duplicates.csv", index=False)

    # Effect on the AUCs: drop every image with an exact duplicate from the test sets (no retraining)
    P = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(C.OUT / "preds" / "*.csv")))], ignore_index=True)
    drop = set(exact.image_a) | set(exact.image_b) if len(exact) else set()
    effect = []
    for (task, arch, regime, role), g in P.groupby(["task", "arch", "regime", "role"]):
        k = g[~g.image_id.isin(drop)]
        if role == "out_of_source":       # one AUC per model, averaged, as in Table 2
            f = lambda d: float(np.mean([roc_auc_score(x.y, x.p_det) for _, x in d.groupby("fold")]))
        else:
            f = lambda d: float(roc_auc_score(d.y, d.p_det))
        a_all, a_k = f(g), f(k)
        effect.append(dict(task=task, arch=arch, regime=regime, role=role, n_all=int(g.image_id.nunique()),
                           n_without=int(k.image_id.nunique()), auc_all=a_all, auc_without_duplicates=a_k,
                           change=a_k - a_all))
    effect = pd.DataFrame(effect)

    report = {"labels": labels, "exact_duplicates": summary(exact),
              f"near_duplicates_r{NEAR_R}": summary(near),
              f"near_duplicates_r{NEAR_R}_not_exact": summary(near[~near.exact_duplicate]) if len(near) else {},
              "auc_effect_of_removing_exact_duplicates": {
                  "largest_absolute_change": float(effect.change.abs().max()),
                  "rows": effect.round(4).to_dict("records")}}
    (C.OUT / "duplicates_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "auc_effect_of_removing_exact_duplicates"}, indent=2))
    print("\nExact duplicate pairs (" + labels + "):\n" + exact.to_string(index=False))
    print("\nAUC with the exact duplicates removed from the test sets:\n" + effect.round(4).to_string(index=False))
    print(f"\nWrote duplicates.csv, near_duplicates.csv and duplicates_report.json in {C.OUT}")


if __name__ == "__main__":
    main()
