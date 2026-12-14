"""Who and what is in each source, and a check of whether the younger age of the unseen sources explains the
drop in specificity.

    python 10_sources.py

Writes source_description.csv (one row per center: labels, age, view, region, image size, storage mode) and
age_check.csv (center-1 models at the center-1 threshold, split by age under 18 versus 18 and over).
Needs meta.csv, sizes.csv, out/preds and the dataset images (only to read their storage mode). No GPU.
"""
import glob
import numpy as np
import pandas as pd
from PIL import Image
import config as C
from common import load_meta, start_log


def main():
    start_log("step10_sources")
    m = load_meta()
    s = pd.read_csv(C.OUT / "sizes.csv")
    m = m.merge(s, on="image_id")
    lookup = {}

    def mode(iid):
        p = C.DATA / "images" / iid
        if not p.exists():
            if not lookup:
                lookup.update({q.name: q for q in C.DATA.rglob("*.jp*g")})
            p = lookup[iid]
        return Image.open(p).mode

    m["stored_rgb"] = [mode(i) == "RGB" for i in m.image_id]
    m["child"] = m.age < 18
    rows = []
    for c, g in m.groupby("center"):
        r = dict(center=c, n=len(g), normal=int((g.cls3 == 0).sum()), benign=int((g.cls3 == 1).sum()),
                 malignant=int((g.cls3 == 2).sum()), age_median=float(g.age.median()),
                 share_under_18=float(g.child.mean()))
        for k, name in ((0, "normal"), (1, "benign"), (2, "malignant")):
            r[f"age_median_{name}"] = float(g.age[g.cls3 == k].median())
        for col in ("view", "region"):
            for v, share in g[col].value_counts(normalize=True).items():
                r[f"{col}_{v}"] = float(share)
        r.update(width_median=float(g.width.median()), height_median=float(g.height.median()),
                 file_kb_median=float(g.bytes.median() / 1024), share_stored_rgb=float(g.stored_rgb.mean()))
        rows.append(r)
    desc = pd.DataFrame(rows)
    desc.to_csv(C.OUT / "source_description.csv", index=False)

    # Age check: same cut-off and per-model averaging as Table 2, split by age group
    P = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(C.OUT / "preds" / "*_c1_*.csv")))], ignore_index=True)
    P = P.merge(m[["image_id", "child"]], on="image_id")
    out = []
    for (task, arch), g in P.groupby(["task", "arch"]):
        h = g[g.role == "in_source"]
        thr = np.quantile(h.p_det[h.y == 1], 0.10)
        for (role, child), x in g.groupby(["role", "child"]):
            per = [((f.p_det[f.y == 1] >= thr).mean() if (f.y == 1).any() else np.nan,
                    (f.p_det[f.y == 0] < thr).mean() if (f.y == 0).any() else np.nan) for _, f in x.groupby("fold")]
            out.append(dict(task=task, arch=arch, test_set=role, age_group="under 18" if child else "18 and over",
                            positives=int(x[x.y == 1].image_id.nunique()), negatives=int(x[x.y == 0].image_id.nunique()),
                            sensitivity=float(np.nanmean([a for a, _ in per])),
                            specificity=float(np.nanmean([b for _, b in per])),
                            mean_p_positive_on_negatives=float(x.p_det[x.y == 0].mean())))
    age = pd.DataFrame(out)
    age.to_csv(C.OUT / "age_check.csv", index=False)
    pd.set_option("display.width", 200)
    print("Per-source description:\n" + desc.round(3).T.to_string())
    print("\nAge check (center-1 threshold; mean over the five center-1 models):\n" + age.round(3).to_string(index=False))
    print(f"\nWrote source_description.csv and age_check.csv in {C.OUT}")


if __name__ == "__main__":
    main()
