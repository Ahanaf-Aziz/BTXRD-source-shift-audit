"""Build the three split regimes (random, grouped, c1) and measure how leaky the usual random split is.

    python 01_make_splits.py [--official_dir "path/to/classification task/Distribution"]

Writes splits.csv and leakage_report.json.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
import config as C
from common import load_meta, start_log


def shared_group_rate(df, test_mask, group_col):
    """Share of test images that have at least one pseudo-patient relative in the training side."""
    train_groups = set(df.loc[~test_mask, group_col])
    return float(df.loc[test_mask, group_col].isin(train_groups).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--official_dir", default=None,
                    help="folder with the dataset authors' train.xlsx and val.xlsx (from their GitHub)")
    args = ap.parse_args()
    start_log("step2_splits")
    df = load_meta()
    n = len(df)
    out = pd.DataFrame({"image_id": df.image_id})
    report = {"n_images": n}

    # 1. Random image-level folds
    strata = df.cls3.astype(str) + "_" + df.center.astype(str)
    fold = np.zeros(n, int)
    for k, (_, te) in enumerate(StratifiedKFold(C.N_FOLDS, shuffle=True, random_state=C.SEED).split(df, strata)):
        fold[te] = k
    out["random_fold"] = fold

    # 2. Grouped folds: each pseudo-patient stays on one side
    fold = np.zeros(n, int)
    sgkf = StratifiedGroupKFold(C.N_FOLDS, shuffle=True, random_state=C.SEED)
    for k, (_, te) in enumerate(sgkf.split(df, df.cls3, groups=df.group_coarse)):
        fold[te] = k
    out["grouped_fold"] = fold

    # 3. Center 1 only, grouped; centers 2 and 3 get -1 (never trained on)
    fold = np.full(n, -1)
    c1 = np.where(df.center.values == 1)[0]
    for k, (_, te) in enumerate(sgkf.split(df.iloc[c1], df.cls3.iloc[c1], groups=df.group_coarse.iloc[c1])):
        fold[c1[te]] = k
    out["c1_fold"] = fold

    for col in ("group_coarse", "group_fine"):
        sizes = df.groupby(col).size()
        report[col] = {
            "n_groups": int(len(sizes)),
            "groups_with_2plus_images": int((sizes > 1).sum()),
            "images_in_2plus_groups": int(sizes[sizes > 1].sum()),
            "largest_group": int(sizes.max()),
        }
    multi_view = df.groupby("group_fine")["view"].nunique()
    report["fine_groups_with_2plus_views"] = int((multi_view > 1).sum())

    for col in ("group_coarse", "group_fine"):
        rates = [shared_group_rate(df, out.random_fold.values == k, col) for k in range(C.N_FOLDS)]
        report[f"random_split_test_images_sharing_{col}"] = {"mean": float(np.mean(rates)), "per_fold": rates}
        rates = [shared_group_rate(df, out.grouped_fold.values == k, col) for k in range(C.N_FOLDS)]
        report[f"grouped_split_test_images_sharing_{col}"] = {"mean": float(np.mean(rates))}

    out["official"] = "unknown"
    if args.official_dir:
        d = Path(args.official_dir)
        # Match on the file name without extension: the authors' lists use .jpeg, but 27 center-3 normals
        # are named .jpg in dataset.xlsx.
        stem = out.image_id.map(lambda s: Path(str(s)).stem)
        for name in ("train", "val"):
            ids = pd.read_excel(d / f"{name}.xlsx").iloc[:, 0].astype(str)
            out.loc[stem.isin({Path(i).stem for i in ids}), "official"] = name
        known = out.official != "unknown"
        val = (out.official == "val").values
        report["official_split"] = {
            "train": int((out.official == "train").sum()), "val": int(val.sum()),
            "unmatched": int((~known).sum()),
            "val_images_sharing_group_coarse": shared_group_rate(df[known.values], val[known.values], "group_coarse"),
            "val_images_sharing_group_fine": shared_group_rate(df[known.values], val[known.values], "group_fine"),
        }

    prev = df.groupby("center").tumor.mean()
    score = df.center.map(prev).values
    report["label_from_source"] = {
        "tumor_rate_by_center": {int(k): float(v) for k, v in prev.items()},
        "tumor_auc_using_only_center": float(roc_auc_score(df.tumor, score)),
        "tumor_accuracy_using_only_center": float(((score > 0.5).astype(int) == df.tumor).mean()),
    }
    t = df[df.tumor == 1]
    prev_m = t.groupby("center").malignant.mean()
    report["label_from_source"]["malignant_rate_by_center"] = {int(k): float(v) for k, v in prev_m.items()}
    report["label_from_source"]["malignant_auc_using_only_center"] = float(
        roc_auc_score(t.malignant, t.center.map(prev_m).values))

    out.to_csv(C.OUT / "splits.csv", index=False)
    (C.OUT / "leakage_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"\nWrote {C.OUT / 'splits.csv'} and leakage_report.json")


if __name__ == "__main__":
    main()
