"""Source probe: tests whether a simple model can tell which source an image came from, even with the lesion hidden
or from a thumbnail. If it can, the sources differ in ways unrelated to tumors, and a tumor model can lean on that.

    python 03_source_probe.py                      # all conditions, with 95% intervals
    python 03_source_probe.py --only shape         # quick version, no deep network
    python 03_source_probe.py --compare_only       # only the paired comparisons between conditions
    python 03_source_probe.py --only full_nopad thumb_nopad border_nopad   # padding-free control

Writes probe_results.csv, probe_preds/*.npz (out-of-fold probabilities per condition and subset) and
probe_comparisons.csv (each condition minus 'full', paired). Chance level for balanced accuracy is 1 / number of
classes. Intervals are 95% cluster-bootstrap intervals over pseudo-patients (group_coarse), and comparisons use the
same resamples for both conditions.

Read 'nolesion' on the tumor-only and normal-only subsets: only tumor images have a box to hide, so on all images the
grey box itself correlates with tumor and hence with source. 'thumb' and 'border' keep the black padding, which
encodes the aspect ratio; the *_nopad conditions crop the padding away and stretch the content to the square.
"""
import argparse
import zlib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import config as C
from common import boxes_to_cache, cache_path, device, load_splits, read_boxes, start_log

# The *_nopad conditions are the padding-free control: the black padding is cropped away and the content
# stretched to a square, so no padding bar (or its aspect ratio) remains.
CONDITIONS = ["shape", "full", "thumb", "border", "nolesion", "full_nopad", "thumb_nopad", "border_nopad"]
SUBSETS = {"all3": "all images, 3 sources",
           "normal12": "normal images only, center 1 vs 2",
           "tumor3": "tumor images only, 3 sources"}


def shape_features(df):
    s = pd.read_csv(C.OUT / "sizes.csv").set_index("image_id").loc[df.image_id]
    return np.column_stack([np.log(s.width), np.log(s.height), s.width / s.height,
                            np.log(s.bytes), s["mean"], s["std"]])


def deep_features(df, condition):
    import torch
    import torchvision.models as M
    from PIL import Image, ImageDraw
    dev = device()
    net = M.resnet18(weights=M.ResNet18_Weights.IMAGENET1K_V1 if C.PRETRAINED else None)
    net.fc = torch.nn.Identity()
    net.eval().to(dev)
    sizes = pd.read_csv(C.OUT / "sizes.csv").set_index("image_id")
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    feats, batch = [], []

    def flush():
        if batch:
            x = torch.from_numpy(np.stack(batch)).to(dev)
            with torch.no_grad():
                feats.append(net(x).cpu().numpy())
            batch.clear()

    for image_id in df.image_id:
        img = Image.open(cache_path(image_id)).convert("L")
        if condition.endswith("_nopad"):
            r = sizes.loc[image_id]
            w, h = round(r.width * r.scale), round(r.height * r.scale)
            img = img.crop((r.pad_x, r.pad_y, r.pad_x + w, r.pad_y + h)).resize(img.size, Image.BILINEAR)
            condition_ = condition[: -len("_nopad")]
        else:
            condition_ = condition
        fill = int(np.asarray(img).mean())
        if condition_ == "thumb":
            img = img.resize((32, 32), Image.BILINEAR)
        elif condition_ == "border":
            w, h = img.size
            m = int(0.15 * w)
            ImageDraw.Draw(img).rectangle([m, m, w - m, h - m], fill=fill)
        elif condition == "nolesion":
            row = sizes.loc[image_id]
            draw = ImageDraw.Draw(img)
            for x0, y0, x1, y1 in boxes_to_cache(read_boxes(image_id), row):
                gx, gy = 0.1 * (x1 - x0), 0.1 * (y1 - y0)
                draw.rectangle([x0 - gx, y0 - gy, x1 + gx, y1 + gy], fill=fill)
        img = img.resize((224, 224), Image.BILINEAR).convert("RGB")
        a = (np.asarray(img, dtype=np.float32) / 255.0 - mean) / std
        batch.append(a.transpose(2, 0, 1))
        if len(batch) == 64:
            flush()
    flush()
    return np.concatenate(feats)


def probe_metrics(y, proba, classes):
    pred = classes[proba.argmax(1)]
    bacc = balanced_accuracy_score(y, pred)
    auc = roc_auc_score(y, proba[:, 1]) if len(classes) == 2 else roc_auc_score(
        y, proba, multi_class="ovr", average="macro", labels=classes)
    return bacc, auc


def cross_val(X, y, folds, seed=0, shuffle_labels=False):
    y = np.asarray(y)
    if shuffle_labels:
        y = np.random.default_rng(seed).permutation(y)
    classes = np.unique(y)
    proba = np.zeros((len(y), len(classes)))
    for k in np.unique(folds):
        tr, te = folds != k, folds == k
        if len(np.unique(y[tr])) < len(classes):
            continue
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))
        clf.fit(X[tr], y[tr])
        proba[te] = clf.predict_proba(X[te])
    bacc, auc = probe_metrics(y, proba, classes)
    return bacc, auc, confusion_matrix(y, classes[proba.argmax(1)], labels=classes), proba, classes


def boot_probe(groups, items, B, key):
    """Cluster bootstrap over pseudo-patients. items = {name: (y, proba, classes)}, all on the same rows.
    Returns {name: array of (balanced accuracy, AUC) per replicate}. Every name sees the SAME resamples,
    so differences between names are paired."""
    rng = np.random.default_rng([C.SEED, zlib.crc32(key.encode())])
    codes, _ = pd.factorize(pd.Series(groups).values)
    order = np.argsort(codes, kind="stable")
    idx = np.split(order, np.flatnonzero(np.diff(codes[order])) + 1)
    y0, _, classes0 = next(iter(items.values()))
    out = {k: [] for k in items}
    for _ in range(B):
        pick = rng.integers(0, len(idx), len(idx))
        i = np.concatenate([idx[j] for j in pick])
        if len(np.unique(y0[i])) < len(classes0):
            continue
        for k, (y, proba, classes) in items.items():
            out[k].append(probe_metrics(y[i], proba[i], classes))
    return {k: np.asarray(v).reshape(-1, 2) for k, v in out.items()}


def pct(v):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) else (np.nan, np.nan)


def verdict(lo, hi):
    if np.isnan(lo) or np.isnan(hi):
        return "interval not available"
    return "no difference detected" if lo <= 0 <= hi else "difference detected (interval excludes zero)"


def subset_masks(df):
    return {"all3": np.ones(len(df), bool),
            "normal12": ((df.cls3 == 0) & df.center.isin([1, 2])).values,
            "tumor3": (df.tumor == 1).values}


def compare(B):
    """Each condition minus 'full', paired, from the saved out-of-fold probabilities."""
    d = C.OUT / "probe_preds"
    rows = []
    for slug, label in SUBSETS.items():
        items, ids, groups = {}, None, None
        for cond in CONDITIONS:
            f = d / f"{cond}__{slug}.npz"
            if not f.exists():
                continue
            z = np.load(f)
            if ids is None:
                ids, groups = z["image_id"], z["groups"]
            elif not np.array_equal(ids, z["image_id"]):
                raise SystemExit(f"{f.name}: image order differs from the other conditions; rerun all conditions.")
            items[cond] = (z["y"], z["proba"], z["classes"])
        if "full" not in items or len(items) < 2:
            continue
        boots = boot_probe(groups, items, B, f"probe-compare|{slug}")
        pts = {k: probe_metrics(*v) for k, v in items.items()}
        # each condition minus 'full', and each padding-free condition minus its padded version
        pairs = [(k, "full") for k in items if k != "full"]
        pairs += [(k, k[: -len("_nopad")]) for k in items if k.endswith("_nopad") and k[: -len("_nopad")] in items
                  and k != "full_nopad"]
        for k, base in pairs:
            for j, metric in enumerate(("balanced_acc", "auc")):
                lo, hi = pct(boots[k][:, j] - boots[base][:, j])
                rows.append(dict(subset=label, comparison=f"{k} minus {base}", metric=metric,
                                 difference=pts[k][j] - pts[base][j], lo=lo, hi=hi, verdict=verdict(lo, hi)))
    if not rows:
        print("No comparisons: need the 'full' condition plus at least one other, run with the same version.")
        return
    out = pd.DataFrame(rows)
    out.to_csv(C.OUT / "probe_comparisons.csv", index=False)
    print("\nPaired comparisons (condition minus 'full', 95% interval):")
    for r in rows:
        print(f"  [{r['subset']}] {r['comparison']} / {r['metric']}: {r['difference']:+.3f} "
              f"[{r['lo']:+.3f}, {r['hi']:+.3f}]  {r['verdict']}")
    print(f"Wrote {C.OUT / 'probe_comparisons.csv'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=CONDITIONS, choices=CONDITIONS)
    ap.add_argument("--boot", type=int, default=1000, help="bootstrap replicates for the intervals")
    ap.add_argument("--compare_only", action="store_true", help="skip the probes, only redo the comparisons")
    args = ap.parse_args()
    start_log("step4_probe")
    if args.compare_only:
        compare(args.boot)
        return
    df = load_splits()
    folds = df.grouped_fold.values
    pred_dir = C.OUT / "probe_preds"
    pred_dir.mkdir(parents=True, exist_ok=True)
    masks = subset_masks(df)
    rows = []
    for cond in args.only:
        if cond == "nolesion" and not (C.DATA / "Annotations").exists():
            print("No Annotations folder: skipping the lesion-hidden condition.")
            continue
        X = shape_features(df) if cond == "shape" else deep_features(df, cond)
        for slug, name in SUBSETS.items():
            mask = masks[slug]
            y = df.center.values[mask]
            groups = df.group_coarse.values[mask]
            bacc, auc, cm, proba, classes = cross_val(X[mask], y, folds[mask])
            perm = [cross_val(X[mask], y, folds[mask], seed=s, shuffle_labels=True)[:2] for s in range(10)]
            b0, a0 = np.mean([p[0] for p in perm]), np.mean([p[1] for p in perm])
            boots = boot_probe(groups, {cond: (y, proba, classes)}, args.boot, f"probe|{cond}|{slug}")[cond]
            b_lo, b_hi = pct(boots[:, 0])
            a_lo, a_hi = pct(boots[:, 1])
            np.savez_compressed(pred_dir / f"{cond}__{slug}.npz", y=y, proba=proba, classes=classes,
                                groups=np.array([str(g) for g in groups]),          # plain strings: loads without pickle
                                image_id=np.array([str(i) for i in df.image_id.values[mask]]))
            rows.append(dict(condition=cond, subset=name, n=int(mask.sum()), classes=len(np.unique(y)),
                             balanced_acc=round(bacc, 4), balanced_acc_lo=round(b_lo, 4), balanced_acc_hi=round(b_hi, 4),
                             auc=round(auc, 4), auc_lo=round(a_lo, 4), auc_hi=round(a_hi, 4),
                             shuffled_balanced_acc=round(b0, 4), shuffled_auc=round(a0, 4)))
            print(f"[{cond:8s}] {name:36s} n={mask.sum():5d}  balanced acc {bacc:.3f} [{b_lo:.3f}, {b_hi:.3f}]  "
                  f"AUC {auc:.3f} [{a_lo:.3f}, {a_hi:.3f}]   (labels shuffled, mean of 10: {b0:.3f} / {a0:.3f})")
            if slug == "all3":
                print("           confusion matrix, rows = true center:\n", cm)
    out = pd.DataFrame(rows)
    path = C.OUT / "probe_results.csv"
    if path.exists() and len(out):
        old = pd.read_csv(path)
        out = pd.concat([old[~old.condition.isin(out.condition)], out], ignore_index=True)
    out.to_csv(path, index=False)
    print(f"\nWrote {path}")
    compare(args.boot)


if __name__ == "__main__":
    main()
