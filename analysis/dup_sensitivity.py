"""Sensitivity check for the near-duplicate screen.

Recomputes the 32x32 padding-free Pearson correlation of 09_duplicates.py and a 64-bit DCT perceptual hash of the
same content, and writes every pair with r >= 0.95 or hash distance <= 8. Needs the cached images (out/cache).

    python dup_sensitivity.py <project_dir>
"""
import hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

P = Path(sys.argv[1]); OUT = P / "out"
meta = pd.read_csv(OUT / "meta.csv").merge(pd.read_csv(OUT / "splits.csv"), on="image_id").set_index("image_id")
sizes = pd.read_csv(OUT / "sizes.csv").set_index("image_id")
ids = list(meta.index)

N = 32
k = np.arange(N); D = np.cos(np.pi * (2 * k[None, :] + 1) * k[:, None] / (2 * N))
X, B = [], []
for iid in ids:
    r = sizes.loc[iid]
    w, h = round(r.width * r.scale), round(r.height * r.scale)
    img = Image.open(OUT / "cache" / (Path(iid).stem + ".jpg")).convert("L").crop(
        (r.pad_x, r.pad_y, r.pad_x + w, r.pad_y + h))
    a = np.asarray(img.resize((32, 32), Image.BILINEAR), dtype=np.float32).ravel()
    X.append((a - a.mean()) / (a.std() + 1e-6))
    g = np.asarray(img.resize((N, N), Image.LANCZOS), dtype=np.float64)
    c = (D @ g @ D.T)[:8, :8].ravel()
    B.append(c > np.median(c))
X = np.stack(X) / np.sqrt(X[0].size)
corr = X @ X.T
B = np.stack(B).astype(np.int32)
ham = 64 - (B @ B.T + (1 - B) @ (1 - B).T)

md5 = {}
for iid in ids:
    md5[iid] = hashlib.md5((P / "BTXRD" / "images" / iid).read_bytes()).hexdigest()

iu = np.triu_indices(len(ids), 1)
sel = (corr[iu] >= 0.95) | (ham[iu] <= 8)
rows = []
for i, j in zip(iu[0][sel], iu[1][sel]):
    a, b = meta.loc[ids[i]], meta.loc[ids[j]]
    rows.append(dict(image_a=ids[i], image_b=ids[j], r=float(corr[i, j]), phash_dist=int(ham[i, j]),
                     exact=md5[ids[i]] == md5[ids[j]], center_a=int(a.center), center_b=int(b.center),
                     label_a=int(a.cls3), label_b=int(b.cls3), same_group=bool(a.group_coarse == b.group_coarse),
                     split_random=bool(a.random_fold != b.random_fold),
                     split_grouped=bool(a.grouped_fold != b.grouped_fold),
                     split_official=bool({a.official, b.official} == {"train", "val"})))
df = pd.DataFrame(rows)
df.to_csv(OUT / "dup_sensitivity_pairs.csv", index=False)
print(len(df), "candidate pairs;", int((df.r >= 0.98).sum()), "with r >= 0.98;", int(df.exact.sum()), "exact")
# distribution of hash distance for all pairs, to show how crowded the hash space is
hist = np.bincount(ham[iu], minlength=65)[:17].tolist()
(OUT / "dup_sensitivity_hist.json").write_text(json.dumps({"phash_distance_counts_0_to_16": hist,
                                                            "n_pairs_total": int(len(iu[0]))}))
print("hash distance counts 0..16:", hist)
