"""Makes a small FAKE dataset with the same layout as BTXRD, only to check that the code runs.
Results on it mean nothing.

    BTXRD_DIR=/tmp/fake python make_synthetic.py
"""
import json
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import config as C

rng = np.random.default_rng(0)
(C.DATA / "images").mkdir(parents=True, exist_ok=True)
(C.DATA / "Annotations").mkdir(parents=True, exist_ok=True)
plan = {1: (150, 100, 30), 2: (40, 30, 14), 3: (10, 30, 8)}   # center: normal, benign, malignant
shape = {1: (300, 420), 2: (360, 300), 3: (260, 260)}
sites = ["femur", "tibia", "humerus", "hand"]
region = {"femur": "lower limb", "tibia": "lower limb", "humerus": "upper limb", "hand": "upper limb"}
rows, n = [], 0
for center, counts in plan.items():
    for cls, count in enumerate(counts):
        made = 0
        while made < count:
            age, sex, site = int(rng.integers(5, 80)), rng.choice(["M", "F"]), rng.choice(sites)
            views = rng.choice(["frontal", "lateral", "oblique"], size=int(rng.integers(1, 3)), replace=False)
            for view in views:                      # one fake patient, one or two views
                if made >= count:
                    break
                n += 1
                made += 1
                w, h = shape[center]
                img = rng.normal(70 + 25 * center, 18, (h, w))
                img[:, w // 3: 2 * w // 3] += 50          # a "bone"
                d = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
                if center == 2:
                    ImageDraw.Draw(d).text((5, 5), "R", fill=255)   # a source marker
                name = f"IMG{n:06d}.jpeg"
                if cls > 0:
                    cx, cy, r = w // 2 + int(rng.integers(-20, 20)), int(rng.integers(60, h - 60)), 14 + 10 * cls
                    ImageDraw.Draw(d).ellipse([cx - r, cy - r, cx + r, cy + r], fill=235 if cls == 2 else 190)
                    ann = {"shapes": [{"label": "tumor", "shape_type": "rectangle",
                                       "points": [[cx - r, cy - r], [cx + r, cy + r]]}],
                           "imageWidth": w, "imageHeight": h}
                    (C.DATA / "Annotations" / name.replace(".jpeg", ".json")).write_text(json.dumps(ann))
                d.save(C.DATA / "images" / name, quality=90)
                row = {"image_id": name, "center": center, "age": age, "gender": sex,
                       "tumor": int(cls > 0), "benign": int(cls == 1), "malignant": int(cls == 2),
                       "osteochondroma": int(cls == 1), "osteosarcoma": int(cls == 2)}
                for s in sites:
                    row[s] = int(s == site)
                for g in ("upper limb", "lower limb", "pelvis"):
                    row[g] = int(region[site] == g)
                for v in ("frontal", "lateral", "oblique"):
                    row[v] = int(v == view)
                rows.append(row)
pd.DataFrame(rows).to_csv(C.DATA / "dataset.csv", index=False)
print(f"Wrote {len(rows)} fake images to {C.DATA}")
