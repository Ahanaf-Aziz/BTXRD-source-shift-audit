"""Shrink every radiograph once to a padded square so training is fast, and record the original width, height, file
size and brightness, which the source probe uses.

    python 02_cache_images.py
"""
import numpy as np
import pandas as pd
from PIL import Image
import config as C
from common import cache_path, load_meta, start_log


def main():
    start_log("step3_cache")
    df = load_meta()
    (C.OUT / "cache").mkdir(parents=True, exist_ok=True)
    lookup = None
    rows = []
    S = C.CACHE_SIZE
    for n, image_id in enumerate(df.image_id):
        src = C.DATA / "images" / image_id
        if not src.exists():
            if lookup is None:
                lookup = {p.name: p for p in C.DATA.rglob("*.jp*g")}
            src = lookup.get(image_id)
            if src is None:
                raise SystemExit(f"Image not found: {image_id}")
        img = Image.open(src).convert("L")
        w, h = img.size
        scale = S / max(w, h)
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
        small = img.resize((nw, nh), Image.BILINEAR)
        canvas = Image.new("L", (S, S), 0)
        px, py = (S - nw) // 2, (S - nh) // 2
        canvas.paste(small, (px, py))
        canvas.save(cache_path(image_id), quality=95)
        a = np.asarray(small, dtype=np.float32)
        rows.append(dict(image_id=image_id, width=w, height=h, bytes=src.stat().st_size,
                         mean=float(a.mean()), std=float(a.std()), scale=scale, pad_x=px, pad_y=py))
        if (n + 1) % 500 == 0:
            print(f"{n + 1}/{len(df)}")
    pd.DataFrame(rows).to_csv(C.OUT / "sizes.csv", index=False)
    print(f"Cached {len(rows)} images at {S}x{S} in {C.OUT / 'cache'}")


if __name__ == "__main__":
    main()
