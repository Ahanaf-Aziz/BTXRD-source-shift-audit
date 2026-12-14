"""Optional, not used in the paper: where the tumor model looks, from Grad-CAM heat-maps and the lesion boxes
that come with BTXRD. Needs models saved with:  python 05_run_all.py --regimes c1 --tasks tumor --extra --save_model

    python 07_gradcam.py --arch resnet18

For every tumor image in the test sets it reports
  inside_share  share of the heat-map that falls inside the lesion box
  box_area      share of the image the box covers (what a model looking everywhere would score)
  hit           1 if the hottest pixel is inside the box
Writes results/gradcam.csv and prints the averages for center 1 and for the unseen sources.
"""
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import config as C
from common import boxes_to_cache, build_model, device, load_splits, make_dataset, read_boxes, start_log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="resnet18")
    ap.add_argument("--seed", type=int, default=C.SEED)
    args = ap.parse_args()
    start_log("step7_gradcam")
    dev = device()
    df = load_splits()
    sizes = pd.read_csv(C.OUT / "sizes.csv").set_index("image_id")
    off = (C.CACHE_SIZE - C.IMG_SIZE) / 2
    rows = []
    for k in range(C.N_FOLDS):
        path = C.OUT / "models" / f"tumor_c1_{args.arch}_s{args.seed}_f{k}.pt"
        if not path.exists():
            print("Missing", path, "- skipping this fold")
            continue
        model = build_model(args.arch, pretrained=False).to(dev)
        model.load_state_dict(torch.load(path, map_location=dev))
        model.eval()
        target = model.layer4 if args.arch == "resnet18" else model.features
        keep = {}
        handle = target.register_forward_hook(lambda m, i, o: keep.__setitem__("a", o))
        test = df[((df.c1_fold == k) | (df.c1_fold == -1)) & (df.tumor == 1)].reset_index(drop=True)
        loader = torch.utils.data.DataLoader(make_dataset(test, test.tumor.values, False), batch_size=16)
        for x, _, idx in loader:
            x = x.to(dev)
            logits = model(x)
            grads = torch.autograd.grad(logits[:, 1].sum(), keep["a"])[0]
            cam = torch.relu((grads.mean((2, 3), keepdim=True) * keep["a"]).sum(1, keepdim=True))
            cam = F.interpolate(cam, size=(C.IMG_SIZE, C.IMG_SIZE), mode="bilinear", align_corners=False)
            cam = cam[:, 0].detach().cpu().numpy()
            for j, i in enumerate(idx.numpy()):
                r = test.iloc[i]
                mask = np.zeros((C.IMG_SIZE, C.IMG_SIZE), bool)
                for x0, y0, x1, y1 in boxes_to_cache(read_boxes(r.image_id), sizes.loc[r.image_id]):
                    a, b = int(max(0, np.floor(x0 - off))), int(max(0, np.floor(y0 - off)))
                    c, d = int(min(C.IMG_SIZE, np.ceil(x1 - off))), int(min(C.IMG_SIZE, np.ceil(y1 - off)))
                    if c > a and d > b:
                        mask[b:d, a:c] = True
                if not mask.any() or cam[j].sum() <= 0:
                    continue
                peak = np.unravel_index(cam[j].argmax(), cam[j].shape)
                rows.append(dict(image_id=r.image_id, center=r.center, fold=k,
                                 role="in_source" if r.c1_fold == k else "out_of_source",
                                 inside_share=float(cam[j][mask].sum() / cam[j].sum()),
                                 box_area=float(mask.mean()), hit=int(mask[peak])))
        handle.remove()
    out = pd.DataFrame(rows)
    if out.empty:
        raise SystemExit("Nothing computed. Are the models saved and the Annotations folder present?")
    (C.OUT / "results").mkdir(exist_ok=True)
    out.to_csv(C.OUT / "results" / "gradcam.csv", index=False)
    out["focus_ratio"] = out.inside_share / out.box_area
    print(out.groupby(["role", "center"])[["inside_share", "box_area", "focus_ratio", "hit"]].mean().round(3))
    print("focus_ratio above 1 means the model looks at the lesion more than a model looking everywhere would.")


if __name__ == "__main__":
    main()
