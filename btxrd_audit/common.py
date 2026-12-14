"""Shared helpers: metadata loading, image dataset, models, Monte Carlo dropout."""
import json
import numpy as np
import pandas as pd
from pathlib import Path
import config as C


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for st in self.streams:
            st.write(text)
            st.flush()

    def flush(self):
        for st in self.streams:
            st.flush()


def start_log(name):
    """Copy everything a script prints into out/logs/<name>.txt."""
    import sys
    d = C.OUT / "logs"
    d.mkdir(parents=True, exist_ok=True)
    f = open(d / f"{name}.txt", "a", encoding="utf-8")
    sys.stdout = _Tee(sys.__stdout__, f)
    sys.stderr = _Tee(sys.__stderr__, f)
    print(f"--- {name}: data folder {C.DATA} | output folder {C.OUT}")


def norm(name):
    return str(name).strip().lower().replace("-", " ").replace("_", " ")


def load_meta():
    p = C.OUT / "meta.csv"
    if not p.exists():
        raise SystemExit("meta.csv not found. Run 00_inspect.py first.")
    return pd.read_csv(p)


def load_splits():
    p = C.OUT / "splits.csv"
    if not p.exists():
        raise SystemExit("splits.csv not found. Run 01_make_splits.py first.")
    return load_meta().merge(pd.read_csv(p), on="image_id")


def device():
    import torch
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def cache_path(image_id):
    return C.OUT / "cache" / (Path(str(image_id)).stem + ".jpg")


def read_boxes(image_id):
    """Lesion boxes for one image, in ORIGINAL pixel coordinates: list of (x0, y0, x1, y1).
    The annotation files are LabelMe JSON (a 'shapes' list with 'points')."""
    p = C.DATA / "Annotations" / (Path(str(image_id)).stem + ".json")
    if not p.exists():
        return []
    try:
        shapes = json.loads(p.read_text()).get("shapes", [])
    except Exception:
        return []
    boxes = []
    for s in shapes:
        pts = np.asarray(s.get("points", []), dtype=float)
        if pts.ndim == 2 and len(pts) >= 2:
            boxes.append((pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()))
    return boxes


def boxes_to_cache(boxes, row):
    """Map original-pixel boxes into the padded square cache image (uses scale/pad from sizes.csv)."""
    out = []
    for x0, y0, x1, y1 in boxes:
        out.append((x0 * row.scale + row.pad_x, y0 * row.scale + row.pad_y,
                    x1 * row.scale + row.pad_x, y1 * row.scale + row.pad_y))
    return out


def make_dataset(df, labels, train):
    from data import XrayDataset
    return XrayDataset(list(df.image_id), np.asarray(labels, dtype=np.int64), train)


def build_model(arch, n_out=2, pretrained=None):
    """ImageNet backbone with dropout layers added so Monte Carlo dropout has something to sample."""
    import torch.nn as nn
    import torchvision.models as M
    pretrained = C.PRETRAINED if pretrained is None else pretrained
    if arch == "resnet18":
        m = M.resnet18(weights=M.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        m.layer3 = nn.Sequential(m.layer3, nn.Dropout2d(0.1))
        m.layer4 = nn.Sequential(m.layer4, nn.Dropout2d(0.1))
        m.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(512, n_out))
    elif arch == "densenet121":
        m = M.densenet121(weights=M.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None)
        feats = []
        for name, mod in m.features.named_children():
            feats.append((name, mod))
            if name in ("transition2", "transition3"):
                feats.append((name + "_drop", nn.Dropout2d(0.1)))
        from collections import OrderedDict
        m.features = nn.Sequential(OrderedDict(feats))
        m.classifier = nn.Sequential(nn.Dropout(0.5), nn.Linear(1024, n_out))
    else:
        raise ValueError(arch)
    return m


def enable_mc_dropout(model):
    """Evaluation mode everywhere (batch-norm frozen) but dropout layers stay random."""
    import torch.nn as nn
    model.eval()
    for mod in model.modules():
        if isinstance(mod, (nn.Dropout, nn.Dropout2d)):
            mod.train()


def entropy(p, eps=1e-12):
    p = np.clip(p, eps, 1.0)
    return -(p * np.log(p)).sum(-1)


def predict(model, loader, dev, mc_passes=0):
    """Returns softmax probabilities.
    mc_passes=0 -> one deterministic pass, shape (N, classes).
    mc_passes=T -> T random passes with dropout on, shape (T, N, classes)."""
    import torch
    outs = []
    passes = max(1, mc_passes)
    for _ in range(passes):
        if mc_passes:
            enable_mc_dropout(model)
        else:
            model.eval()
        chunks, order = [], []
        with torch.no_grad():
            for x, _, idx in loader:
                chunks.append(torch.softmax(model(x.to(dev)), 1).float().cpu().numpy())
                order.append(idx.numpy())
        probs = np.concatenate(chunks)[np.argsort(np.concatenate(order))]
        outs.append(probs)
    return np.stack(outs) if mc_passes else outs[0]


def mc_summary(mc):
    """mc: (T, N, classes). Returns mean probs, total uncertainty (predictive entropy),
    and the model part of it (mutual information, also called BALD)."""
    mean = mc.mean(0)
    total = entropy(mean)
    expected = entropy(mc).mean(0)
    return mean, total, np.maximum(total - expected, 0.0)
