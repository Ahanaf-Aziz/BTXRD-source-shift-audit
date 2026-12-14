"""Paths and settings.

Simplest setup on your own computer: put three folders side by side

    project/
        btxrd_audit/     <- this kit
        BTXRD/           <- the unzipped dataset (images/, Annotations/, dataset.csv somewhere inside)
        out/             <- created automatically; everything the kit writes goes here

Then no settings are needed. To use other locations, set the environment variables
BTXRD_DIR and BTXRD_OUT, or edit the two lines marked EDIT below.
"""
import os
from pathlib import Path

_KIT = Path(__file__).resolve().parent
_ON_KAGGLE = Path("/kaggle/input").exists()

# EDIT: folder that contains the unzipped BTXRD download.
DATA = Path(os.environ.get("BTXRD_DIR", "/kaggle/input/btxrd/BTXRD" if _ON_KAGGLE else _KIT.parent / "BTXRD"))
# EDIT: folder for everything this kit writes (splits, cached images, predictions, tables, figures).
OUT = Path(os.environ.get("BTXRD_OUT", "/kaggle/working/out" if _ON_KAGGLE else _KIT.parent / "out"))


def _find_root(start):
    """The zip sometimes unpacks as BTXRD/BTXRD/...; use the folder that really holds dataset.csv."""
    if not start.exists():
        return start
    for name in ("dataset.csv", "dataset.xlsx"):
        if (start / name).exists():
            return start
    for name in ("dataset.csv", "dataset.xlsx"):
        hits = sorted(start.rglob(name), key=lambda p: len(p.parts))
        if hits:
            return hits[0].parent
    return start


DATA = _find_root(DATA)

CACHE_SIZE = int(os.environ.get("CACHE_SIZE", 352))   # images are padded to a square of this size once
IMG_SIZE = int(os.environ.get("IMG_SIZE", 320))       # crop size the networks see
N_FOLDS = 5
SEED = int(os.environ.get("SEED", 2027))
PRETRAINED = os.environ.get("PRETRAINED", "1") == "1"  # ImageNet weights (needs internet on first run)

# Published counts (Yao et al., Sci. Data 2025), used as a sanity check.
PAPER_COUNTS = {  # center: (normal, benign, malignant)
    1: (1593, 1110, 235),
    2: (259, 214, 76),
    3: (27, 201, 31),
}

# Column names we expect, after lower-casing and turning "-" and "_" into spaces.
VIEW_TAGS = {"frontal", "lateral", "oblique"}
REGION_TAGS = {"upper limb", "lower limb", "pelvis"}
SUBTYPE_TAGS = {
    "osteochondroma", "multiple osteochondromas", "simple bone cyst", "giant cell tumor",
    "osteofibroma", "synovial osteochondroma", "other bt", "osteosarcoma", "other mt",
}
