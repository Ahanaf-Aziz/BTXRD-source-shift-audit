"""Read the dataset spreadsheet, check the counts against the dataset paper and write meta.csv, which every later
step uses.

    python 00_inspect.py
"""
import hashlib
import sys
import pandas as pd
import config as C
from common import norm, start_log


def find_table():
    for name in ("dataset.csv", "dataset.xlsx"):
        hits = list(C.DATA.rglob(name))
        if hits:
            return hits[0]
    raise SystemExit(f"No dataset.csv or dataset.xlsx under {C.DATA}. Set BTXRD_DIR to the unzipped folder.")


def pick(cols, *wanted, contains=None):
    for w in wanted:
        if w in cols:
            return w
    if contains:
        for c in cols:
            if contains in c:
                return c
    return None


def main():
    start_log("step1_inspect")
    path = find_table()
    raw = pd.read_excel(path) if path.suffix == ".xlsx" else pd.read_csv(path)
    raw.columns = [norm(c) for c in raw.columns]
    cols = list(raw.columns)
    print(f"Read {path}  rows={len(raw)}")
    print("Columns:", cols)

    c_id = pick(cols, "image id", "image", "id", contains="image")
    c_center = pick(cols, "center", "centre", contains="cent")
    c_age = pick(cols, "age")
    c_sex = pick(cols, "gender", "sex")
    c_tumor = pick(cols, "tumor", "tumour")
    c_ben = pick(cols, "benign")
    c_mal = pick(cols, "malignant")
    need = {"image id": c_id, "center": c_center, "tumor": c_tumor, "benign": c_ben, "malignant": c_mal}
    missing = [k for k, v in need.items() if v is None]
    if missing:
        raise SystemExit(f"Could not find these columns: {missing}. Rename them in dataset.csv or edit 00_inspect.py.")
    print("Using:", need, "| age:", c_age, "| gender:", c_sex)

    df = pd.DataFrame({"image_id": raw[c_id].astype(str)})
    df["center"] = raw[c_center].astype(str).str.extract(r"(\d+)")[0].astype(int)
    df["age"] = pd.to_numeric(raw[c_age], errors="coerce") if c_age else -1
    df["gender"] = raw[c_sex].astype(str).str.upper().str[0] if c_sex else "U"
    df["tumor"] = raw[c_tumor].fillna(0).astype(int)
    df["malignant"] = raw[c_mal].fillna(0).astype(int)
    df["benign"] = raw[c_ben].fillna(0).astype(int)
    df["cls3"] = df["tumor"] + df["malignant"]          # 0 normal, 1 benign, 2 malignant

    used = {c_id, c_center, c_age, c_sex, c_tumor, c_ben, c_mal}
    tags = [c for c in cols if c not in used and set(pd.unique(raw[c].fillna(0))) <= {0, 1, 0.0, 1.0}]
    view = [c for c in tags if c in C.VIEW_TAGS]
    region = [c for c in tags if c in C.REGION_TAGS]
    subtype = [c for c in tags if c in C.SUBTYPE_TAGS]
    site = [c for c in tags if c not in view + region + subtype]
    print("View tags   :", view)
    print("Region tags :", region)
    print("Subtype tags:", subtype)
    print("Site tags   :", site, "(anything not recognised lands here; check the list)")
    if not view or not region:
        print("WARNING: view or region tags not recognised. Grouping still works but is less precise.")

    def key(row, names):
        return "+".join(n for n in names if raw.at[row, n] == 1) or "none"

    idx = raw.index
    df["view"] = [key(i, view) for i in idx]
    df["region"] = [key(i, region) for i in idx]
    df["subtype"] = [key(i, subtype) for i in idx]
    df["site"] = [key(i, site) for i in idx]

    # Pseudo-patient groups: BTXRD has no patient IDs, so images that agree on source, age, sex, diagnosis,
    # subtype and body region count as one person. This merges some different people and can split one person.
    def h(parts):
        return hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()[:10]

    df["group_coarse"] = [h(t) for t in zip(df.center, df.age, df.gender, df.cls3, df.subtype, df.region)]
    df["group_fine"] = [h(t) for t in zip(df.center, df.age, df.gender, df.cls3, df.subtype, df.region, df.site)]

    got = df.groupby(["center", "cls3"]).size().unstack(fill_value=0).reindex(columns=[0, 1, 2], fill_value=0)
    got.columns = ["normal", "benign", "malignant"]
    print("\nCounts by center (yours):\n", got.to_string())
    ok = True
    for c, want in C.PAPER_COUNTS.items():
        have = tuple(int(v) for v in got.loc[c]) if c in got.index else (0, 0, 0)
        flag = "OK" if have == want else "MISMATCH"
        ok &= have == want
        print(f"  center {c}: paper {want}  yours {have}  {flag}")
    print("All counts match the paper." if ok else "Counts differ from the paper: stop and find out why before going on.")

    missing_files = [i for i in df.image_id if not (C.DATA / "images" / i).exists()]
    if missing_files:
        hits = {p.name: p for p in C.DATA.rglob("*.jp*g")}
        still = [i for i in df.image_id if i not in hits]
        print(f"images/ lookup missed {len(missing_files)} files; recursive search still misses {len(still)}.")
    C.OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.OUT / "meta.csv", index=False)
    print(f"\nWrote {C.OUT / 'meta.csv'}  ({len(df)} rows, "
          f"{df.group_coarse.nunique()} coarse groups, {df.group_fine.nunique()} fine groups)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
