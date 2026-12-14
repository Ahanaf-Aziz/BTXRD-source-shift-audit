"""Collect the small result files (image IDs, predictions, tables, package versions) into one zip. Images, the image
cache and model weights are left out on purpose.

    python 08_pack_results.py
"""
import zipfile
from datetime import datetime

import config as C

KEEP_FILES = ["meta.csv", "splits.csv", "sizes.csv", "leakage_report.json", "probe_results.csv",
              "probe_comparisons.csv", "environment.txt", "pip_freeze.txt",
              "duplicates.csv", "near_duplicates.csv", "duplicates_report.json",
              "source_description.csv", "age_check.csv", "probe_full_rerun_mac.csv"]
KEEP_DIRS = ["preds", "results", "logs", "probe_preds"]


def main():
    name = C.OUT / f"results_to_send_{datetime.now():%Y%m%d_%H%M}.zip"
    n = 0
    with zipfile.ZipFile(name, "w", zipfile.ZIP_DEFLATED) as z:
        for f in KEEP_FILES:
            if (C.OUT / f).exists():
                z.write(C.OUT / f, f)
                n += 1
            else:
                print(f"Note: {f} not found, left out.")
        for d in KEEP_DIRS:
            for p in sorted((C.OUT / d).rglob("*")) if (C.OUT / d).exists() else []:
                if p.is_file():
                    z.write(p, p.relative_to(C.OUT))
                    n += 1
    preds = len(list((C.OUT / "preds").glob("*.csv"))) if (C.OUT / "preds").exists() else 0
    print(f"Packed {n} files ({preds} prediction files) into {name}")
    print(f"Size: {name.stat().st_size / 1024 ** 2:.1f} MB. Send this one file.")


if __name__ == "__main__":
    main()
