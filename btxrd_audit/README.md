# BTXRD leakage and source-shift audit: code (version 3)

Code for "Does It Still Work Elsewhere? A Leakage and Source-Shift Audit of Bone Tumor Radiograph
Classification on BTXRD". It asks four questions about the public BTXRD dataset (Yao et al., Sci Data 2025):

1. Does the usual random image-level split put likely relatives on both sides, and how much does that raise AUC?
2. Can a simple model tell the three sources apart without looking at the tumor?
3. Does a model trained on center 1 keep its AUC on centers 2 and 3, which it never saw?
4. Does Monte Carlo dropout uncertainty rise on unseen sources and flag wrong answers?

The paper's numbers come from one run of this kit on Windows 11, Python 3.14.6 and an RTX 5050
(see `requirements.txt`). Steps 1 to 3 ran earlier in an Anaconda base environment; the saved `splits.csv`
is the one every model used, so ship it rather than rebuilding it.

## Folder layout

    project/
        btxrd_audit/     this code
        BTXRD/           the unzipped dataset from figshare (images/, Annotations/, dataset.xlsx)
        Distribution/    train.xlsx and val.xlsx from https://github.com/SHUNHANYAO/BTXRD (classification task)
        out/             made automatically

Set BTXRD_DIR and BTXRD_OUT to use other places.

## Run order

| Step | Command | Needs GPU | Writes |
|---|---|---|---|
| 0 | `python check_gpu.py` | yes | `environment.txt` |
| 1 | `python 00_inspect.py` | no | `meta.csv` (checks counts against the dataset paper) |
| 2 | `python 01_make_splits.py --official_dir ../Distribution` | no | `splits.csv`, `leakage_report.json` |
| 3 | `python 02_cache_images.py` | no | `cache/`, `sizes.csv` |
| 4 | `python 03_source_probe.py` | faster with | `probe_results.csv`, `probe_comparisons.csv`, `probe_preds/` (8 conditions, including the padding-free control `*_nopad`) |
| 5 | `python 05_run_all.py` then `python 05_run_all.py --archs densenet121 --regimes c1` | yes | 40 files in `preds/` (30 ResNet18 + 10 DenseNet121) |
| 6 | `python 06_evaluate.py` | no | `results/`: tables 1 to 3b, figures 1 to 3, `results.md` |
| 7 | `python 07_gradcam.py` (optional, not used in the paper) | yes | `results/gradcam.csv` |
| 8 | `python 08_pack_results.py` | no | one zip of the small result files |
| 9 | `python 09_duplicates.py` | no | `duplicates.csv`, `near_duplicates.csv`, `duplicates_report.json` |
| 10 | `python 10_sources.py` | no | `source_description.csv` (who and what is in each source), `age_check.csv` |

Settings used for every run: seed 2027, 5 folds, 20 epochs, batch 32, AdamW (learning rate 3e-4, weight decay
1e-4) with a one-cycle schedule, class-weighted cross-entropy, ImageNet weights, images padded to 352 px and
cropped to 320 px, 30 Monte Carlo dropout passes. The best epoch is chosen by AUC on the next fold (in-source
data only). GPU training is not bit-for-bit deterministic, so retraining gives close but not identical numbers;
re-running `06_evaluate.py` on the saved predictions gives identical numbers.

## Reproduce the tables without a GPU or the images

Put `meta.csv`, `splits.csv` and `preds/` in a folder, point BTXRD_OUT at it, install the versions in
`requirements.txt` and run `python 06_evaluate.py`. Compare the new `results/` with the published one.
This was done on macOS with the same package versions: identical output apart from line endings.

## What the three split regimes mean

- `random`: image-level 5-fold over all sources. The usual way.
- `grouped`: 5-fold where images that share source, age, sex, diagnosis, subtype and body region stay together.
  BTXRD has no patient IDs, so this is a conservative approximation: it merges some different people, and it
  can still split one person whose images carry different metadata (see `09_duplicates.py`).
- `c1`: trained on center 1 only (grouped folds inside center 1). Tested on the held-out center-1 fold and on
  all of center 2 (Radiopaedia) and center 3 (MedPix).

## Changes

Version 3 (12 October 2026, evaluation and audit only; no model was retrained, no AUC or interval changed)
- FIX `06_evaluate.py`, Table 2: sensitivity and specificity on unseen sources are the mean over the five single
  models at the center-1 threshold. Version 2 applied that threshold, which is set on single-model predictions,
  to the five-model average and so understated specificity. The old values remain as `*_ensemble_*` columns.
- `06_evaluate.py`: Table 2 home rows add the mean of the per-fold AUCs; Table 3 adds balanced accuracy, the
  always-majority baseline accuracy and source-shift detection inside each true class.
- New `09_duplicates.py`: exact and near-duplicate images, and their effect on the AUCs.
- New `10_sources.py`: per-source description (labels, age, view, region, image size, storage mode) and a
  robustness check of Table 2 split by age (under 18 versus 18 and over), because the unseen sources are younger.
- `00_inspect.py`: comment on the grouping corrected (no change to its output). `requirements.txt` pinned.
- `03_source_probe.py` (13 October): padding-free control `full_nopad`, `thumb_nopad`, `border_nopad` (padding cropped
  away, image stretched to the square), plus comparisons of each with its padded version. Run on an Apple M1 with
  `--only full_nopad thumb_nopad border_nopad`; the earlier rows are unchanged. Re-running `full` there reproduced the
  original balanced accuracies within 0.004 (`probe_full_rerun_mac.csv`).

Version 2 (11 October 2026)
- `01_make_splits.py`: matches the authors' split lists by file name without extension (27 center-3 normals
  are `.jpg` in `dataset.xlsx` but `.jpeg` in the lists).
- `03_source_probe.py`: bootstrap intervals, saved out-of-fold probabilities, paired comparisons.
- `06_evaluate.py`: intervals everywhere, single-model mean as the primary away AUC, paired differences.
- `08_pack_results.py`: packs the new files.

## Licence and data

Share the code, `splits.csv` and other files that hold image IDs only. Do not re-upload the X-ray images; link
to the figshare record. Training logs start with a local folder path; remove it before publishing them.
