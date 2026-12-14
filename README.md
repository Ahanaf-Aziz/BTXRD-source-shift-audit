# Does It Still Work Elsewhere? A Leakage and Source-Shift Audit of Bone Tumor Radiograph Classification on BTXRD

Code, split files, duplicate lists and per-image predictions for the paper above.

**Status: accepted, awaiting publication.** The paper was accepted at **ICCIDSDT-2027**, the 2nd International
Conference on Computational Intelligence, Data Science, and Digital Transformations, hosted by the Department of
Computer Science & Information Technology, Maulana Azad National Urdu University (MANUU), Hyderabad, Telangana,
India, on 22 and 23 January 2027 (Paper ID 572). The camera-ready version is prepared in the Springer proceedings
format. The citation, DOI and link will be added here once the proceedings are published.

**Authors:** Ahanaf Aziz (Andhra University, Visakhapatnam, India) and Md Sajeed Ahmed (Cochin University of Science and Technology)

## What the paper does

BTXRD (Yao et al., Sci. Data 12, 88, 2025) is a public set of 3,746 bone tumor radiographs: 1,879 normal and 1,867
with a tumor (1,525 benign, 342 malignant). It comes from three sources: three Chinese hospitals (center 1),
Radiopaedia (center 2) and MedPix (center 3). It has no patient identifiers and is usually split at random by image.
Using pseudo-patient groups, a source probe, two networks (ResNet18, DenseNet121) and cluster-bootstrap intervals,
the paper asks four questions.

| Question | Finding |
|---|---|
| RQ1. Leakage under the usual random split | Under a random 5-fold split, 88.0% of test images share source, age, sex, diagnosis, subtype and region with an image in another fold, and 21 image pairs are byte-identical, two labeled both tumor and normal. Keeping these groups together lowers AUC only modestly (tumor detection 0.920 to 0.902, malignancy 0.908 to 0.873). |
| RQ2. Recognizing the source without the tumor | On normal images a linear probe separates the hospitals from Radiopaedia with 0.855 balanced accuracy, 0.863 with the padding removed and 0.865 from six file-level numbers. |
| RQ3. Hospital-trained models on unseen sources | It loses 0.105 to 0.314 AUC per web source. At a cut-off for 90% home sensitivity, tumor-detection specificity on the web sources falls from 0.566 and 0.680 to 0.177 and 0.255. |
| RQ4. Monte Carlo dropout as a warning | It adds little: its entropy separates unseen-source from home images with AUROC 0.582 to 0.680, and 7.5% to 22.5% of its most certain fifth of unseen-source answers are wrong (1.9% to 5.4% at home). |

Reported BTXRD scores describe performance inside its own sources. For work on BTXRD the paper suggests five habits:
release split files and use grouped folds; report results per source and, to claim generalization, train on center
1 and test on centers 2 and 3; report sensitivity and specificity at a cut-off fixed on the training source next to
AUC; keep each of the 21 duplicate pairs in one fold or remove it, and reconcile the two with conflicting labels; and
never give the model the source as an input.

## Contents

    btxrd_audit/   experiment code, steps 00 to 10 (metadata, splits, image cache, source probe, training,
                   evaluation, duplicates, source description); run order and settings in btxrd_audit/README.md
    analysis/      post hoc scripts that read only out/ (no images, no GPU)
    out/           every file the paper's numbers come from

The repository holds no radiographs and no model weights (see "Data, licence and ethics").

| File in `out/` | What it holds |
|---|---|
| `meta.csv` | one row per image: source (`center` 1 to 3), age, sex, labels (`cls3`: 0 normal, 1 benign, 2 malignant), view, region, subtype, pseudo-patient groups (`group_coarse` is the one used in the paper) |
| `splits.csv` | fold of every image under the random, grouped and center-1 regimes (`c1_fold`, -1 = not center 1), and the dataset authors' train/val split (`official`) |
| `duplicates.csv`, `near_duplicates.csv`, `duplicates_report.json` | the 21 byte-identical pairs (two with conflicting labels), near-duplicate candidates and which splits separate them |
| `dup_sensitivity_*.json`, `dup_sensitivity_pairs.csv` | the duplicate screen at other thresholds and the effect of removing flagged images on AUC |
| `leakage_report.json`, `results/table1_leakage.csv` | pseudo-patient overlap and the random versus grouped AUCs |
| `probe_results.csv`, `probe_comparisons.csv`, `probe_preds/` | the source probe; `probe_full_rerun_mac.csv` is a rerun on a second machine |
| `preds/` | per-image predictions of all 40 classifier runs: one ordinary pass (`p_det`, entropy `unc_det`) and 30 Monte Carlo dropout passes (`p_mc`, entropy `unc_mc`, mutual information `mi_mc`, `p_mc_std`); `role` is `in_source` (held-out center-1 fold) or `out_of_source` (centers 2 and 3) |
| `results/table2_source_shift.csv`, `matched_aggregation.json` | home versus unseen-source AUC, sensitivity and specificity |
| `results/table3_uncertainty.csv`, `results/table3_paired_differences.csv` | uncertainty under source shift |
| `posthoc_checks.json` | temperature scaling, five-model average, seen-source control, alternative cut-offs, intervals for Fig. 4c |
| `posthoc_checks_v5.json` | added in the camera-ready revision: interval of the specificity drop (Table 2), intervals for the errors among the 20% most certain answers (Table 3), the seen-source control with intervals, the spread over the five center-1 models, the training label mix, Platt scaling and isotonic regression |
| `source_description.csv`, `sizes.csv`, `age_check.csv` | per-source description (Table 1), file sizes and the check of Table 2 split by age |
| `indep_results.json`, `matched_aggregation_check.json` | independent recomputations |
| `logs/`, `environment.txt`, `pip_freeze.txt` | training and audit logs (local paths replaced by `<PROJECT>`) and the software environment |

## Where each result in the paper comes from

| Paper | Files | Made by |
|---|---|---|
| Table 1 | `source_description.csv`, `sizes.csv` | `btxrd_audit/10_sources.py` |
| RQ1, Fig. 2 | `leakage_report.json`, `results/table1_leakage.csv`, `duplicates*.csv`, `duplicates_report.json`, `dup_sensitivity_*` | `01_make_splits.py`, `06_evaluate.py`, `09_duplicates.py`, `analysis/dup_sensitivity.py` |
| RQ2, Fig. 3 | `probe_results.csv`, `probe_comparisons.csv`, `probe_preds/` | `03_source_probe.py` |
| RQ3, Table 2, Fig. 4 | `results/table2_source_shift.csv`, `matched_aggregation.json`, `age_check.csv`, `posthoc_checks.json`, `posthoc_checks_v5.json` | `06_evaluate.py`, `10_sources.py`, `analysis/` |
| RQ4, Table 3, Fig. 5 | `results/table3_uncertainty.csv`, `results/table3_paired_differences.csv`, `posthoc_checks.json`, `posthoc_checks_v5.json` | `06_evaluate.py`, `analysis/` |
| Figures 1 to 5 | the files above | `analysis/make_figures_v4.py` |

## Reproduce the paper's numbers without a GPU

    pip install numpy pandas scipy scikit-learn
    python analysis/e2e_check.py out             # recomputes 50 claims of the paper from the per-image files
    python analysis/posthoc_checks.py out        # rewrites out/posthoc_checks.json
    python analysis/posthoc_checks_v5.py out     # rewrites out/posthoc_checks_v5.json
    python analysis/matched_aggregation.py out   # writes out/matched_aggregation_check.json

`e2e_check.py` should report 50 of 50 checks passing, and the three JSON files come out byte for byte the same as the
ones in this repository. The tables in `out/results/` can be rebuilt from the predictions with
`btxrd_audit/06_evaluate.py` (see `btxrd_audit/README.md`).

Three scripts need files that are not shared here:

- `analysis/indep_check.py` needs `BTXRD/dataset.xlsx` and the authors' `train.xlsx` and `val.xlsx`
  (https://github.com/SHUNHANYAO/BTXRD, "classification task/Distribution").
- `analysis/dup_sensitivity.py` needs the cached images (`out/cache/`, made by `btxrd_audit/02_cache_images.py`).
- `analysis/make_figures_v4.py` needs the cached image IMG000232 and its annotation for Fig. 3a.

## Experimental setup

- **Split regimes.** `random`: image-level 5-fold over all sources. `grouped`: 5-fold with pseudo-patients kept
  together (images that share source, age, sex, diagnosis, subtype and body region). `c1`: trained on center 1 only
  (grouped folds inside center 1), tested on the held-out center-1 fold and on all of centers 2 and 3.
- **Models.** ResNet18 in all three regimes and DenseNet121 in the `c1` regime, from ImageNet weights, with 2D dropout
  (p = 0.1) after the last two stages of ResNet18 and the last two transition layers of DenseNet121, and dropout
  (p = 0.5) before the classifier. Two tasks: tumor versus normal, and
  malignant versus benign. 40 runs in total (30 ResNet18, 10 DenseNet121), one seed per fold (2027 + fold).
- **Training.** Images in 8-bit grayscale, padded to 352-pixel squares and cropped to 320 pixels; 20 epochs, batch 32,
  AdamW (learning rate 3e-4, weight decay 1e-4) with a one-cycle schedule, mixed precision and class-weighted
  cross-entropy; the best epoch is chosen by AUC on the next fold.
- **Evaluation.** One pass with dropout off for all AUCs and cut-offs, and 30 passes with dropout on for uncertainty.
  The operating cut-off gives 90% sensitivity on the pooled held-out center-1 predictions and is applied unchanged to
  centers 2 and 3. Intervals are 95% cluster-bootstrap intervals over pseudo-patients.

## Hardware and software

The 40 training runs ran on an NVIDIA GeForce RTX 5050 Laptop GPU (8 GB) under Windows 11 with Python 3.14.6,
PyTorch 2.14.1 and CUDA 13.0 (`out/environment.txt`, `out/pip_freeze.txt`). A ResNet18 run took about 2 minutes and a
DenseNet121 run about 4 minutes. The padding-free probe control and the CPU-only duplicate and metadata audits ran on
an Apple M1 laptop. GPU training is not bit-for-bit deterministic, so retrained models give close but not identical
numbers; re-running the evaluation on the saved predictions gives identical numbers.

## Full rerun

Download BTXRD from figshare, place it next to `btxrd_audit/` as `BTXRD/`, and follow the run order in
`btxrd_audit/README.md` (steps 00 to 10; steps 4 and 5 need a GPU).

## Data, licence and ethics

- BTXRD is available from figshare (doi 10.6084/m9.figshare.27865398) under CC BY 4.0. The files in `out/` are
  derived from its metadata and are shared under the same licence, with credit to Yao et al. (2025).
- No radiograph is included or redistributed. Centers 2 and 3 come from Radiopaedia and MedPix, whose terms of use
  apply to their images.
- This is a secondary analysis of the public, de-identified BTXRD release. No new data were collected and no attempt
  was made to identify anyone.
- Model weights are not included. Every number in the paper is computed from the saved per-image predictions.
- Code licence: see `LICENSE`.

## Citation

The proceedings reference will be added after publication. Until then, please cite:

    @inproceedings{btxrd_audit_2027,
      title     = {Does It Still Work Elsewhere? A Leakage and Source-Shift Audit of Bone Tumor
                   Radiograph Classification on BTXRD},
      author    = {Aziz, Ahanaf and Ahmed, Md Sajeed},
      booktitle = {2nd International Conference on Computational Intelligence, Data Science, and
                   Digital Transformations (ICCIDSDT-2027)},
      address   = {Hyderabad, India},
      year      = {2027},
      note      = {Accepted, to appear}
    }

Please also cite the dataset: Yao, S., Huang, Y., Wang, X., et al.: A radiograph dataset for the classification,
localization, and segmentation of primary bone tumors. Sci. Data 12, 88 (2025).
