# Project 59 — Papaya Ripeness Classification (Kaggle, xuetong111/papaya-ripeness-rgb): Delivery Index

Final delivery folder for the Master Research Audit program, Phases 13–15 (8 December 2026).
This folder (`Alg/`) is the audited, final package for Project 59. Nothing in it was submitted
to or modified on Kaggle or GitHub. The original project files under
`~/workspace/kaggle-original/59-papaya-ripeness/` were never edited, overwritten, or deleted.

## Headline results (verified — see Verification_Checklist.md)

- **Model:** 59 handcrafted colour/texture features (18 channel stats + 4 ratios/red-fraction + 24 histogram bins + 10 LBP bins + 3 edge/gradient) + LightGBM (300 trees, learning rate 0.05, 31 leaves), CPU-only, no GPU, no pretraining, no depth maps.
- **Test accuracy: 0.9617 (729/758), Wilson 95% CI [0.9456, 0.9732]; macro-F1 0.9616 (bootstrap 95% CI [0.9472, 0.9749]); ripe-class F1 0.9594; ROC-AUC 0.9927.**
- **Grouped CV (primary generalisation estimate): 0.9411 ± 0.0099** (3-fold StratifiedGroupKFold on the 2,273-image train split, folds [0.934, 0.934, 0.9551]); 5-fold grouped CV 0.9538 ± 0.0108 (audit refit, fold-count sensitivity).
- **Published Kaggle run, disclosed alongside (not headlined): test 0.9597 (715/745), Wilson [0.9431, 0.9716], CV 0.9575 ± 0.0026, CM [[366, 11], [19, 349]], AUC 0.9909.** The two runs agree within sampling error (CIs overlap almost completely) and differ only because the sklearn version changes the `StratifiedGroupKFold` split (1.6.1 published vs 1.9.1 local) — not a code defect.
- **LightGBM is best on the grouped split by two criteria:** test (0.9617 vs XGBoost 0.9499, +9 images, McNemar exact p = 0.0352 nominal; only the Random Forest comparison, p = 0.0075, survives Bonferroni) and grouped CV (0.9411 vs MLP 0.9349). Validation would pick XGBoost (0.9631) and the random-split pilot would pick MLP (0.9675) — the "best" claim holds on the grouped split only.
- **Dataset:** 4,116 JPGs, ripe 2,057 / unripe 2,059, 241.6 MB; cleaned 3,789 (ripe 1,827 / unripe 1,962) after removing 218 exact-duplicate copies and 116 label-conflict files (105 direct cross-class near-duplicate pairs, plain dHash). Splits 2,273 / 758 / 758 on 3,213 dHash groups with zero overlap. Labels are folder names — no instrumental ground truth.
- **Label-noise residual (stated with the headline):** under the flip/rotation-invariant dHash the dataset page prescribes, 55 further conflict files remain in the cleaned set, 19 in the test split (2.5% of test labels suspect). All 19 are currently predicted correct: excluding them gives 0.9608 (−0.0009); worst case if all 19 filed labels are wrong, 0.9367. A sensitivity retrain without the 55 files scores 0.9635 on the remaining 739 test images (original model on the same 739: 0.9608) — headline unchanged at 0.9617.
- **Cost (measured):** feature extraction ~0.01 s/image on CPU; full notebook re-execution 138.3 s CPU-only; demo 3/3 spanning both classes (1 unripe, 2 ripe).
- **Scope:** the contribution is the first held-out grouped test evaluation, first LightGBM model, and first cross-class *near-duplicate* label-conflict audit **on this dataset** — matching the reference benchmark's best grouped-CV F1 region (0.958) with RGB alone and no depth. It is a photo-sorting result on binary folder labels, not a ripeness-grading result: no firmness/Brix reading was ever taken, the half-ripe grade was removed by construction, and no field/packing-line image was tested.

## ⚠️ Licence placeholder — paper NOT submittable until the user rules

> [LICENCE/ATTRIBUTION — PENDING USER RULING: the dataset page asks authors to cite the original sources (Roboflow Papaya-maturity v15; Fruit Image Dataset, CC0) and states their licences still apply; no licence is stated for the dataset itself. No attribution is invented here.]

No licence is stated in README/REPORT or in the fetched Kaggle page text — unlike Project 58, no CC BY statement was found on this page. The page asks authors to cite the original sources (Roboflow Papaya-maturity v15, licence unstated; Fruit Image Dataset, CC0) and states their licences still apply; README/REPORT cite neither source. No attribution is added anywhere in this package pending the user's ruling (coordinator decisions D-2/D-11). The placeholder appears in the corrected report (title notice, §6, §8, §11) and in the paper (title-page notice, §7.1, §11, §13). **Do not submit or publish the paper until the user rules.** No attribution was invented and nothing was silently omitted.

## Contents

| File | What it is |
|---|---|
| `59-final.ipynb` | Final notebook — 41 code cells, 0 markdown cells, 0 comments, clean-kernel executed (counts 1–41, 0 errors, 138.3 s). Byte-identical to `working/59/final/59-final.ipynb` (md5 `afee3fb7c17b75168e3c8b840492b49f`). |
| `Project_Final_Report.docx` | Final research paper (Phase 22) — 14 sections, 14,738 words, 16 tables, 9 figures, 21 references. 2,472,056 bytes. |
| `Project_Final_Report.pdf` | Same paper as PDF — 38 pages A4, 9 unique embedded images. 2,316,055 bytes. |
| `REPORT-corrected.md` | Corrected report (Phase 12) — 55,234 bytes. Restages the original REPORT.md on the verified local run (0.9617/n=758) as primary, with the published run disclosed alongside. Includes the coordinator's §7.2 correction: the classification-report table's accuracy row now reads 0.9617 (the published run's 0.9597 was printed there in error; the paper already used 0.9617). |
| `graphs/` | Figures fig01–fig09 (PNG). fig01–fig05 byte-identical to the published github figures (split-independent); fig06–fig08 restaged with local numbers (titles computed from `len(yte)` — the Phase 7+8 "test n = 758" title failure is fixed); fig09 new in Phase 12 (LightGBM gain importance, top 15 of 59). |
| `Dataset_Audit.md` | Phase 2 dataset audit: inventory, duplicates, dHash audit, invariant-hash residual, licence gap, feature-CSV integrity. |
| `Code_Audit.md` | The 7 Phase 3 code issues + fixes; clean-kernel re-execution record; corrected-notebook verification. |
| `Statistical_Audit.md` | CIs, McNemar tests, grouped CV, ablation, calibration, baselines, test-selection disclosure, label-noise bound. |
| `Methodology_Audit.md` | Dataset, splitting, leakage controls, validation design, domain scope, limitations (C-1–C-10). |
| `Literature_Review.md` | Critical synthesis of the 14 sources actually found and read in Phase 4, incl. the Xue et al. and starter-notebook verification limits. |
| `Gap_Analysis.md` | Dataset-scope gap only (what was unanswered, now answered; what the gap is not; remaining open gaps). |
| `Novelty_Assessment.md` | Novelty verdicts A–J; strongest defensible contribution statement (restated with local numbers per D-1); what is NOT novel. |
| `Reviewer_Simulation.md` | Phase 11 simulated peer review (three reviewers, all Major revision) reproduced in full, with a delivery header recording what Phase 12 fixed. |
| `Verification_Checklist.md` | Phase 14 QC results per deliverable (PASS/FAIL with counts), the §7.2 correction record, licence status, and the Section 18 status recommendation. |
| `SHA256SUMS.txt` | SHA-256 checksums for every file in this folder except itself (a file cannot contain its own hash). Verify with `sha256sum -c SHA256SUMS.txt` from inside `Alg/`. |

## How to reproduce

1. Download the dataset (xuetong111/papaya-ripeness-rgb, Kaggle — licence/attribution pending, see above) into `data/` beside the notebook. In the original Kaggle notebook the data live under `/kaggle/input/datasets/xuetong111/papaya-ripeness-rgb`.
2. Open `59-final.ipynb` and run all cells top to bottom (clean kernel; ~2.5 min CPU-only in the audit environment: Python 3.12, scikit-learn 1.9.1, LightGBM 4.7.0, XGBoost 3.4.1; all randomness seeded, seed 42). The published environment was numpy 2.1.3 / pandas 2.3.3 / opencv 4.14.0 / scikit-learn 1.6.1 — under it the split (and therefore the headline) changes to 2,281/763/745 and test 0.9597; local numpy/pandas/opencv/LightGBM versions were not recorded in the audit record and are stated only as scikit-learn 1.9.1.
3. The notebook was already executed clean from a clean kernel in Phase 12 (138.3 s, 0 errors); re-execution is **not** required to use this package, and was not repeated in Phase 14.
4. Note: running the notebook in the project folder overwrites `results_summary.csv` with the notebook's 1-row version; the original 9-row file (which carries the 8 pilot models' scores) is preserved separately and is not shipped here — the scores are in REPORT-corrected.md §7.1.
5. Verify integrity: `cd Alg && sha256sum -c SHA256SUMS.txt` (all files must report OK).

## Status

Recommended Section 18 status: **VERIFIED WITH LIMITATIONS** — see Verification_Checklist.md §6 for the justification (licence placeholder open + disclosed limitations; notebook executes clean and every headline number reproduces).
