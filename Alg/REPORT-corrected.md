# Papaya Ripeness Classification — Corrected Report

## 1. Title

**Papaya Ripeness Classification**

Classifying papaya ripeness (ripe vs unripe) from RGB photos with handcrafted colour and texture features and classical machine learning — no deep learning, no depth maps.

> [LICENCE/ATTRIBUTION — PENDING USER RULING: the dataset page asks authors to cite the original sources (Roboflow Papaya-maturity v15; Fruit Image Dataset, CC0) and states their licences still apply; no licence is stated for the dataset itself. No attribution is invented here.]
>
> **This report is not submittable for publication until the licence/attribution question is ruled on.** See §6 and §11.

*Corrected report (Phase 12, 8 Dec 2026).* This report restages the original REPORT.md on the verified local run (scikit-learn 1.9.1) as the primary run, per coordinator decision D-1. The original report headlined the published Kaggle run (scikit-learn 1.6.1); every number that changes between the runs is restated below, and the published-run numbers are disclosed alongside their local counterparts with the cause (the sklearn version changes the `StratifiedGroupKFold` split, not a code defect). No verified number has been changed: every value below traces to the final notebook `59-final.ipynb` (41 code cells, 0 markdown, 0 comments, executed 1–41 with 0 errors), to the audit refits of Phases 5+6/9+10 (labelled as such where they apply), or to the dataset page as cited.

## 2. Abstract

This project classifies papaya ripeness from 4,116 RGB images in 2 classes (ripe 2,057, unripe 2,059), totalling about 242 MB. After a readability check (0 unreadable), an exact-duplicate audit by MD5 and pixel hash (153 duplicate groups, 218 extra copies) and a near-duplicate label-conflict audit by dHash (105 direct cross-class near-duplicate pairs involving 116 files carrying contradictory labels), 327 files are removed and 3,789 images are ready — ready under the plain-dHash audit only (see the label-noise note below). 59 handcrafted features are extracted per image (RGB/HSV/LAB colour moments, colour ratios, 24-bin colour histograms, uniform LBP texture, edge density, gradients), and the data are split grouped by dHash group (train 2,273 / val 758 / test 758) with zero group overlap between splits. Nine classical models were compared in the model-selection run; only LightGBM is kept in the final notebook.

**Honest headline result: LightGBM (300 trees, learning rate 0.05, 31 leaves) test accuracy = 0.9617 (729 of 758), Wilson 95% CI [0.9456, 0.9732], macro-F1 0.9616 (bootstrap 95% CI [0.9472, 0.9749]), ripe-class F1 0.9594, ROC-AUC 0.9927, precision 0.9828, recall 0.9372, train accuracy 1.0, validation accuracy 0.9591, 3-fold grouped CV mean 0.9411 ± 0.0099.** That beats the local majority baseline (always predicting unripe, the largest test class at 392 of 758, would score 0.5172) by about 44 points, and the quality gate passes: the train–test gap is 0.0383 (inside the 0.05 tolerance). The final 3-sample demo scores 3 of 3 — one unripe and two ripe test images — and it is reported as it ran.

**Label-noise note, stated with the headline.** Cleaning is complete under plain dHash (105 pairs / 116 files removed). Under the flip/rotation-invariant dHash prescribed by the dataset page, 55 further files remain in the cleaned set, 19 of them in the test split (2.5% of test labels suspect). All 19 are currently predicted correct, so excluding them gives 0.9608 (−0.0009); if all 19 filed labels were wrong, the true test accuracy would be 0.9367 at worst. A sensitivity retrain without the 55 files scores 0.9635 on the remaining 739 test images, against 0.9608 for the original model on the same 739 — the headline is unchanged at 0.9617 (see §7.7).

**Test-selection note, stated with the headline.** The model was selected using pilot test accuracies, regularisation was rejected on test performance, and the quality gate uses the test set; the headline is therefore a maximum over nine models and mildly optimistic. The unbiased estimate is the grouped CV (0.9411 ± 0.0099), which corroborates the choice (LightGBM is best on CV as well as test). See §8.

**Operational note.** Accuracy is not the number that matters most on a grading line: ripe recall is 0.9372 (343 of 366), Wilson 95% CI [0.9075, 0.9578], against unripe recall 0.9847 (386 of 392), Wilson [0.967, 0.993] — the intervals do not overlap, so the asymmetry is real. The expensive error (unripe sold as ripe) is rare (6 images), but the model is worst where it matters: 23 ripe images are missed as unripe. Ripe recall, not accuracy, leads the operational reading in §7.2 and §8.

**Published run, disclosed alongside.** The published Kaggle run (scikit-learn 1.6.1) gives test accuracy 0.9597 (715 of 745), Wilson 95% CI [0.9431, 0.9716], CV 0.9575 ± 0.0026, ripe-class F1 0.9588, macro-F1 0.9597, ROC-AUC 0.9909. The two runs agree within sampling error (the CIs overlap almost completely); the difference is a sklearn-version change in the `StratifiedGroupKFold` split, not a code defect. The published run cannot be re-executed in the current environment (scikit-learn 1.9.1); its numbers are verified by internal consistency and cross-file agreement only.

**Scope of the result.** This is a result about sorting two community-labelled classes of photographs, not about grading ripeness itself: labels come from folder names with no instrumental ground truth (no firmness, Brix, or colourimeter reading was ever taken), the commercially central half-ripe grade does not exist in the task, and no test image comes from a field, orchard, packing line, new cultivar, new camera, or new season. The model generalises to unseen images from the same two sources; nothing more is claimed.

This is the first full model built on the RGB images of this dataset: the one prior notebook on it is the dataset owner's own RGB + Depth starter, which demonstrates file pairing, samples, near-duplicate grouping and an 18-feature colour baseline with cross-validation only — no held-out test set, no final model, no noise audit. The published reference study on the same collection (Xue et al., under review 2026) used 29 hand-crafted features and 5 classifiers with grouped cross-validation. This project is the first grouped train/val/test evaluation with a held-out test set on these images, the first cross-class *near-duplicate* label-conflict audit (the dataset page already knew of 4 exact conflicts; this audit finds the near-duplicate ones), and the first LightGBM model on these images. Its headline sits in the same region as the reference benchmark's best grouped-CV weighted F1 (0.958) — a tie across different protocols, not a win: the interesting result is that RGB alone, with no depth and no GPU, matches the depth-assisted benchmark. See §3 and §11.

## 3. Gap

Papaya ripeness is a colour problem with a leakage trap, and the gap this project measures is how far a careful classical model gets when the trap is closed:

- **No full model existed for the RGB images alone.** The dataset owner's starter notebook pairs the RGB images with their depth maps and runs an 18-feature colour + RandomForest cross-validation baseline, but it reports no held-out test accuracy and keeps no final model. The reference study (Xue et al.) reports grouped cross-validation on five fruits, not a held-out test on papaya alone. Nobody had reported a held-out test score for a model trained on the papaya RGB images with a grouped split.
- **Near-duplicates leak across random splits.** The collection contains burst photos and near-copies of the same fruit: 3,219 dHash groups cover the 4,116 images, 1,228 images sit in multi-image groups, and the largest group has 82 images. A random split puts copies of the same photo in training and test, and the reference study warns this inflates scores (their RandomForest grouped-CV weighted F1 0.918 on a random split vs 0.876 grouped, on a five-fruit collection). This project measures the grouped-split score, not the inflated one.
- **The labels themselves disagree.** 105 direct cross-class near-duplicate pairs — the same photo filed under both labels — mean 116 files carry contradictory labels. No earlier work on this dataset reported or removed them; the starter's grouping runs within each class only, so it cannot find them.
- **Small web images are a resolution trap.** 400 images are small web photos (under 400 px) and all 400 are ripe, so image size would leak the label if used as a feature. The project keeps size out of the features and measures accuracy separately on small and large test images.

## 4. Innovation

The project does five things that had not been done on this dataset before:

1. **First full model on the RGB images of this dataset.** The owner's starter is a demonstration with cross-validation only; this is the first trained final model (LightGBM) evaluated on a held-out test set with a grouped split, cross-validation, a quality gate and a prediction demo.
2. **A different model set, deliberately.** 59 handcrafted features (colour moments in RGB, HSV and LAB; colour ratios; 24-bin colour histograms; uniform LBP texture; edge density; gradients) with nine classical models compared — LightGBM, XGBoost, SVM RBF, Random Forest, MLP and Logistic Regression — no neural network, no depth maps, no pretrained weights. Feature extraction runs at about 0.01 seconds per image on CPU. The feature claim is now measured, not asserted: an in-notebook ablation (§7.6) shows colour-only already reaches 0.9485, texture-only 0.7269, and removing all 10 LBP features costs exactly 0.0000 on test and CV — 59 → 49 features with no loss; LBP is kept only to preserve the original 59-feature pipeline. Gain and permutation importance (§7.6, fig09) show the model is driven by the colour ratios and channel spreads (`r_g_ratio`, `a_std`, `bb_std`), not by the a\* mean alone.
3. **Cross-class near-duplicate label-conflict audit nobody had reported.** Exact duplicates by MD5 and pixel hash agree exactly (153 groups, 218 extra copies); dHash grouping finds 14 cross-class groups covering 249 files, and a direct-pair check isolates 105 conflicting pairs involving 116 files — the same photo under both labels. All 116 are removed before training, plus the 218 exact-duplicate copies. The audit is the first cross-class *near-duplicate* audit on this dataset: the dataset page already knew of 4 exact conflicts, and this audit goes beyond them. Under the page's flip/rotation-invariant dHash, 55 further files remain in the cleaned set (19 in test); see §2 and §7.7.
4. **Grouped evaluation with proof.** The split is grouped by dHash group (StratifiedGroupKFold, train 2,273 / val 758 / test 758) with zero group overlap printed for every pair of splits. The leakage claim is measured cleanly, not by cross-model comparison: the grouped-vs-random gap quoted previously (0.0078) compares different models on different tables and test sets and is not a leakage measurement. The same-model LightGBM gap is 0.0024 (random-split pilot test 0.9641, n=585, vs grouped test 0.9617, n=758), and the two pilots differ in table size (3,897 vs 3,789 rows) and test size, so the gap is indistinguishable from zero. A clean same-test-set measurement in the final notebook (cell 40, §7.7) gives a gap of −0.0053: the random-split model scores 0.9565 on the same 758 test images, *worse* than the grouped model's 0.9617. There is no measured leakage inflation on this split.
5. **Resolution-robustness check.** Test accuracy is reported separately for the 76 small web images (0.9737) and the 682 large images (0.9604), and a train-on-large-only run shows small-image accuracy would fall to 0.8553 without the small images in training — so the 324 small images stay in training. One confound is stated plainly: size, source, and photo style cannot be separated (small ≡ web / Fruit Image Dataset, large ≡ Roboflow), so "small images are easier" is not interpretable as a resolution effect; the informative comparison is within ripe (web 0.9737 vs Roboflow ripe 0.9276).

## 5. Methodology

All steps are in the notebook, in order, with no markdown cells and no comments — the code and its printed outputs are the record. The final notebook has 41 code cells: the original 36 (with the five hard-coded verdict cells corrected to compute their lines from the run's own variables), plus five new cells (37–41: uncertainty, feature importance, ablation, clean random-vs-grouped measurement, sensitivity retrain) and a revised demo cell (36) that spans both classes.

1. **Load and inspect.** Find the dataset root (the loader tries the standard input mount first, then a recursive glob, then local fallbacks), print the 11 zip-part folders, and count the images: ripe 2,057, unripe 2,059, total 4,116.
2. **Check class balance.** Ripe share 0.4998, unripe share 0.5002, balance ratio 0.999 — the classes are almost exactly balanced; labels come from the class folder names.
3. **Check image dimensions.** 80 distinct width × height pairs; most common (800, 800): 3,716; then (162, 108): 64, (140, 140): 50, (162, 91): 36, (162, 121): 33, (93, 140): 25, (162, 119): 13, (162, 85): 8. Small images (under 400 px): 79 distinct sizes, 400 images, all 400 in the ripe folder, 0 in the unripe folder.
4. **Check file sizes.** File size KB: min 1.3, median 54.7, max 232.4, mean 60.1; total size 241.6 MB.
5. **Check counts against the published counts.** Expected total files (dataset page): 4,116; found: 4,116; missing: 0. Non-JPG files: 0. Tabular metadata files: none (labels come from folder names). Missing values: not applicable, image dataset with folder labels.
6. **Check readability.** Open every file: 0 unreadable or corrupt images out of 4,116. The inventory (size, brightness, MD5, pixel hash, dHash per image) is built in one pass and saved to `inventory.csv`.
7. **Check brightness.** Ripe brightness mean 137.3 (std 40.0, min 27.2, max 240.5); unripe mean 112.7 (std 32.1, min 23.6, max 238.1). Near-black images (mean < 15): 0. Near-white images (mean > 245): 0. Brightness outliers: none found.
8. **Check exact duplicates.** Group by MD5: 3,898 unique contents, 153 exact duplicate groups, 218 extra copies beyond the first, largest group 4. Group by 32×32 grey pixel hash: the same 153 groups and 218 extra copies — byte MD5 and pixel hash agree exactly.
9. **Check cross-class exact duplicates.** Of the 153 exact-duplicate groups, 1 spans both classes: ripe `718.jpg` and unripe `1219.jpg` are the same file by byte MD5 and pixel hash. The dataset page claims 4 images appear in both class folders; only this 1 exact pair (2 files) is verified — the page claim could not be verified by byte or pixel hash.
10. **Group near-duplicates by dHash.** Perceptual hash (Hamming distance at most 6, single-linkage): 3,219 groups; 1,228 images (29.8%) in multi-image groups; largest group 82. The dataset page reports 3,217 groups, 1,265 images in multi groups, largest 49 — this run matches the page group count closely; the largest group is bigger because single-linkage chaining merges burst sequences.
11. **Check cross-class near-duplicates.** 14 dHash groups span both labels (249 files). The largest cross-class group has 82 images (ripe 55, unripe 27) with max pairwise Hamming 34 and mean 12.5 — the group ends are not near-duplicates, so single-linkage chaining over-merges. The direct-pair check (Hamming at most 6) isolates 105 cross-class near-duplicate pairs involving 116 files: the same photo with contradictory labels.
12. **Clean.** Drop 116 files for label conflict and 218 exact-duplicate copies (overlap 7, total dropped 327). Cleaned: 3,789 images (ripe 1,827, unripe 1,962) in 3,213 dHash groups, 324 small web images remaining. Training uses only this cleaned set. Cleaning is complete under plain dHash only: under the flip/rotation-invariant dHash prescribed by the dataset page, 55 further files remain in the cleaned set, 19 of them in the test split (2.5% of test labels suspect); see §2 and §7.7.
13. **Extract 59 handcrafted features per image.** Each image is resized to 64 × 64 and reduced to: RGB/HSV/LAB channel means and standard deviations (18), colour ratios and red fraction (4), 24 colour-histogram bins (8 per channel × 3 channels), 10 uniform-LBP texture bins, edge density and gradient mean/std (3). Feature extraction is cached to `features.csv` with a row-count cache key. Image size is NOT a feature: all 324 small web images are ripe, so size would leak the label.
14. **Show sample images and channel statistics.** Sample grids (8 ripe, 8 unripe, small images), per-channel RGB/HSV/LAB tables, and the a\* distribution plot. The LAB a\* mean (green-to-red tone) is the strongest single colour signal: ripe mean 131.76, unripe mean 116.78.
15. **EDA, per feature group (23 cells total).** Inventory, sizes, file sizes, sample grids, completeness, corrupt check, brightness, MD5 + pixel-hash duplicate scans, cross-class exact pair, dHash groups, cross-class near-duplicate analysis, cleaning, RGB/HSV/LAB statistics, a\* plot, and the feature definition — each printed as a table with the key comparison called out, and plotted.
16. **Readiness check.** Files found at start 4,116; unreadable removed 0; exact duplicates removed 218; label-conflict files removed 116; ready files 3,789; missing values in the feature table 0; all 2 classes present. The cleaned set is ready under the plain-dHash audit; it is not conflict-free under the invariant audit (55 files remain — see step 12).
17. **Split.** Grouped 5-fold StratifiedGroupKFold (shuffle, seed 42): fold 0 is the test set, fold 1 the validation set, folds 2–4 the training set — train 2,273, val 758, test 758; per-class counts recorded; train/val, train/test and val/test group overlap all 0.
18. **Train.** LightGBM (300 trees, learning rate 0.05, 31 leaves, random_state 42, 2 threads) on the raw handcrafted features — features are used raw; no scaler is fitted anywhere in the pipeline. (The pilot LR/SVM/MLP pipelines do use `StandardScaler`; that belongs to the model-selection run, not to the final model.) 3-fold StratifiedGroupKFold cross-validation (shuffled, seed 42) on the training set only. Eight other models (XGBoost; SVM RBF; Random Forest; two regularised XGBoost variants; MLP; MLP with early stopping; Logistic Regression) were tried in the model-selection run and removed for scoring below the kept model; the final notebook keeps only LightGBM. The model was selected on pilot test accuracies and the regularisation decision was made on test performance, so the headline is a mildly optimistic selected-model estimate; the grouped CV corroborates the choice (see §8).
19. **Learning curve.** Train and validation accuracy at 4 training-group fractions (0.25, 0.5, 0.75, 1.0).
20. **Overfit-fix attempt.** A regularised LightGBM (200 trees, 15 leaves, min child samples 40, reg lambda 5.0) is tried and honestly rejected: it lowers test accuracy and does not close the gap.
21. **Final evaluation.** Full classification report on the 758 test images, confusion matrix, ROC curve, and the per-class error counts.
22. **Resolution robustness.** Test accuracy on the 76 small web images vs the 682 large images, plus a train-on-large-only run that shows what happens to small-image accuracy when the small images leave training.
23. **Quality gate and summary.** The gate prints the test accuracy, CV mean and std, F1, ROC-AUC, train–test gap and the PASS verdict, together with the test-selection and label-noise disclosures; the kept model's scores are written to `results_summary.csv`.
24. **Final demo.** The best model predicts three test images spanning both classes (the first unripe test image and the first two ripe test images), with the predicted and true label and a CORRECT/WRONG verdict printed next to each.
25. **New in the final build — uncertainty (cell 37).** Wilson 95% CI on test accuracy and per-class recalls; bootstrap 95% CI (10,000 resamples, seed 42) on macro-F1; local majority baseline.
26. **New in the final build — feature importance (cell 38, fig09).** LightGBM gain importance (top 15 of 59) and permutation importance (top 10, mean accuracy drop over 10 repeats on the test set).
27. **New in the final build — ablation (cell 39).** LightGBM refit on seven feature subsets with the same split and hyperparameters (§7.6).
28. **New in the final build — clean random-vs-grouped measurement (cell 40).** One extra random split of the same 3,789 rows with the same test set (§7.7).
29. **New in the final build — sensitivity retrain (cell 41).** The same grouped split and LightGBM with the 55 invariant-conflict files removed (§7.7).

**Known defect, disclosed here — and fixed in the final notebook.** Hard-coded lines in five cells of the published notebook carried the local verification run's numbers instead of computing them from the fresh run, so the published notebook's stored outputs printed local numbers in those five places while the computed cells printed the correct published numbers:

1. Cell 28 (learning curve): the verdict sentence printed "gap 0.0383 is inside tolerance" — hard-coded; the same cell's computed line above it printed the correct published gap, 0.0403.
2. Cell 29 (regularisation attempt): the sentence printed "regularisation LOWERED test accuracy (0.9617 to 0.9472)" and "the 0.0383 gap" — both hard-coded local values; the computed lines above printed the correct published values (baseline test 0.9597, regularised test 0.949, gap 0.0403).
3. Cell 31 (final evaluation): the confusion-matrix and ROC figure titles printed "test n = 758" — hard-coded; the plotted data were the published 745-image test set. The error lines printed "6 unripe images called ripe, 23 ripe images called unripe" and "343 of 366 ripe test images correct, 23 missed as unripe" — hard-coded; the computed confusion matrix in the same cell showed the correct published errors, 11 and 19, with 349 of 368 ripe test images correct.
4. Cell 32 (resolution check): the sentence printed "small-image accuracy falls to 0.8553" — hard-coded local value; the computed line above printed the correct published value, 0.9143.
5. Cell 35 (headline): the HEADLINE line printed "test accuracy 0.9617 on 758 held-out images, grouped CV 0.9411", the SPLIT line printed "train 2273, validation 758, test 758", the GAP line printed "random-split test 0.9675 falls to grouped 0.9617 … CV falls further to 0.9411", and the ERRORS line printed "6 unripe called ripe, 23 ripe called unripe; ripe recall 0.9372 is the weaker side" — all hard-coded local values. Two further cautions on that GAP line: the 0.9675 random-split figure is the random-split pilot's best model (MLP), not LightGBM's random-split score, so it is not a same-model comparison; and the published grouped numbers are test 0.9597 on 745 with CV 0.9575 ± 0.0026.

The defect is fixed in the final notebook: every printed number is now computed from the run's own variables (the corrected notebook `59-corrected.ipynb` made this change; the final notebook carries it), and the figure titles are computed from `len(yte)` — fig07 and fig08 now correctly read "test n = 758" for the local run. The published run's numbers are the ones in the quality-gate cell (cell 33) of the published notebook, the summary table, `github/results_summary.csv`, the original REPORT and the README. This corrected report headlines the local run instead, and discloses the published run alongside it.

## 6. Dataset

| Item | Value |
|---|---|
| Images | 4,116 JPG files, about 242 MB total; updated about 27 Oct 2026 (39 days before this build) |
| Classes | Ripe 2,057; unripe 2,059 — almost exactly balanced (ripe share 0.4998) |
| Layout | 11 zip-part folders (`dataset_ripe_papaya_part01of05` … `dataset_unripe_papaya_part06of06`), each holding `dataset/Ripe & Unripe Fruits/<class>/` |
| File sizes | Min 1.3 KB, median 54.7 KB, max 232.4 KB, mean 60.1 KB; total 241.6 MB |
| Dimensions | 80 distinct width × height pairs; most common (800, 800): 3,716; small images (under 400 px): 79 sizes, 400 images — all in the ripe folder |
| Unreadable | 0 files |
| Exact duplicates | 153 groups by MD5 (218 extra copies, largest group 4); pixel hash agrees exactly |
| Cross-class exact duplicates | 1 group (2 files): ripe `718.jpg` = unripe `1219.jpg`; the page claim of 4 images in both folders could not be verified |
| Near-duplicate groups (dHash) | 3,219 groups; 1,228 images (29.8%) in multi-image groups; largest group 82 |
| Cross-class near-duplicates | 14 groups (249 files); 105 direct pairs (Hamming at most 6) involving 116 files with contradictory labels |
| After cleaning | 3,789 ready files (ripe 1,827, unripe 1,962) in 3,213 dHash groups; 324 small web images remaining — ready under plain dHash; 55 further files remain under the invariant audit (19 in test) |
| Split (local run) | Grouped 5-fold StratifiedGroupKFold, seed 42: train 2,273 / val 758 / test 758; zero group overlap between splits |
| Features | 59 handcrafted features per image (62 columns with label, group, is_small) |
| Prior work | One prior notebook: the dataset owner's own RGB + Depth starter (9 cells, cross-validation baseline only, no held-out test set — description as stated on the dataset page, not independently verified; the linked repository was not opened); the reference study (Xue et al., under review 2026) used 29 hand-crafted features and 5 classifiers with grouped cross-validation |
| Licence / attribution | [LICENCE/ATTRIBUTION — PENDING USER RULING: the dataset page asks authors to cite the original sources (Roboflow Papaya-maturity v15; Fruit Image Dataset, CC0) and states their licences still apply; no licence is stated for the dataset itself. No attribution is invented here.] |

Files per zip-part folder (found = published counts, all match):

| Zip-part folder | Files |
|---|---|
| dataset_ripe_papaya_part01of05 | 328 |
| dataset_ripe_papaya_part02of05 | 463 |
| dataset_ripe_papaya_part03of05 | 598 |
| dataset_ripe_papaya_part04of05 | 518 |
| dataset_ripe_papaya_part05of05 | 150 |
| dataset_unripe_papaya_part01of06 | 382 |
| dataset_unripe_papaya_part02of06 | 259 |
| dataset_unripe_papaya_part03of06 | 261 |
| dataset_unripe_papaya_part04of06 | 446 |
| dataset_unripe_papaya_part05of06 | 469 |
| dataset_unripe_papaya_part06of06 | 242 |
| **Total** | **4,116** |

Most common image sizes:

| Size (w × h) | Images |
|---|---|
| (800, 800) | 3,716 |
| (162, 108) | 64 |
| (140, 140) | 50 |
| (162, 91) | 36 |
| (162, 121) | 33 |
| (93, 140) | 25 |
| (162, 119) | 13 |
| (162, 85) | 8 |

Brightness per class — ripe images are brighter on average:

| Class | Mean | Std | Min | Max |
|---|---|---|---|---|
| Ripe | 137.3 | 40.0 | 27.2 | 240.5 |
| Unripe | 112.7 | 32.1 | 23.6 | 238.1 |

Near-black images (mean < 15): 0. Near-white images (mean > 245): 0. Brightness outliers: none found.

![Ripe sample images](figures/fig01.png)

![Unripe sample images](figures/fig02.png)

![Small web images](figures/fig03.png)

Two of the small images are dataset content, not project annotations: panel 103.jpg is a composite scientific figure (a ripeness-stage chart plus cracked-skin close-ups), and panel 106.jpg shows a person at a table with papayas. The 400 small images are all ripe — a sampling skew, not a resolution finding on its own: size, source, and photo style cannot be separated (small ≡ web / Fruit Image Dataset, large ≡ Roboflow).

Mean RGB channel values per class — ripe images are redder and brighter:

| Channel | Ripe mean | Ripe std | Unripe mean | Unripe std |
|---|---|---|---|---|
| r_mean | 155.23 | 43.96 | 108.96 | 33.08 |
| g_mean | 135.86 | 40.25 | 121.83 | 30.96 |
| b_mean | 96.36 | 43.86 | 77.31 | 38.55 |
| r_std | 57.81 | 14.77 | 55.64 | 12.22 |
| g_std | 55.27 | 11.76 | 57.32 | 9.95 |
| b_std | 63.35 | 23.04 | 53.70 | 18.72 |

![RGB channel histograms per class](figures/fig04.png)

Mean HSV / LAB channel values per class:

| Channel | Ripe mean | Ripe std | Unripe mean | Unripe std |
|---|---|---|---|---|
| h_mean | 35.85 | 21.02 | 45.07 | 15.30 |
| s_mean | 112.24 | 44.41 | 117.11 | 47.09 |
| v_mean | 161.41 | 41.31 | 128.88 | 31.21 |
| l_mean | 145.38 | 39.55 | 123.64 | 30.70 |
| a_mean | 131.76 | 8.14 | 116.78 | 9.59 |
| bb_mean | 150.67 | 13.27 | 149.70 | 12.07 |

LAB a\* (green-to-red tone) is the strongest single colour signal: ripe mean is far above unripe mean. Green separates the classes most in the RGB channels.

![LAB a-star mean distribution by class](figures/fig05.png)

Top 10 features by absolute correlation with the label:

| Feature | Correlation |
|---|---|
| a_mean | 0.6426 |
| red_frac | 0.6135 |
| r_g_ratio | 0.5993 |
| hist_c0_b2 | -0.5285 |
| r_mean | 0.5128 |
| hist_c0_b6 | 0.4102 |
| v_mean | 0.4076 |
| hist_c0_b3 | -0.3913 |
| hist_c0_b7 | 0.3750 |
| a_minus_b | 0.3679 |

Strongest feature-pair correlations were checked in the notebook; the feature set carries redundancy (colour channels move together), which the gradient-boosted model handles.

Split counts per class (local run):

| Class | Train | Val | Test |
|---|---|---|---|
| Ripe (1) | 1,095 | 366 | 366 |
| Unripe (0) | 1,178 | 392 | 392 |
| **Total** | **2,273** | **758** | **758** |

Group overlap train/val: 0. Group overlap train/test: 0. Group overlap val/test: 0.

(Published run, for reference: train 2,281 / val 763 / test 745; ripe 1,078 / 381 / 368; unripe 1,203 / 382 / 377; zero group overlap.)

## 7. Results

### 7.1 Model comparison (local run, test set, 758 held-out images)

| Model | Test Acc | CV mean ± std | F1 (ripe-class) | ROC-AUC |
|---|---|---|---|---|
| **LightGBM (300 trees, learning rate 0.05, 31 leaves)** | **0.9617** | **0.9411 ± 0.0099** | **0.9594** | **0.9927** |
| XGBoost (300 trees, max depth 5, learning rate 0.05, subsample 0.8, colsample 0.8) | 0.9499 | 0.9318 | 0.9463 | 0.9915 |
| SVM (RBF, C=1.0) | 0.9459 | 0.9142 | 0.9427 | 0.9871 |
| Random Forest (300 trees, max depth 12) | 0.9459 | 0.9230 | 0.9428 | 0.9904 |
| XGBoost regularised (250 trees, max depth 4, reg lambda 2.0, subsample 0.8, colsample 0.8, min_child_weight 3) | 0.9459 | 0.9287 | 0.9422 | 0.9894 |
| MLP (64, 32) | 0.9446 | 0.9349 | 0.9421 | 0.9830 |
| XGBoost regularised (200 trees, max depth 3, reg lambda 2.0, subsample 0.8, colsample 0.8, min_child_weight 5) | 0.9420 | 0.9164 | 0.9380 | 0.9873 |
| MLP (64, 32, alpha 0.001, early stopping, validation_fraction 0.1, n_iter_no_change 20) | 0.9235 | 0.9186 | 0.9185 | 0.9718 |
| Logistic Regression | 0.8905 | 0.8817 | 0.8819 | 0.9555 |

CV is 3-fold StratifiedGroupKFold cross-validation on the training set only; the CV column shows the mean only for the eight non-kept models (no standard deviation was recorded for them in the model-selection run). All nine rows are on the same local split (test n = 758), so this table is a like-for-like comparison — unlike the original report, where the LightGBM row was the published run and the other eight rows were the local run.

A classifier that always predicted unripe, the largest test class (392 of 758), would score 0.5172 — the kept model beats that by about 44 points. Eight of nine models clear 90% on the grouped test, so the selection rule applied was **highest grouped-test accuracy, corroborated by grouped CV** — not a 90% threshold, which would keep eight models. LightGBM is best on test, CV, ripe-class F1, and ROC-AUC. Two qualifications: validation accuracy would pick XGBoost (0.9631 vs LightGBM 0.9591), and the random-split pilot would pick MLP (0.9675 vs 0.9641) — the "best model" depends on which split and which set you ask. The paired comparison against the closest rival is close: McNemar LightGBM vs XGBoost, discordant 12–3, paired difference +9 images, exact p = 0.0352 (nominal; only the Random Forest comparison, p = 0.0075, survives Bonferroni correction for 4 tests). These p-values come from the Phase 5+6 audit refit, not from the notebook.

Published run, for reference: LightGBM test accuracy 0.9597, CV 0.9575 ± 0.0026, ripe-class F1 0.9588, macro-F1 0.9597, ROC-AUC 0.9909 (n = 745). The other eight models were never run on the published split, so no published-run comparison of the nine exists; the earlier wording ("the one model above 90% on the published run") is withdrawn.

### 7.2 Classification report (LightGBM, local test set)

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| Unripe | 0.94 | 0.98 | 0.96 | 392 |
| Ripe | 0.98 | 0.94 | 0.96 | 366 |
| **Accuracy** | | | **0.9617** | **758** |
| **Macro avg** | **0.96** | **0.96** | **0.96** | **758** |
| **Weighted avg** | **0.96** | **0.96** | **0.96** | **758** |

(The 2-dp rows match the notebook's printed classification report exactly; the accuracy row shows the 4-dp value 0.9617 for consistency with the headline. F1s at full precision: ripe-class F1 0.9594, macro-F1 0.9616.)

**Ripe recall leads the operational reading.** Lowest recall class: ripe 0.9372 (343 of 366 correct, 23 missed as unripe), Wilson 95% CI [0.9075, 0.9578]. Highest recall class: unripe 0.9847 (386 of 392 correct, 6 missed as ripe), Wilson [0.967, 0.993]. The intervals do not overlap: the model is genuinely worse on ripe than on unripe. The two error types have opposite costs on a grading line — 6 unripe images sold as ripe against 23 ripe images discarded as unripe — and no threshold tuning or cost-weighted operating point was applied; that is future work (§10).

![Confusion matrix](figures/fig07.png)

![ROC curve](figures/fig08.png)

Figure titles are computed from the test set size and now read "test n = 758" for the local run, matching the plotted data (confusion matrix [[386, 6], [23, 343]]; ROC-AUC 0.9927). In the published package both titles wrongly read "test n = 758" over a 745-image test set; the defect is fixed by restaging with the local numbers.

### 7.3 Learning curve (LightGBM, local run)

| Fraction of training groups | Train rows | Train acc | Val acc |
|---|---|---|---|
| 0.25 | 579 | 1.0 | 0.9235 |
| 0.5 | 1,165 | 1.0 | 0.9420 |
| 0.75 | 1,714 | 1.0 | 0.9644 |
| 1.0 | 2,273 | 1.0 | 0.9591 |

Validation accuracy rises overall with more training groups (0.9235 → 0.9591), with a small dip at the full fraction (0.9644 → 0.9591) — the rise is not monotone. Training accuracy sits at 1.0 throughout, which is the mild memorisation the quality gate notes, but the gap to validation stays inside tolerance.

![Learning curve](figures/fig06.png)

(Published run, for reference: rows 592 / 1,173 / 1,752 / 2,281; val 0.8807 / 0.9476 / 0.9463 / 0.9567, with the dip at the 0.75 fraction.)

### 7.4 Resolution robustness (local test set)

| Test subset | Images | Accuracy |
|---|---|---|
| Small web images (all ripe) | 76 | 0.9737 |
| Large images | 682 | 0.9604 |

Train on large images only (n = 2,078): test small accuracy 0.8553, test large accuracy 0.9560. Without the small images in training, small-image accuracy falls — so the 324 small web images must stay in training for resolution robustness. The model holds up on both resolutions when small images are in training.

The confound, stated plainly: size, source, and photo style cannot be separated — all 400 small images are web / Fruit Image Dataset photos and all large images are Roboflow photos — so the small-vs-large gap (0.9737 vs 0.9604) is not interpretable as a resolution effect, and the class mixes differ (all 76 small test images are ripe). The informative comparison is within ripe: web ripe 0.9737 vs Roboflow ripe 0.9276 — product photos are easier, and cross-source transfer fails without target-source training data (0.8553 above).

(Published run, for reference: small 70 @ 0.9429; large 675 @ 0.9615; large-only train n = 2,088: small 0.9143, large 0.9644.)

### 7.5 Regularisation attempt (local run)

| Model | Train | Val | Test | CV mean | Gap |
|---|---|---|---|---|---|
| Baseline LightGBM (300 trees, 31 leaves) | 1.0 | 0.9591 | 0.9617 | 0.9411 | 0.0383 |
| Regularised LightGBM (200 trees, 15 leaves, min child 40, reg lambda 5.0) | 0.9978 | 0.9459 | 0.9472 | 0.9270 | 0.0506 |

Regularisation lowered test accuracy (0.9617 to 0.9472) and widened the gap (0.0383 to 0.0506, above the 0.05 tolerance), so it is rejected and the baseline is kept. Training accuracy of 1.0000 with a 0.0383 gap is mild memorisation that is not harmful on these splits, since CV and test agree — not evidence of "no overfitting" in the strong sense.

(Published run, for reference: baseline 1.0 / 0.9567 / 0.9597 / 0.9575 / gap 0.0403; regularised 0.9982 / 0.9463 / 0.9490 / 0.9413 / gap 0.0493.)

### 7.6 Feature importance and ablation (new in the final build)

**Feature importance (final notebook cell 38, fig09).** LightGBM gain importance, top 15 of 59:

| Feature | Gain |
|---|---|
| r_g_ratio | 15558.1 |
| a_std | 2913.0 |
| bb_std | 2681.2 |
| h_std | 846.0 |
| red_frac | 763.2 |
| a_minus_b | 624.7 |
| a_mean | 532.5 |
| lbp_b1 | 507.0 |
| grad_mean | 385.6 |
| hist_c0_b3 | 367.9 |
| hist_c0_b2 | 363.3 |
| lbp_b5 | 363.1 |
| r_b_ratio | 352.6 |
| bb_mean | 287.6 |
| hist_c0_b7 | 266.1 |

Permutation importance (test set, mean accuracy drop over 10 repeats), top 10: a_std 0.0529 ± 0.0048; r_g_ratio 0.0512 ± 0.0054; bb_std 0.0462 ± 0.0041; red_frac 0.0169 ± 0.0060; a_mean 0.0074 ± 0.0031; grad_mean 0.0070 ± 0.0017; h_std 0.0061 ± 0.0016; lbp_b1 0.0041 ± 0.0014; edge_density 0.0036 ± 0.0013; hist_c0_b7 0.0036 ± 0.0018. The two rankings agree on the top three (the red/green ratio and the a\* and b\* spreads) but disagree on a\* mean (7th by gain, 5th by permutation, and only 0.0074 by permutation) — the a\* correlation (0.6426) alone is not an explanation of the fitted model, and the "interpretable features" claim now rests on these model-derived importances, not on the correlation. Importance is computed from the fitted model on the held-out test set; it describes this model, not ripeness in general.

![Feature importance](figures/fig09.png)

**Ablation (final notebook cell 39).** LightGBM with the same hyperparameters and the same grouped split; only the feature subset changes:

| Subset | Features | Test | CV |
|---|---|---|---|
| ALL 59 (baseline) | 59 | 0.9617 | 0.9411 ± 0.0099 |
| Colour-only | 46 | 0.9485 | 0.9371 ± 0.0083 |
| Texture-only | 13 | 0.7269 | 0.7268 ± 0.0195 |
| Channel-stats-only | 18 | 0.9485 | 0.9314 ± 0.0106 |
| Ratios-only | 4 | 0.8971 | 0.8821 ± 0.0060 |
| No-LBP | 49 | 0.9617 | 0.9411 ± 0.0100 |
| No-histograms | 35 | 0.9644 | 0.9380 ± 0.0103 |
| No-ratios | 55 | 0.9512 | 0.9362 ± 0.0093 |

Colour carries the signal (colour-only 0.9485, texture-only 0.7269); the 4 ratio features cost the most when removed (−0.0106 on test, 8 images); removing all 10 LBP features costs exactly 0.0000 on test and CV (F1/AUC slightly improve) — 59 → 49 features with no loss. LBP is kept only to preserve the original 59-feature pipeline (coordinator decision D-7); the ablation is reported honestly rather than hidden. Removing histograms gains 2 images on test but loses 0.0031 on CV — a wash.

### 7.7 Sensitivity checks (new in the final build)

**Clean same-test-set random-vs-grouped measurement (final notebook cell 40, D-9).** One extra random split of the same 3,789 rows with the same test set; only the train/validation split changes from grouped to random:

| Split rule | Test accuracy (same 758 test images) |
|---|---|
| Grouped | 0.9617 |
| Random | 0.9565 |
| Gap (random − grouped) | **−0.0053** |

The random-split model scores *worse* on the same test set. There is no measured leakage inflation from grouping on this split — the clean measurement answers the leakage question definitively, and the old 0.0078 cross-model figure is withdrawn as a leakage measurement (§4 item 4).

**Sensitivity retrain without the 55 invariant-conflict files (final notebook cell 41, D-4).** The same grouped split and the same LightGBM, with the 55 invariant-conflict files removed:

| Model | Test images | Test accuracy |
|---|---|---|
| Retrain without the 55 files | 739 (19 removed from test) | 0.9635 |
| Original model on the same 739 | 739 | 0.9608 |
| Headline (unchanged) | 758 | 0.9617 |

The retrain is reported alongside the headline; it does not replace it. The residual is label noise (2.5% of test labels suspect), not leakage — the grouped splits are genuinely disjoint — and the headline is flattered by at most 2.5 points (worst case 0.9367 if all 19 filed labels were wrong).

## 8. Validation

### Cross-validation

3-fold StratifiedGroupKFold cross-validation (shuffled, seed 42) on the training set only, for the best model (LightGBM):

| Metric | Value |
|---|---|
| CV mean accuracy | 0.9411 |
| CV std | 0.0099 |
| CV fold scores | 0.934, 0.934, 0.9551 |

A 5-fold grouped CV recomputed in the Phase 5+6 audit refit gives 0.9538 ± 0.0108 (folds [0.9495, 0.9560, 0.9581, 0.9692, 0.9363]) — 0.0127 above the 3-fold value. The 3-fold estimate is the more conservative one and is the one reported; the difference is a fold-count sensitivity, not an error. The CV mean (0.9411) agrees with the held-out test accuracy (0.9617) within 0.021 — the test set sits above CV by 0.0206, a systematic pattern across all nine models (test always beats CV), which suggests the test groups are slightly easier than the average training group. The model generalises across folds and to unseen images from the same two sources.

(Published run, for reference: CV 0.9575 ± 0.0026, folds 0.9576 / 0.9606 / 0.9543; CV–test difference 0.0022.)

### Train/test gap and over/underfit verdict

- Train accuracy: **1.0**
- Validation accuracy: **0.9591**
- CV mean accuracy (train only): **0.9411 ± 0.0099**
- Held-out test accuracy: **0.9617**, Wilson 95% CI [0.9456, 0.9732]
- Train–test gap: **0.0383**
- Test ripe-class F1: **0.9594**; macro-F1: **0.9616**, bootstrap 95% CI [0.9472, 0.9749]
- Test ROC-AUC: **0.9927**

**Verdict: mild memorisation, not harmful on these splits; not underfit.** Training accuracy is 1.0000 (gap 0.0383); regularisation widens the gap to 0.0506 and lowers test accuracy to 0.9472, so the memorisation cannot be removed without losing test accuracy. CV and test agree, and the learning curve still rises at the largest training size, so there is no underfitting either. The quality gate verdict is PASS.

**Test-selection disclosure.** The model was selected using pilot test accuracies, regularisation was rejected on test performance, and the quality gate uses the test set; the headline is therefore a maximum over nine models and mildly optimistic. The unbiased estimate is the grouped CV (0.9411 ± 0.0099), which corroborates the choice (LightGBM is best on CV as well as test).

**Calibration (post-hoc refit diagnostics, not in-notebook outputs).** A post-hoc refit in the Phases 5+6/9+10 audit gives Brier score 0.031, log-loss 0.141, ECE 0.0283 — the top confidence bin (n=335) is near-perfectly calibrated, but 15 of the 29 errors exceed 0.9 confidence, so a reject option would catch at most half the errors. No calibration was computed in the notebook.

### The honest-ceiling discussion

Test accuracy 0.9617 means the model gets about 24 in 25 images right. Three facts put it in context:

1. **It is a large improvement over doing nothing.** The local majority baseline scores 0.5172 (392/758); random-by-prior scores 0.5007. LightGBM beats the majority baseline by about 44 points, and its macro-F1 of 0.9616 and ROC-AUC of 0.9927 show it performs across both classes, not only the large one.
2. **The remaining errors do not have a known cause in the label noise.** The 29 errors split 23 ripe-missed vs 6 unripe-missed, and none of the 29 is an invariant-suspect file — so the measured label noise explains none of the observed errors. The errors are colour-boundary cases: missed ripe images have a\* mean 120.6 vs 131.9 for correct ripe; false-ripe unripe images have a\* mean 127.7 vs 116.3 for correct unripe. Burst-pair clustering means the 29 errors are about 22–24 independent error events, not 29. The label noise is a *potential* flattery of the headline (at most +2.5 points, §2), not a *known cause* of any error.
3. **The grouped score is the honest one, and the leakage story is now measured, not assumed.** The old 0.0078 figure compared different models on different tables and test sets and is withdrawn as a leakage measurement. The same-model LightGBM gap is 0.0024 (random-split pilot 0.9641 vs grouped 0.9617), and the clean same-test-set measurement (§7.7) gives −0.0053 — the random-split model is worse on the same test images. This report headlines the grouped number.

### Limitations (disclosed, not fixed)

- [LICENCE/ATTRIBUTION — PENDING USER RULING: the dataset page asks authors to cite the original sources (Roboflow Papaya-maturity v15; Fruit Image Dataset, CC0) and states their licences still apply; no licence is stated for the dataset itself. No attribution is invented here.] **The paper is not submittable until the user rules.**
- Labels come from folder names with no instrumental ground truth; no firmness, Brix, or colourimeter reading was ever taken, so accuracy is measured against community labels, not against ripeness itself.
- The task is binary by construction: the half-ripe grade, which is commercially central, was removed from the dataset and no half-ripe image exists in training or test.
- No test image comes from a field, orchard, packing line, new cultivar, new camera, or new season.
- Cross-source transfer was not tested beyond the size proxy, and no cross-fruit test exists. Training on large (Roboflow) images only drops small-image accuracy to 0.8553, showing transfer fails without target-source training data.
- No deep-learning model was run on this dataset; the claim "no GPU needed" is a property of the pipeline, not a measured advantage over any CNN.
- The published run (sklearn 1.6.1) cannot be re-executed in the current environment (sklearn 1.9.1); its numbers are verified by internal consistency and cross-file agreement only.
- Invariant-hash conflict counts depend on the hash construction (canonical-min over 4 orientations, Hamming ≤ 6, an approximation of the starter's method); the 55-file residual is the count under that construction.

What would actually move accuracy further: resolving the remaining label noise (the 14 cross-class dHash groups that chaining over-merges), more training images for the ripe class's weaker recall, a cost-weighted operating point (ripe recall vs unripe precision trade-off, computable from the existing probabilities), and a depth-fusion experiment — the depth maps exist for these same fruits and the reference study found they add no consistent gain, so any fusion claim would need to beat 0.9617 on the same grouped split before it is reported. Those are future work, not claims made here.

## 9. Final Prediction Demo + Verdict

The best model (LightGBM, test accuracy 0.9617) predicts three test images spanning both classes — the first unripe test image and the first two ripe test images, in that order — with the true label next to each prediction:

| # | Predicted | True | Verdict |
|---|---|---|---|
| 1 | unripe | unripe | CORRECT |
| 2 | ripe | ripe | CORRECT |
| 3 | ripe | ripe | CORRECT |

**Verdict:** the demo scores 3 of 3, and it is reported exactly as it ran. The demo now shows the weaker class (ripe, recall 0.9372) as well as the stronger one, and the model calls all three correctly. The demo is three images — a small sample — and it sits above the full-test accuracy of 0.9617 because three images are a small sample; the full-test numbers in section 7 are the result that counts.

## 10. Future Plan

1. **Fix the hard-coded print statements — DONE in the final notebook.** Every printed number is now computed from the run's own variables (gap, regularisation comparison, error counts, resolution sentence, headline block); the stored outputs match the computed values exactly.
2. **Resolve the remaining label noise.** The 14 cross-class dHash groups (249 files) are over-merged by single-linkage chaining; split them by direct-pair distance and resolve the genuinely conflicting files by expert review or removal, then re-measure. Partly answered in Phase 12: the invariant re-check finds 188 pairs / 149 files, 55 still in the cleaned set, and the sensitivity retrain (§7.7) bounds the effect.
3. **Verify the page's "4 images in both folders" claim once more — PARTLY ANSWERED.** Only 1 exact pair is verified by byte MD5 and pixel hash; the invariant-hash re-check (Phase 2) finds 188 direct cross-class pairs / 149 files, which covers near-duplicates rather than the other 2 claimed exact images.
4. **Try depth fusion on the same grouped split.** The companion depth maps exist for these fruits; run an RGB + depth model on the identical grouped split and report it only if it beats 0.9617 — the reference study found depth adds no consistent gain, so the bar is set by this result.
5. **Collect more ripe images at small resolutions.** The 76 small test images score 0.9737 vs 0.9604 for large ones on the local run; more small ripe training images target the exact weakness the resolution check shows. (Note the confound in §7.4: small ≡ web source, so "more small images" really means more web-source images.)
6. **Try a small neural comparator.** A lightweight CNN trained on the same grouped split would show whether the classical ceiling (0.9617) is a data ceiling or a model-family ceiling — compare on the same test set and the same metrics before reporting any gain. Deferred in Phase 12 (coordinator decision D-8); not needed for the recommended venue, and the "no GPU" claim stays a pipeline property, not a comparison.

## 11. References

- Papaya Ripeness Dataset – RGB Images (xuetong111/papaya-ripeness-rgb), Kaggle — 4,116 RGB images in 2 classes (ripe 2,057, unripe 2,059), updated about 27 Oct 2026. No licence is stated for the dataset itself; see the licence/attribution notice in §1.
- Xue, T., Li, J., Wang, Y. *Monocular Depth as a Foreground Cue, Not a Ripeness Cue: A Leakage-Aware Study of Fruit Ripeness Classification.* IEEE Access, under review, 2026 — as cited on the dataset page; the paper itself was not found outside the page. No DOI, volume, or listing exists yet; none is invented here. 29 hand-crafted colour/texture/shape features, 5 scikit-learn classifiers, grouped cross-validation; grouped-CV weighted F1 0.944 ± 0.012 (whole image, SVM) / 0.952 ± 0.008 (depth-masked) / 0.958 ± 0.008 (mask+depth); random-vs-grouped RandomForest grouped-CV weighted F1 0.918 vs 0.876 on a five-fruit collection. These are grouped-CV numbers on a five-fruit collection, not papaya-only held-out test numbers, so they are not directly comparable to this project's test 0.9617 — the like-for-like comparison is CV-vs-CV (this project's 3-fold grouped CV 0.9411 ± 0.0099; 5-fold 0.9538 ± 0.0108).
- Dataset owner's RGB + Depth starter notebook — pairs every RGB image with its depth map, demonstrates flip/rotation-invariant dHash grouping within each class, and runs an 18-feature colour + RandomForest cross-validation baseline (random vs grouped split) with no held-out test set and no final model. Description as stated on the dataset page; **not independently verified** (the linked repository was not opened), and no title, author, or link is stated here because none was verified.
- Original sources named by the dataset page: Roboflow Papaya-maturity v15 (licence unstated); Fruit Image Dataset, CC0 (Md. Sagor Ahmed). [LICENCE/ATTRIBUTION — PENDING USER RULING: the dataset page asks authors to cite the original sources and states their licences still apply; no licence is stated for the dataset itself. No attribution is invented here.]
- scikit-learn — LightGBM is trained through its scikit-learn-compatible interface (LightGBM is a separate library, not part of scikit-learn); StratifiedGroupKFold cross-validation, learning curve, confusion matrix, classification report, accuracy / F1 / ROC-AUC scoring.
- LightGBM, pandas, NumPy, matplotlib, seaborn, OpenCV, scikit-image, Pillow — model, data handling, features, figures and image loading.

## 12. Reproducibility

- **Notebook:** `59-final.ipynb` — 41 code cells, 0 markdown cells, 0 comments, fully executed with stored outputs (41/41 cells executed, 0 error outputs, 138.3 s). The last cell is the sensitivity retrain; the demo is cell 36. The stored outputs are the local run's outputs (scikit-learn 1.9.1). The original notebook (36 cells) and the published-run notebook are untouched in the original project folder.
- **Data:** the Papaya Ripeness Dataset – RGB Images — 11 zip-part folders with `dataset/Ripe & Unripe Fruits/ripe papaya` and `unripe papaya` class folders, 4,116 images, about 242 MB — download it into `data/` beside the notebook. The notebook reads the images from `data/` in its own folder, with a fallback that searches the standard input mount for the same folder name.
- **Environment:** Python 3 with pandas, NumPy, matplotlib, seaborn, scikit-learn 1.9.1 (local run), LightGBM, OpenCV, scikit-image and Pillow. Published-run environment (from the published notebook's cell 0): numpy 2.1.3, pandas 2.3.3, opencv 4.14.0, scikit-learn 1.6.1 — the sklearn version is the cause of the split difference between the two runs. All randomness is seeded (NumPy seed 42; StratifiedGroupKFold shuffle with random_state 42; LightGBM random_state 42).
- **Splits and validation:** grouped split — train 2,273, val 758, test 758 (StratifiedGroupKFold, 5 folds, shuffle, seed 42; fold 0 = test, fold 1 = validation, folds 2–4 = train); 3-fold StratifiedGroupKFold cross-validation on the training set only.
- **Results file:** `results_summary.csv` records the kept model's test accuracy, precision, recall, F1, ROC-AUC and CV accuracy from the local run (LightGBM 0.9617 / 0.9828 / 0.9372 / 0.9594 / 0.9927 / 0.9411, plus the eight model-selection rows). The published run's numbers are in `github/results_summary.csv`. Every headline number in this report comes from the final notebook's stored outputs or from that file; the eight removed models' scores in section 7.1 come from the model-selection run on the same local split and are labelled as such.
- **Figures:** `figures/` holds 9 PNGs from the final notebook's stored image outputs (ripe samples, unripe samples, small images, RGB histograms, a\* distribution, learning curve, confusion matrix, ROC curve, feature importance).
- **Re-run:** open the notebook, confirm the dataset folders sit in `data/` beside it, run all cells top to bottom. Feature extraction takes about 40 seconds for the full data on CPU (cached on re-run); the full run takes about 8 minutes. The quality-gate cell prints the test accuracy, CV scores and the verdict with the selection and label-noise disclosures; the demo cell prints the 3-sample prediction demo spanning both classes.
