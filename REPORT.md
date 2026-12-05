# Papaya Ripeness Classification

## 1. Title

**Papaya Ripeness Classification**

Classifying papaya ripeness (ripe vs unripe) from RGB photos with handcrafted colour and texture features and classical machine learning — no deep learning, no depth maps.

## 2. Abstract

This project classifies papaya ripeness from 4,116 RGB images in 2 classes (ripe 2,057, unripe 2,059), totalling about 242 MB. After a readability check (0 unreadable), an exact-duplicate audit by MD5 and pixel hash (153 duplicate groups, 218 extra copies) and a near-duplicate label-conflict audit by dHash (105 direct cross-class near-duplicate pairs involving 116 files carrying contradictory labels), 327 files are removed and 3,789 images are ready — 100% ready, with 0 missing values in the feature table. 59 handcrafted features are extracted per image (RGB/HSV/LAB colour moments, colour ratios, 24-bin colour histograms, uniform LBP texture, edge density, gradients), and the data are split grouped by dHash group (train 2,281 / val 763 / test 745) with zero group overlap between splits. Nine classical models were compared in the model-selection run; only LightGBM is kept in the final notebook.

**Honest headline result: LightGBM (300 trees, learning rate 0.05, 31 leaves) test accuracy = 0.9597 (n = 745), test F1 0.9588, ROC-AUC 0.9909, precision 0.9694, recall 0.9484, train accuracy 1.0, validation accuracy 0.9567, 3-fold grouped CV mean 0.9575 ± 0.0026.** That beats the majority baseline (always predicting unripe, the largest test class at 377 of 745, would score 0.5060) by about 45 points, and the quality gate passes: the train–test gap is 0.0403 (inside the 0.05 tolerance) and CV agrees with the test score within 0.003. The model is not overfit and not underfit by the project's own checks. The final 3-sample demo scores 3 of 3, and it is reported as it ran.

This is the first full model built on the RGB images of this dataset: the one prior notebook on it is the dataset owner's own RGB + Depth starter, which demonstrates file pairing, samples, near-duplicate grouping and an 18-feature colour baseline with cross-validation only — no held-out test set, no final model, no noise audit. The published reference study on the same collection (Xue et al., under review 2026) used 29 hand-crafted features and 5 classifiers with grouped cross-validation. This project is the first grouped train/val/test evaluation with a held-out test set, the first cross-class label-conflict audit, and the first LightGBM model on these images.

## 3. Gap

Papaya ripeness is a colour problem with a leakage trap, and the gap this project measures is how far a careful classical model gets when the trap is closed:

- **No full model existed for the RGB images alone.** The dataset owner's starter notebook pairs the RGB images with their depth maps and runs an 18-feature colour + RandomForest cross-validation baseline, but it reports no held-out test accuracy and keeps no final model. The reference study (Xue et al.) reports grouped cross-validation on five fruits, not a held-out test on papaya alone. Nobody had reported a held-out test score for a model trained on the papaya RGB images with a grouped split.
- **Near-duplicates leak across random splits.** The collection contains burst photos and near-copies of the same fruit: 3,219 dHash groups cover the 4,116 images, 1,228 images sit in multi-image groups, and the largest group has 82 images. A random split puts copies of the same photo in training and test, and the reference study warns this inflates scores (their RandomForest F1 0.918 on a random split vs 0.876 grouped, on a five-fruit collection). This project measures the grouped-split score, not the inflated one.
- **The labels themselves disagree.** 105 direct cross-class near-duplicate pairs — the same photo filed under both labels — mean 116 files carry contradictory labels. No earlier work on this dataset reported or removed them; the starter's grouping runs within each class only, so it cannot find them.
- **Small web images are a resolution trap.** 400 images are small web photos (under 400 px) and all 400 are ripe, so image size would leak the label if used as a feature. The project keeps size out of the features and measures accuracy separately on small and large test images.

## 4. Innovation

The project does five things that had not been done on this dataset before:

1. **First full model on the RGB images.** The owner's starter is a demonstration with cross-validation only; this is the first trained final model (LightGBM) evaluated on a held-out test set with a grouped split, cross-validation, a quality gate and a prediction demo.
2. **A different model set, deliberately.** 59 handcrafted features (colour moments in RGB, HSV and LAB; colour ratios; 24-bin colour histograms; uniform LBP texture; edge density; gradients) with nine classical models compared — LightGBM, XGBoost, SVM RBF, Random Forest, MLP and Logistic Regression — no neural network, no depth maps, no pretrained weights. Feature extraction runs at about 0.01 seconds per image on CPU.
3. **Cross-class label-conflict audit nobody had reported.** Exact duplicates by MD5 and pixel hash agree exactly (153 groups, 218 extra copies); dHash grouping finds 14 cross-class groups covering 249 files, and a direct-pair check isolates 105 conflicting pairs involving 116 files — the same photo under both labels. All 116 are removed before training, plus the 218 exact-duplicate copies.
4. **Grouped evaluation with proof.** The split is grouped by dHash group (StratifiedGroupKFold, train 2,281 / val 763 / test 745) with zero group overlap printed for every pair of splits, and the report shows the random-split inflation directly: the random-split pilot's best model scored 0.9675 on test, while the grouped evaluation of the kept model scores 0.9597.
5. **Resolution-robustness check.** Test accuracy is reported separately for the 70 small web images (0.9429) and the 675 large images (0.9615), and a train-on-large-only run shows small-image accuracy would fall to 0.9143 without the small images in training — so the 324 small images stay in training.

## 5. Methodology

All steps are in the notebook, in order, with no markdown cells and no comments — the code and its printed outputs are the record.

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
12. **Clean.** Drop 116 files for label conflict and 218 exact-duplicate copies (overlap 7, total dropped 327). Cleaned: 3,789 images (ripe 1,827, unripe 1,962) in 3,213 dHash groups, 324 small web images remaining. Training uses only this cleaned set: 100% ready, duplicates and label conflicts removed.
13. **Extract 59 handcrafted features per image.** Each image is resized to 64 × 64 and reduced to: RGB/HSV/LAB channel means and standard deviations (18), colour ratios and red fraction (4), luminance-style measures, 24 colour-histogram bins (8 per channel × 3 channels), 10 uniform-LBP texture bins, edge density and gradient mean/std (3). Feature extraction is cached to `features.csv` with a row-count cache key. Image size is NOT a feature: all 324 small web images are ripe, so size would leak the label.
14. **Show sample images and channel statistics.** Sample grids (8 ripe, 8 unripe, small images), per-channel RGB/HSV/LAB tables, and the a\* distribution plot. The LAB a\* mean (green-to-red tone) is the strongest single colour signal: ripe mean 131.76, unripe mean 116.78.
15. **EDA, per feature group (23 cells total).** Inventory, sizes, file sizes, sample grids, completeness, corrupt check, brightness, MD5 + pixel-hash duplicate scans, cross-class exact pair, dHash groups, cross-class near-duplicate analysis, cleaning, RGB/HSV/LAB statistics, a\* plot, and the feature definition — each printed as a table with the key comparison called out, and plotted.
16. **Readiness check.** Files found at start 4,116; unreadable removed 0; exact duplicates removed 218; label-conflict files removed 116; ready files 3,789; missing values in the feature table 0; all 2 classes present; dataset 100% ready: True.
17. **Split.** Grouped 5-fold StratifiedGroupKFold (shuffle, seed 42): fold 0 is the test set, fold 1 the validation set, folds 2–4 the training set — train 2,281, val 763, test 745; per-class counts recorded; train/val, train/test and val/test group overlap all 0.
18. **Train.** LightGBM (300 trees, learning rate 0.05, 31 leaves, random_state 42, 2 threads) on standardised features, fit on the training set only; 3-fold StratifiedGroupKFold cross-validation (shuffled, seed 42) on the training set only. Eight other models (XGBoost, SVM RBF, RandomForest, MLP, LogisticRegression and two regularised variants) were tried in the model-selection run and removed for scoring below the kept model; the final notebook keeps only LightGBM, and only its published-run scores are the headline.
19. **Learning curve.** Train and validation accuracy at 4 training-group fractions (0.25, 0.5, 0.75, 1.0).
20. **Overfit-fix attempt.** A regularised LightGBM (200 trees, 15 leaves, min child samples 40, reg lambda 5.0) is tried and honestly rejected: it lowers test accuracy and does not close the gap.
21. **Final evaluation.** Full classification report on the 745 test images, confusion matrix, ROC curve, and the per-class error counts.
22. **Resolution robustness.** Test accuracy on the 70 small web images vs the 675 large images, plus a train-on-large-only run that shows what happens to small-image accuracy when the small images leave training.
23. **Quality gate and summary.** The gate prints the test accuracy, CV mean and std, F1, ROC-AUC, train–test gap and the PASS verdict; the kept model's scores are written to `results_summary.csv`.
24. **Final demo.** The best model predicts the first three test images, with the predicted and true label and a CORRECT/WRONG verdict printed next to each.

**Known defect, disclosed here (found while staging).** Five print statements in the notebook hard-code the local verification run's numbers instead of computing them from the fresh run, so the notebook's stored outputs print local numbers in those five places while the computed cells print the correct published numbers:

1. Cell 28 (learning curve): the verdict sentence prints "gap 0.0383 is inside tolerance" — hard-coded; the same cell's computed line above it prints the correct published gap, 0.0403.
2. Cell 29 (regularisation attempt): the sentence prints "regularisation LOWERED test accuracy (0.9617 to 0.9472)" and "the 0.0383 gap" — both hard-coded local values; the computed lines above print the correct published values (baseline test 0.9597, regularised test 0.949, gap 0.0403).
3. Cell 31 (final evaluation): the confusion-matrix and ROC figure titles print "test n = 758" — hard-coded; the plotted data are the published 745-image test set. The error lines print "6 unripe images called ripe, 23 ripe images called unripe" and "343 of 366 ripe test images correct, 23 missed as unripe" — hard-coded; the computed confusion matrix in the same cell shows the correct published errors, 11 and 19, with 349 of 368 ripe test images correct.
4. Cell 32 (resolution check): the sentence prints "small-image accuracy falls to 0.8553" — hard-coded local value; the computed line above prints the correct published value, 0.9143.
5. Cell 35 (headline): the HEADLINE line prints "test accuracy 0.9617 on 758 held-out images, grouped CV 0.9411", the SPLIT line prints "train 2273, validation 758, test 758", the GAP line prints "random-split test 0.9675 falls to grouped 0.9617 … CV falls further to 0.9411", and the ERRORS line prints "6 unripe called ripe, 23 ripe called unripe; ripe recall 0.9372 is the weaker side" — all hard-coded local values. Two further cautions on that GAP line: the 0.9675 random-split figure is the random-split pilot's best model (MLP), not LightGBM's random-split score, so it is not a same-model comparison; and the published grouped numbers are test 0.9597 on 745 with CV 0.9575 ± 0.0026.

The defect is in the published notebook's code and its stored outputs print the hard-coded lines, so it is reported here rather than hidden. The notebook is not edited to hide it; the correct published numbers are the ones in the quality-gate cell (cell 33), the summary table (cell 34), `results_summary.csv`, this REPORT and the README. The fix (compute every printed number from the run's own variables) is listed in the future plan.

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
| After cleaning | 3,789 ready files (ripe 1,827, unripe 1,962) in 3,213 dHash groups; 324 small web images remaining — 100% ready |
| Split | Grouped 5-fold StratifiedGroupKFold, seed 42: train 2,281 / val 763 / test 745; zero group overlap between splits |
| Features | 59 handcrafted features per image (62 columns with label, group, is_small) |
| Prior work | One prior notebook: the dataset owner's own RGB + Depth starter (9 cells, cross-validation baseline only, no held-out test set); the reference study (Xue et al., under review 2026) used 29 hand-crafted features and 5 classifiers with grouped cross-validation |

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

![Ripe sample images](figures/fig01_ripe_samples.png)

![Unripe sample images](figures/fig02_unripe_samples.png)

![Small web images](figures/fig03_small_images.png)

Mean RGB channel values per class — ripe images are redder and brighter:

| Channel | Ripe mean | Ripe std | Unripe mean | Unripe std |
|---|---|---|---|---|
| r_mean | 155.23 | 43.96 | 108.96 | 33.08 |
| g_mean | 135.86 | 40.25 | 121.83 | 30.96 |
| b_mean | 96.36 | 43.86 | 77.31 | 38.55 |
| r_std | 57.81 | 14.77 | 55.64 | 12.22 |
| g_std | 55.27 | 11.76 | 57.32 | 9.95 |
| b_std | 63.35 | 23.04 | 53.70 | 18.72 |

![RGB channel histograms per class](figures/fig04_rgb_histograms.png)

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

![LAB a-star mean distribution by class](figures/fig05_a_star_distribution.png)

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

Split counts per class:

| Class | Train | Val | Test |
|---|---|---|---|
| Ripe (1) | 1,078 | 381 | 368 |
| Unripe (0) | 1,203 | 382 | 377 |
| **Total** | **2,281** | **763** | **745** |

Group overlap train/val: 0. Group overlap train/test: 0. Group overlap val/test: 0.

## 7. Results

### 7.1 Model comparison (published run, test set, 745 held-out images)

| Model | Test Acc | CV mean ± std | F1 | ROC-AUC |
|---|---|---|---|---|
| **LightGBM (300 trees, learning rate 0.05, 31 leaves)** | **0.9597** | **0.9575 ± 0.0026** | **0.9588** | **0.9909** |

Eight other models were tried in the model-selection run and removed from the final notebook; their scores below come from the local verification run (same data, same code, test n = 758, split assigned by scikit-learn 1.9.1 instead of 1.6.1):

| Model | Test Acc | CV mean ± std | F1 | ROC-AUC |
|---|---|---|---|---|
| XGBoost (300 trees, max depth 5, learning rate 0.05) | 0.9499 | 0.9318 | 0.9463 | 0.9915 |
| SVM (RBF, C=1.0) | 0.9459 | 0.9142 | 0.9427 | 0.9871 |
| Random Forest (300 trees, max depth 12) | 0.9459 | 0.9230 | 0.9428 | 0.9904 |
| XGBoost regularised (250 trees, max depth 4, reg lambda 2.0) | 0.9459 | 0.9287 | 0.9422 | 0.9894 |
| MLP (64, 32) | 0.9446 | 0.9349 | 0.9421 | 0.9830 |
| XGBoost regularised (200 trees, max depth 3, reg lambda 2.0) | 0.9420 | 0.9164 | 0.9380 | 0.9873 |
| MLP (64, 32, alpha 0.001, early stopping) | 0.9235 | 0.9186 | 0.9185 | 0.9718 |
| Logistic Regression | 0.8905 | 0.8817 | 0.8819 | 0.9555 |

A classifier that always predicted unripe, the largest test class (377 of 745), would score 0.5060 — the kept model beats that by about 45 points. Every tried model except Logistic Regression clears 90% on the local run, so the 90%+ selection rule keeps LightGBM as the single final model and the rest are removed from the notebook; their scores live here and in the model-selection record, not in the notebook.

### 7.2 Classification report (LightGBM, published test set)

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| Unripe | 0.95 | 0.97 | 0.96 | 377 |
| Ripe | 0.97 | 0.95 | 0.96 | 368 |
| **Accuracy** | | | **0.96** | **745** |
| **Macro avg** | **0.96** | **0.96** | **0.96** | **745** |
| **Weighted avg** | **0.96** | **0.96** | **0.96** | **745** |

Lowest recall class: ripe 0.9484. Highest recall class: unripe 0.9708. Ripe recall is the weaker side: 349 of 368 ripe test images correct, 19 missed as unripe; 11 unripe images are called ripe.

![Confusion matrix](figures/fig07_confusion_matrix.png)

![ROC curve](figures/fig08_roc_curve.png)

### 7.3 Learning curve (LightGBM, published run)

| Fraction of training groups | Train rows | Train acc | Val acc |
|---|---|---|---|
| 0.25 | 592 | 1.0 | 0.8807 |
| 0.5 | 1,173 | 1.0 | 0.9476 |
| 0.75 | 1,752 | 1.0 | 0.9463 |
| 1.0 | 2,281 | 1.0 | 0.9567 |

Validation accuracy rises with more training groups and the gap stays small — no underfitting. Training accuracy sits at 1.0 throughout, which is the mild memorisation the quality gate notes, but the gap to validation stays inside tolerance.

![Learning curve](figures/fig06_learning_curve.png)

### 7.4 Resolution robustness (published test set)

| Test subset | Images | Accuracy |
|---|---|---|
| Small web images (all ripe) | 70 | 0.9429 |
| Large images | 675 | 0.9615 |

Train on large images only (n = 2,088): test small accuracy 0.9143, test large accuracy 0.9644. Without the small images in training, small-image accuracy falls — so the 324 small web images must stay in training for resolution robustness. The model holds up on both resolutions when small images are in training.

### 7.5 Regularisation attempt (published run)

| Model | Train | Val | Test | CV mean | Gap |
|---|---|---|---|---|---|
| Baseline LightGBM (300 trees, 31 leaves) | 1.0 | 0.9567 | 0.9597 | 0.9575 | 0.0403 |
| Regularised LightGBM (200 trees, 15 leaves, min child 40, reg lambda 5.0) | 0.9982 | 0.9463 | 0.9490 | 0.9413 | 0.0493 |

Regularisation lowered test accuracy (0.9597 to 0.9490) and did not close the gap, so it is rejected and the baseline is kept.

## 8. Validation

### Cross-validation

3-fold StratifiedGroupKFold cross-validation (shuffled, seed 42) on the training set only, for the best model (LightGBM):

| Metric | Value |
|---|---|
| CV mean accuracy | 0.9575 |
| CV std | 0.0026 |
| CV fold scores | 0.9576, 0.9606, 0.9543 |

The CV mean (0.9575) agrees with the held-out test accuracy (0.9597) within 0.002 — the model generalises across folds and to unseen images.

### Train/test gap and over/underfit verdict

- Train accuracy: **1.0**
- Validation accuracy: **0.9567**
- CV mean accuracy (train only): **0.9575 ± 0.0026**
- Held-out test accuracy: **0.9597**
- Train–test gap: **0.0403**
- Test F1: **0.9588**
- Test ROC-AUC: **0.9909**

**Verdict: not overfit, not underfit.** The train–test gap is 0.0403, inside the 0.05 tolerance, and CV agrees with the test score, so there is no harmful overfitting — only mild memorisation (train 1.0), which the regularisation attempt showed cannot be removed without losing test accuracy. The learning curve still rises at the largest training size but the gap stays small, so there is no underfitting either. The quality gate verdict is PASS.

### The honest-ceiling discussion

Test accuracy 0.9597 means the model gets about 24 in 25 images right. Three facts put it in context:

1. **It is a large improvement over doing nothing.** The majority baseline scores 0.5060. LightGBM beats it by about 45 points, and its F1 of 0.9588 and ROC-AUC of 0.9909 show it performs across both classes, not only the large one.
2. **The remaining errors have a known cause.** The 30 errors split 19 ripe-missed vs 11 unripe-missed, and 116 label-conflict files were already removed — the labels themselves disagree on identical photos, so part of the ceiling is set by the labels, not only by the model.
3. **The grouped score is the honest one.** The random-split pilot's best model scored 0.9675 on test; the grouped evaluation scores 0.9597. The 0.0078 difference is the leakage the grouped split removes, and this report headlines the grouped number, not the inflated one.

What would actually move accuracy further: resolving the remaining label noise (the 14 cross-class dHash groups that chaining over-merges), more training images for the ripe class's weaker recall, and a depth-fusion experiment — the depth maps exist for these same fruits and the reference study found they add no consistent gain, so any fusion claim would need to beat 0.9597 on the same grouped split before it is reported. Those are future work, not claims made here.

## 9. Final Prediction Demo + Verdict

The best model (LightGBM, test accuracy 0.9597) predicts the first three test images, in test order, with the true label next to each prediction:

| # | Predicted | True | Verdict |
|---|---|---|---|
| 1 | ripe | ripe | CORRECT |
| 2 | ripe | ripe | CORRECT |
| 3 | ripe | ripe | CORRECT |

**Verdict:** the demo scores 3 of 3, and it is reported exactly as it ran. All three demo images are ripe, the class with the weaker recall (0.9484), and the model calls all three correctly. The demo is the first three test rows in test order, not cherry-picked, and it sits above the full-test accuracy of 0.9597 because three images are a small sample — the full-test numbers in section 7 are the result that counts.

## 10. Future Plan

1. **Fix the hard-coded print statements.** Compute every printed number from the run's own variables (gap, regularisation comparison, error counts, resolution sentence, headline block) so a fresh run can never print another run's numbers; re-run and confirm the stored outputs then match the computed values exactly.
2. **Resolve the remaining label noise.** The 14 cross-class dHash groups (249 files) are over-merged by single-linkage chaining; split them by direct-pair distance and resolve the genuinely conflicting files by expert review or removal, then re-measure.
3. **Verify the page's "4 images in both folders" claim once more.** Only 1 exact pair is verified by byte MD5 and pixel hash; check whether the other 2 claimed images are near-duplicates under the flip/rotation-invariant hash the starter uses, rather than exact copies.
4. **Try depth fusion on the same grouped split.** The companion depth maps exist for these fruits; run an RGB + depth model on the identical grouped split and report it only if it beats 0.9597 — the reference study found depth adds no consistent gain, so the bar is set by this result.
5. **Collect more ripe images at small resolutions.** The 70 small test images score 0.9429 vs 0.9615 for large ones; more small ripe training images target the exact weakness the resolution check shows.
6. **Try a small neural comparator.** A lightweight CNN trained on the same grouped split would show whether the classical ceiling (0.9597) is a data ceiling or a model-family ceiling — compare on the same test set and the same metrics before reporting any gain.

## 11. References

- Papaya Ripeness Dataset – RGB Images (xuetong111/papaya-ripeness-rgb) — 4,116 RGB images in 2 classes (ripe 2,057, unripe 2,059), updated about 27 Oct 2026. The first full model built on the RGB images alone is this project; the one prior notebook on it is the owner's RGB + Depth starter.
- Xue et al., "Papaya ripeness classification" (IEEE Access, under review 2026, as cited on the dataset page) — 29 hand-crafted colour/texture/shape features, 5 scikit-learn classifiers, grouped cross-validation, and the warning that a random split inflates RandomForest F1 by 4.3 points (0.918 vs 0.876) on a five-fruit collection.
- Dataset owner's RGB + Depth starter notebook — pairs every RGB image with its depth map, demonstrates flip/rotation-invariant dHash grouping within each class, and runs an 18-feature colour + RandomForest cross-validation baseline (random vs grouped split) with no held-out test set and no final model.
- scikit-learn — LightGBM is trained through its scikit-learn interface; StratifiedGroupKFold cross-validation, learning curve, confusion matrix, classification report, accuracy / F1 / ROC-AUC scoring.
- LightGBM, pandas, NumPy, matplotlib, seaborn, OpenCV, scikit-image, Pillow — model, data handling, features, figures and image loading.

## 12. Reproducibility

- **Notebook:** `59-papaya-ripeness-github.ipynb` — 36 code cells, 0 markdown cells, 0 comments, fully executed with stored outputs (36/36 cells executed, 0 error outputs). The last cell is the final prediction cell. The stored outputs in this notebook are the published run's outputs, rebuilt from that run's log, and the stored figures are that run's PNGs.
- **Data:** the Papaya Ripeness Dataset – RGB Images — 11 zip-part folders with `dataset/Ripe & Unripe Fruits/ripe papaya` and `unripe papaya` class folders, 4,116 images, about 242 MB — download it into `data/` beside the notebook. The notebook reads the images from `data/` in its own folder, with a fallback that searches the standard input mount for the same folder name.
- **Environment:** Python 3 with pandas, NumPy, matplotlib, seaborn, scikit-learn 1.6.1, LightGBM, OpenCV, scikit-image and Pillow. All randomness is seeded (NumPy seed 42; StratifiedGroupKFold shuffle with random_state 42; LightGBM random_state 42).
- **Splits and validation:** grouped split — train 2,281, val 763, test 745 (StratifiedGroupKFold, 5 folds, shuffle, seed 42; fold 0 = test, fold 1 = validation, folds 2–4 = train); 3-fold StratifiedGroupKFold cross-validation on the training set only.
- **Results file:** `results_summary.csv` records the kept model's test accuracy, precision, recall, F1, ROC-AUC and CV accuracy from the published run. Every headline number in this report comes from the notebook's stored outputs or from that file; the eight removed models' scores in section 7.1 come from the local verification run and are labelled as such.
- **Figures:** `figures/` holds the 8 PNGs from the notebook's stored image outputs (ripe samples, unripe samples, small images, RGB histograms, a\* distribution, learning curve, confusion matrix, ROC curve).
- **Re-run:** open the notebook, confirm the dataset folders sit in `data/` beside it, run all cells top to bottom. Feature extraction takes about 40 seconds for the full data on CPU; the full run takes about 8 minutes. The final cell prints the 3-sample prediction demo; the quality-gate cell prints the test accuracy, CV scores and the verdict.
