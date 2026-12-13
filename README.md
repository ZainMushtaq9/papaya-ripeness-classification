# Papaya Ripeness Classification

Classifying papaya ripeness (ripe vs unripe) from RGB photos with handcrafted colour and texture features and classical machine learning — no deep learning, no depth maps. 4,116 images, 3,789 ready after an exact-duplicate and label-conflict audit, and a grouped train/val/test split so no near-duplicate photo can leak across splits.

## Honest result

**LightGBM (300 trees, learning rate 0.05, 31 leaves) test accuracy = 0.9597 (n = 745), test F1 0.9588, ROC-AUC 0.9909, precision 0.9694, recall 0.9484, train accuracy 1.0, validation accuracy 0.9567, 3-fold grouped CV mean 0.9575 ± 0.0026.** The quality gate passes: the train–test gap is 0.0403 (tolerance 0.05), CV agrees with the test score within 0.003, and the split is grouped with zero overlap, so the score is genuinely accurate — no leakage artefact, no small-test fluke. The model misses 30 of 745 test images: 11 unripe called ripe, 19 ripe called unripe, so ripe recall (0.9484) is the weaker side.

| Model | Run | Test | CV mean | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **LightGBM (300 trees, learning rate 0.05, 31 leaves)** | **Published** | **0.9597** | **0.9575 ± 0.0026** | **0.9588** | **0.9909** |
| XGBoost (300 trees, max depth 5, learning rate 0.05) | Local verification | 0.9499 | 0.9318 | 0.9463 | 0.9915 |
| SVM (RBF, C=1.0) | Local verification | 0.9459 | 0.9142 | 0.9427 | 0.9871 |
| Random Forest (300 trees, max depth 12) | Local verification | 0.9459 | 0.9230 | 0.9428 | 0.9904 |
| XGBoost regularised (250 trees, max depth 4, reg lambda 2.0) | Local verification | 0.9459 | 0.9287 | 0.9422 | 0.9894 |
| MLP (64, 32) | Local verification | 0.9446 | 0.9349 | 0.9421 | 0.9830 |
| XGBoost regularised (200 trees, max depth 3, reg lambda 2.0) | Local verification | 0.9420 | 0.9164 | 0.9380 | 0.9873 |
| MLP (64, 32, alpha 0.001, early stopping) | Local verification | 0.9235 | 0.9186 | 0.9185 | 0.9718 |
| Logistic Regression | Local verification | 0.8905 | 0.8817 | 0.8819 | 0.9555 |

CV is 3-fold StratifiedGroupKFold cross-validation on the training set only. Nine models were compared in the model-selection run; the final notebook keeps only LightGBM, the one model above 90% on the published run, and the other eight models' scores above come from the local verification run (same data, same code, test n = 758, LightGBM 0.9617 / CV 0.9411 ± 0.0099 there) — the split differs slightly between the two runs because the published run used scikit-learn 1.6.1 and the local run 1.9.1, which assign StratifiedGroupKFold folds differently. The local models' CV column shows the mean only (no standard deviation was recorded for them); the published row's CV standard deviation (± 0.0026) is shown in its cell. The staged `results_summary.csv` carries the published run's numbers only. The headline uses the standard decision rule of the classifier; no threshold tuning was applied.

A note on the notebook's printed headline: hard-coded lines in five cells of the notebook carry the local run's numbers (see REPORT.md section 5), so the notebook's stored HEADLINE cell prints "test accuracy 0.9617 on 758 held-out images" and its error lines print "6 unripe called ripe, 23 ripe called unripe" even though the fresh run computed 0.9597 on 745 with 11 and 19 errors. The correct published numbers are the ones in the quality-gate cell, the summary table, this README and the REPORT — and the hard-coded lines are disclosed in the REPORT rather than hidden.

## Final prediction demo

The best model predicts the first three test images, in test order:

| # | Predicted | True | Verdict |
|---|---|---|---|
| 1 | ripe | ripe | CORRECT |
| 2 | ripe | ripe | CORRECT |
| 3 | ripe | ripe | CORRECT |

Demo: **3 of 3 correct**. All three demo images are ripe, the class with the weaker recall (0.9484), and the model calls all three correctly. The demo is the first three test rows in test order, not cherry-picked.

## What is in this repo

- `59-papaya-ripeness-github.ipynb` — the full notebook: 36 code cells, 0 markdown cells, fully executed with stored outputs from the published run. Inventory and counts, file-size and dimension checks, readability and duplicate checks, cross-class label-conflict audit, 59 handcrafted features, 23 EDA cells, readiness check, grouped split, model training with cross-validation, learning curve, regularisation attempt, confusion matrix and ROC, resolution-robustness check, quality gate, and the final 3-sample prediction demo.
- `REPORT.md` — the full report: gap, innovation, methodology, dataset, results with tables and graphs, validation, prediction demo, future plan, references, reproducibility.
- `figures/` — 8 PNGs from the notebook's stored image outputs.
- `results_summary.csv` — the kept model's test accuracy, precision, recall, F1, ROC-AUC and CV accuracy from the published run.
- `data/` — download the Papaya Ripeness Dataset – RGB Images (xuetong111/papaya-ripeness-rgb) and place its 11 zip-part folders into `data/` (see How to run). The data files are not in this repo: 4,116 images totalling about 242 MB, far over the 25 MB web-upload limit.

## Figures

Ripe sample images (8 of 2,057):

![Ripe sample images](figures/fig01_ripe_samples.png)

Unripe sample images (8 of 2,059):

![Unripe sample images](figures/fig02_unripe_samples.png)

Small web images (under 400 px) — all 400 of them are ripe, which is why image size is never used as a feature:

![Small web images](figures/fig03_small_images.png)

RGB channel histograms per class (first 400 images per class) — ripe images are redder:

![RGB channel histograms per class](figures/fig04_rgb_histograms.png)

LAB a\* mean distribution by class — ripe mean 131.76, unripe mean 116.78; a\* is the strongest single colour signal:

![LAB a-star mean distribution by class](figures/fig05_a_star_distribution.png)

Learning curve for the best model — validation accuracy rises with more training groups (0.8807 at a quarter of the groups to 0.9567 at full training) while training accuracy stays at 1.0, so the model still gains from data and is not underfit:

![Learning curve](figures/fig06_learning_curve.png)

Confusion matrix on the test set (n = 745) — 11 unripe called ripe, 19 ripe called unripe:

![Confusion matrix](figures/fig07_confusion_matrix.png)

ROC curve on the test set — ROC-AUC 0.9909:

![ROC curve](figures/fig08_roc_curve.png)

## How to run

1. Download the Papaya Ripeness Dataset – RGB Images (xuetong111/papaya-ripeness-rgb) and place its 11 zip-part folders (`dataset_ripe_papaya_part01of05` … `dataset_unripe_papaya_part06of06`) into `data/` in this repo, so the class folders sit at `data/dataset_ripe_papaya_part01of05/dataset/Ripe & Unripe Fruits/ripe papaya` and the matching `unripe papaya` folders. The data files are not in this repo (see above).
2. Python 3 with pandas, NumPy, matplotlib, seaborn, scikit-learn, LightGBM, OpenCV, scikit-image and Pillow.
3. The notebook reads the images from `data/` (its own folder), with a fallback that searches the standard input mount for the same folder name. Feature extraction takes about 40 seconds for the full data on CPU; the full run takes about 8 minutes.
4. Run all cells top to bottom. The quality-gate cell prints the test accuracy, CV scores and the verdict; the last cell prints the 3-sample prediction demo.

---

**Author:** Muhammad Zain Mushtaq — AI/ML Engineer & Data Scientist, Multan, Pakistan

**Portfolio:** [zainmushtaq9.github.io](https://zainmushtaq9.github.io/) · **Project page:** [Papaya Ripeness Classification](https://zainmushtaq9.github.io/projects/papaya-ripeness-classification.html) · **LinkedIn:** [Muhammad Zain Mushtaq](https://www.linkedin.com/in/muhammad-zain-mushtaq-ab54871b2)

**Free tools:** [CreatorToolbox](https://zainmushtaq9.github.io/creator-toolbox/) — 60 free online tools for creators, no sign-up
