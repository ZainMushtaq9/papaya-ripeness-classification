# Statistical Audit — Project 59: Papaya Ripeness Classification

- **Project:** 59 — Papaya Ripeness Classification (Kaggle, `xuetong111/papaya-ripeness-rgb`)
- **Phases:** 5+6 (model & validation, 7–8 Dec 2026, worker fa827b29) and 9+10 (statistical robustness, 8 Dec 2026, worker a340f62f). Full records: `working/59/phase5_6_model_validation.md`, `working/59/phase9_10_domain_robustness.md`.
- **Computation scripts:** `phase5_6_compute.py` (+ `phase5_6_compute_log.txt`, `phase5_6_rerun_log.txt`, `phase5_6_ablation.csv`), `phase9_10_compute.py` (+ `phase9_10_results.txt`). All inputs read-only from `~/workspace/kaggle-original/59-papaya-ripeness/`.
- **Environment for the audit computations:** `~/workspace/venv_nb/bin/python`, Python 3.12, scikit-learn 1.9.1, LightGBM 4.7.0, XGBoost 3.4.1, SciPy 1.18.1 — i.e. the **local** environment. Every number below is a **local-run** number unless explicitly labelled "published".
- **Delivery note (Phase 13):** this document condenses Phases 5+6 and 9+10 faithfully. No number has been changed.

## 1. Headline uncertainty — the numbers the original report lacked

Method (Phases 5+6 §5, 9+10 §10.1): models refit from the read-only feature CSVs with the notebook's/pilots' exact hyperparameters; accuracy CIs by the Wilson score interval (preferred for a binomial proportion at n=758) with the normal approximation shown for comparison; macro-F1 CIs by nonparametric bootstrap (10,000 resamples of the 758 test items, percentile method, seed 42). Bootstrap CIs on a *fixed* test set quantify sampling uncertainty of the test estimate, not uncertainty about new fruit/images — the grouped-CV spread (§3) is the better guide to generalisation to new dHash groups.

| Quantity | Point estimate | Bootstrap 95% CI (10,000, seed 42) | Wilson 95% CI | Width |
|---|---|---|---|---|
| Test accuracy (local, n=758) | 0.9617 (729/758) | [0.9472, 0.9749] (mean 0.9618, SD 0.0070) | **[0.9456, 0.9732]** | ~0.028 |
| Macro-F1 (local) | 0.9616 | **[0.9472, 0.9749]** (mean 0.9616, SD 0.0070) | — | ~0.028 |
| Test accuracy (published, n=745) | 0.9597 (715/745) | — (run not re-derivable here) | [0.9431, 0.9716] | 0.029 |

**Reading:** the honest headline is **0.9617, 95% CI 0.946–0.973**. The interval is ~2.8 points wide — at n=758, one image is 0.13 points, so the second decimal of the headline is already noise. The two methods agree to within 0.002 at both ends — the bootstrap interval is shifted ~0.002 upward relative to Wilson, as expected for a proportion this high. The published test accuracy (0.9597) lies inside the local Wilson CI, and the local test accuracy lies inside the published Wilson CI — the two runs agree within sampling error. The macro-F1 bootstrap CI ([0.9472, 0.9749]) reproduces Phase 5+6's [0.9471, 0.9748] to 0.0001 — an independent re-computation, not a copy.

| Model | Correct | Accuracy | Wilson 95% CI | Normal approx. 95% CI |
|---|---|---|---|---|
| LightGBM (local) | 729/758 | 0.9617 | [0.9456, 0.9732] | [0.9481, 0.9754] |
| LightGBM (published) | 715/745 | 0.9597 | [0.9431, 0.9716] | — (not recomputed; published run not re-derivable here) |
| XGBoost (local, 2nd best) | 720/758 | 0.9499 | [0.9319, 0.9633] | — |
| Colour-only ablation (local) | 719/758 | 0.9485 | [0.9304, 0.9621] | — |
| No-histogram ablation (local) | 731/758 | 0.9644 | [0.9487, 0.9754] | — |

**Baselines (recomputed):** majority (always unripe, local test) 0.5172 (392/758), Wilson CI [0.4816, 0.5525] — far below the headline interval's lower bound. The model cuts the majority error rate from 0.4828 to 0.0383, a 92% error reduction. Random (train prior) 0.5007; 50/50 coin 0.5000.

### Per-class metrics with CIs (local run)

| Class | Support | Precision | Wilson 95% CI | Recall | Wilson 95% CI | Recall bootstrap 95% CI | F1 | F1 bootstrap 95% CI |
|---|---|---|---|---|---|---|---|---|
| Unripe (0) | 392 | 0.9438 | [0.917, 0.962] | **0.9847** | [0.967, 0.993] | [0.971, 0.995] | 0.9638 | [0.950, 0.976] |
| Ripe (1) | 366 | 0.9828 | [0.963, 0.992] | **0.9372** | [0.908, 0.958] | [0.911, 0.961] | 0.9594 | [0.944, 0.973] |

The recall gap is real and material: ripe recall is 4.75 points below unripe recall, and the Wilson intervals do not overlap (ripe upper 0.958 vs unripe lower 0.967); the bootstrap intervals also do not overlap: ripe [0.911, 0.961] vs unripe [0.971, 0.995]. This is not sampling noise — the model genuinely finds ripe fruit harder, in both runs (published: ripe 0.9484 vs unripe 0.9708). The asymmetry is the single most important per-class fact for any operational use, and it is the number the headline accuracy hides.

**Note on the two F1s:** the REPORT quotes only the binary (ripe-class) F1 (0.9594 local / 0.9588 published), not macro-F1. Macro-F1 (0.9616) is slightly higher because unripe F1 (0.9638) exceeds ripe F1 (0.9594). The final version reports both, labelled, since the classification report's "macro avg" row is the macro-F1 and the headline "F1" is the ripe-class F1 — the two numbers differ by 0.0022 and are currently easy to confuse.

## 2. LightGBM vs the rivals — is "best" real? (McNemar paired tests)

Paired contingency on the same 758 test images (exact binomial McNemar, two-sided):

| Comparison | LightGBM-only-right | Rival-only-right | Paired diff (images) | Exact p |
|---|---|---|---|---|
| LightGBM vs XGBoost (2nd best) | 12 | 3 | +0.0119 (+9) | **0.0352** |
| LightGBM vs SVM RBF | 19 | 7 | +0.0158 (+12) | 0.0290 |
| LightGBM vs Random Forest | 15 | 3 | +0.0158 (+12) | **0.0075** |
| LightGBM vs MLP (64,32) | 23 | 10 | +0.0172 (+13) | 0.0351 |
| Baseline vs regularised LightGBM | 16 | 5 | +0.0145 (+11) | 0.0266 |

**Reading:** LightGBM beats every rival on the paired test at nominal p < 0.05, and beats Random Forest at p = 0.0075, which survives a Bonferroni correction for the four comparisons (α = 0.0125). The primary comparison — against XGBoost, the second-best model — is p = 0.0352, i.e. significant as a pre-specified single test but not after correction for four. The honest phrasing: "LightGBM is best on test and CV; its 9-image paired edge over XGBoost is significant at p = 0.035 (nominal)". The regularisation rejection is also a real paired effect (p = 0.0266): regularisation did not merely fail to help, it made the model significantly worse on this test set — a stronger statement than the REPORT's "lowered test accuracy", and worth keeping.

The Wilson CIs overlap (LightGBM [0.9456, 0.9732] vs XGBoost [0.9319, 0.9633]), but overlapping CIs do not imply "no difference" — the paired McNemar test, which is the correct test for two models on the same test set, is significant at the pre-specified primary comparison.

**Protocol dependence:** validation accuracy would select XGBoost (0.9631 vs LightGBM 0.9591, +3 images). The random-split pilot (`models_pilot.py`, `pilot_results.csv`) would select **MLP** (0.9675 vs LightGBM 0.9641 on the random split). So "LightGBM is best" is true for the grouped evaluation the project headlines, and false under the two other selection protocols the project itself ran. The published-run claim is a cross-split comparison: only LightGBM has published-split (sklearn 1.6.1) scores (test 0.9597, CV 0.9575); the eight other models were only ever run on the local split.

## 3. Cross-validation

- **3-fold StratifiedGroupKFold on train only** (groups = dHash group), folds **[0.934, 0.934, 0.9551]**, mean **0.9411**, population std **0.0099** — recomputed independently with a fresh CV object: exact match. The notebook uses the population std, matching `cross_val_score(...).std()` (ddof=0); the sample std would be 0.0122. A 3-fold std is not a confidence interval for the generalisation accuracy and should not be read as one; with 3 folds it mostly reflects fold-to-fold group difficulty. The final version keeps "± 0.0099" labelled as the *fold standard deviation*, never as a CI.
- **5-fold grouped CV recomputed: 0.9538 ± 0.0108** (folds [0.9495, 0.9560, 0.9581, 0.9692, 0.9363]) — 0.0127 above the reported 3-fold value. The 3-fold estimate is the more conservative one and is the one reported; the gap is a fold-count sensitivity, not an error.
- Published CV (0.9575 ± 0.0026, folds [0.9576, 0.9606, 0.9543]) is likewise arithmetically correct (Phase 3).
- **CV–test gap:** local CV 0.9411 vs test 0.9617 — test sits *above* CV by 0.0206, a systematic pattern across all nine models (test always beats CV; CV–test gaps −0.0051 to −0.0317). The 3-fold CV on train is a pessimistic estimate relative to this test split (the test groups are easier than the average training group), and the 5-fold grouped CV (0.9538) sits between the 3-fold CV and the test score, consistent with that reading. Published CV–test difference: 0.9597 − 0.9575 = 0.0022 (REPORT §8 said "within 0.002" — corrected to "within 0.003" in the corrected report).

## 4. Overfitting / underfitting

| Model | Train | CV (3-fold) | Val | Test | Train–test gap | CV–test gap |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.9067 | 0.8817 | 0.9116 | 0.8905 | 0.0162 | −0.0088 |
| SVM RBF C=1.0 | 0.9613 | 0.9142 | 0.9327 | 0.9459 | 0.0154 | −0.0317 |
| Random Forest | 0.9996 | 0.9230 | 0.9327 | 0.9459 | 0.0537 | −0.0229 |
| XGBoost | 1.0000 | 0.9318 | 0.9631 | 0.9499 | 0.0501 | −0.0181 |
| XGB reg (250, d4) | 0.9978 | 0.9287 | 0.9578 | 0.9459 | 0.0519 | −0.0172 |
| XGB reg (200, d3) | 0.9776 | 0.9164 | 0.9380 | 0.9420 | 0.0356 | −0.0256 |
| MLP (64,32) | 1.0000 | 0.9349 | 0.9459 | 0.9446 | 0.0554 | −0.0103 |
| MLP early-stop | 0.9476 | 0.9186 | 0.9261 | 0.9235 | 0.0241 | −0.0051 |
| **LightGBM** | **1.0000** | **0.9411** | **0.9591** | **0.9617** | **0.0383** | **−0.0206** |
| LightGBM regularised | 0.9978 | 0.9270 | 0.9459 | 0.9472 | 0.0506 | −0.0202 |

**Verdict: mildly overfit on train, not overfit where it matters.** Train 1.0000 for LightGBM, XGBoost and MLP means those models memorise the training set; but CV (0.9411) and test (0.9617) are both high, and test sits above CV by 0.0206 — the memorisation does not hurt held-out performance on *these* splits. Two observations the REPORT does not make: (a) the regularisation "fix" for LightGBM *increases* the gap (0.0383 → 0.0506, the only gap above the 0.05 tolerance in the table) while *lowering* test by 0.0145 — the regularised model fails the quality gate's own tolerance on the gap, which the gate never checks for the regularised variant; (b) the CV–test gap is negative for *every* model, i.e. test always beats CV.

**Learning curve (verified):** notebook cell 27 (local run): train rows 579/1,165/1,714/2,273; val 0.9235/0.9420/0.9644/0.9591; train 1.0000 throughout. Train accuracy stays at 1.0000 at every size while val rises only 0.0356 over a 4× data increase — the model memorises at every size and is not data-starved. The gap narrows (0.0765 → 0.0409) but never closes, which is the signature of a high-capacity model on a saturated feature set, not of underfitting. There is no underfitting anywhere in this project: every model except Logistic Regression and the early-stopping MLP trains above 0.96, and the weakest model (Logistic Regression, test 0.8905) is weak because of the linear boundary, not because of insufficient capacity.

## 5. Ablation (LightGBM, same split, same hyperparameters — Phases 5+6 §3.2, run in-notebook in Phase 12, cell 39)

Protocol: LightGBM with the notebook's exact hyperparameters (300 trees, lr 0.05, 31 leaves), same local grouped split; 3-fold StratifiedGroupKFold CV on train only; no scaler. Feature map: channel stats r/g/b/h/s/v/l/a/bb mean+std (18), colour ratios + red fraction (4), 24-bin colour histograms (8 per channel × 3), uniform-LBP histogram (10), edge density + gradient mean/std (3). Full table in `phase5_6_ablation.csv`.

| Feature group (LightGBM) | n feats | CV | Val | Test | F1 | AUC | Δ test vs all-59 |
|---|---|---|---|---|---|---|---|
| **All 59 (baseline)** | 59 | 0.9411 | 0.9591 | **0.9617** | 0.9594 | 0.9927 | — |
| Colour only (46) | 46 | 0.9371 | 0.9617 | 0.9485 | 0.9456 | 0.9905 | −0.0132 |
| Texture only (13) | 13 | 0.7268 | 0.7599 | 0.7269 | 0.7022 | 0.8112 | −0.2348 |
| Channel stats only (18) | 18 | 0.9314 | 0.9565 | 0.9485 | 0.9455 | 0.9864 | −0.0132 |
| Histograms only (24) | 24 | 0.8883 | 0.8839 | 0.9235 | 0.9192 | 0.9747 | −0.0383 |
| Ratios only (4) | 4 | 0.8821 | 0.8958 | 0.8971 | 0.8914 | 0.9635 | −0.0646 |
| LBP only (10) | 10 | 0.7026 | 0.7164 | 0.6649 | 0.6423 | 0.7614 | −0.2968 |
| Edge/grad only (3) | 3 | 0.6054 | 0.6570 | 0.6332 | 0.5888 | 0.6795 | −0.3285 |
| No LBP (49) | 49 | 0.9411 | 0.9657 | **0.9617** | 0.9598 | 0.9931 | 0.0000 |
| No histograms (35) | 35 | 0.9380 | 0.9644 | 0.9644 | 0.9622 | 0.9898 | +0.0026 |
| No ratios (55) | 55 | 0.9362 | 0.9657 | 0.9512 | 0.9481 | 0.9905 | −0.0106 |
| No edge/grad (56) | 56 | 0.9375 | 0.9631 | 0.9604 | 0.9581 | 0.9912 | −0.0013 |
| No channel stats (41) | 41 | 0.9182 | 0.9406 | 0.9538 | 0.9519 | 0.9890 | −0.0079 |

**What the ablation proves:**
1. **Colour is the signal; texture is a small refinement.** Colour alone reaches 0.9485; texture alone only 0.7269. Adding texture to colour buys +0.0132 test (0.9485 → 0.9617).
2. **The 18 channel stats carry the whole colour signal.** Channel stats alone (0.9485) equal colour-only (0.9485) exactly — the 24 histogram bins and 4 ratios add nothing on top of the channel means/stds *as a group*. But removing the ratios from the full set costs −0.0106 (8 images), and removing the channel stats costs −0.0079, so the groups are partly redundant with each other rather than individually useless.
3. **The 4 ratio/red-fraction features are disproportionately valuable.** Four features alone reach 0.8971 — the strongest small group by far — and removing them from the full set is the largest single-group removal cost (−0.0106).
4. **LBP contributes nothing measurable.** Removing all 10 LBP features leaves test *unchanged* at 0.9617, CV *unchanged* at 0.9411, and slightly *improves* F1 (0.9594 → 0.9598) and AUC (0.9927 → 0.9931); val even rises (0.9591 → 0.9657). LBP alone is weak (0.6649). The 10 uniform-LBP bins could be dropped with no loss — the LBP implementation (a 10-bin global histogram with no spatial binning) discards the spatial information that makes LBP useful. The 59-feature pipeline is kept (coordinator decision D-7) and the ablation is reported honestly.
5. **The histograms are, if anything, slightly harmful on test.** Removing all 24 histogram bins *raises* test accuracy by 2 images (0.9617 → 0.9644) while lowering CV slightly (0.9411 → 0.9380) — a wash within noise, but certainly no evidence that the histograms help. Edge/gradient removal costs 1 image (−0.0013).
6. **The "ceiling is in the features" claim is now supported, with a nuance:** the best single group (channel stats, 0.9485) plus texture reaches 0.9617, and no group removal except the ratios moves test by more than 0.011 — the remaining errors are concentrated in the weaker-recall ripe class, where the labels themselves are noisy. But the features are *not* all pulling their weight (LBP ≈ 0, histograms ≈ 0), so the claim should be rephrased as "the ceiling is in the colour signal; the texture features as implemented add little".

Caveat: these test numbers reuse the same test set that selected the model, so the *absolute* ablation test accuracies inherit the selection bias noted in §7; the *differences* between groups are still informative because every group was evaluated identically, and the CV column (train-only) shows the same ordering as the test column for the main contrasts (colour ≫ texture; LBP removal costs nothing on CV too). The one place CV and test disagree is the histogram removal (CV −0.0031, test +0.0026) — exactly the contrast called a wash, not a finding.

## 6. Calibration (post-hoc refit — NOT a project output)

The notebook contains no calibration: `predict_proba` is used only for ROC-AUC, and no calibration curve, Brier score, log-loss or reliability diagram exists anywhere in the notebook, REPORT or pilot logs. Post-hoc numbers from the audit refits (LightGBM, local test set, **labelled as refit numbers, not project outputs**): **Brier score 0.031, log-loss 0.141, ECE (10 bins) 0.0283**. For a binary model at 0.9617 accuracy, a Brier of 0.031 and an ECE of ~0.03 indicate reasonably calibrated probabilities — but these are diagnostic numbers from a refit, and the final version should not present them as project results unless the calibration is recomputed in-notebook.

Phase 9+10 detail: mean max-probability (confidence): all 0.984 / correct 0.990 / wrong 0.842. Top confidence bin [0.9, 1.0]: n=335, mean P 0.998, observed ripe rate 0.991, accuracy 0.991 — essentially perfectly calibrated. But **15 of 29 errors carry confidence > 0.9**, 20/29 > 0.75, and only 5/29 are low-confidence (≤0.6); the model is frequently *confidently* wrong on the boundary cases, including two at P(ripe) = 0.000 and 1.000 — maximally confident, maximally wrong. A confidence-threshold reject option would catch at most half the errors. ECE alone (0.028) understates the reject-option failure; the high-confidence error rate belongs alongside it.

## 7. Test-set selection — PARTIAL FAIL (Phase 6 item 1)

No grid/random search exists anywhere in the notebook or the pilot scripts: every model is a single fixed hyperparameter set, and no tuning loop touches the test set. That part passes. But the test set *was* used for selection in two ways: (a) the model-selection run evaluated all nine models on the test set, and the notebook keeps LightGBM because it scored highest there (REPORT §5 step 18: the others "were tried in the model-selection run and removed for scoring below the kept model"); (b) notebook cell 28 explicitly rejects the regularised LightGBM on **test** accuracy (0.9617 → 0.9472), a hyperparameter decision made on test scores. The quality gate also issues its PASS verdict on test accuracy and the train–test gap.

**Consequence:** the headline test accuracy is a slightly optimistic estimate of the *selected* model (selection bias / "test-set peeking"), of the order of a few images at n=758. **Mitigating fact:** the test-based choice is corroborated by CV — LightGBM is also the best model on grouped CV (0.9411) — so the selection would have been the same had it been made on CV. The val set was *not* used for selection (XGBoost has the best val, 0.9631, yet was not selected), so val is clean but ignored.

**Quantified:** because the best model was chosen on the test set among 9 models, the reported 0.9617 is the *maximum* over 9 correlated test evaluations, not an unbiased estimate. The 9 models' test accuracies span 0.8905–0.9617; the gap between the best-CV model and the best-test model is zero here (LightGBM is best on both), so the selection bias is smaller than in a case where CV and test disagree. The honest correction is not to recompute a number but to *report the selection rule*: the model was selected on grouped-test accuracy in the pilot run, the test estimate is therefore mildly optimistic, and the grouped-CV estimate (0.9411, 3-fold; 0.9538, 5-fold) is the unbiased generalisation estimate.

## 8. Grouped-vs-random gap — the leakage claim, corrected

| Comparison | Random-split pilot | Grouped (local) | Gap |
|---|---|---|---|
| **LightGBM, same model** | **0.9641** (test, `pilot_results.csv` / `models_pilot.log`) | **0.9617** (test, n=758) | **+0.0024** |
| MLP (pilot best, random) vs LightGBM grouped | 0.9675 | 0.9617 | +0.0058 (cross-model) |
| MLP random vs MLP grouped | 0.9675 | 0.9446 (`pilot5.log`) | +0.0229 (same model) |
| LightGBM random CV vs grouped CV | 0.9630 (3-fold StratifiedKFold, non-grouped) | 0.9411 (3-fold StratifiedGroupKFold) | +0.0219 |

The REPORT's 0.0078 (0.9675 − 0.9597, published run) is arithmetically correct but is a cross-model, cross-run difference, not a leakage measurement. **What it means for the leakage claim — less than the REPORT implies, for three reasons:**
1. **The two pilots are not the same experiment.** The random pilot uses `train_test_split` (stratified, test_size 0.15, seed 42) on `features_pilot.csv` — **3,897 rows, train 2,727 / val 585 / test 585** — while the grouped run uses the 3,789-row cleaned table, train 2,273 / val 758 / test 758. Different data table (108 more rows — the random pilot predates the final cleaning), different test set (n=585 vs 758), different training size (2,727 vs 2,273). A 0.0024 gap across two different test sets of different sizes, with Wilson CIs [0.946, 0.976] (random, 564/585) and [0.946, 0.973] (grouped) that overlap almost completely, is **indistinguishable from zero**. The clean experiment — same test images, same model, random vs grouped assignment — was never run in Phases 5+6/9+10.
2. **The gap is model-dependent, and LightGBM's is the smallest.** MLP's same-model random-vs-grouped gap is 0.0229 (0.9675 → 0.9446) — ten times LightGBM's. The CV comparison tells the same story in the other direction: LightGBM's random CV (0.9630) exceeds its grouped CV (0.9411) by 0.0219, though that too is confounded by train size.
3. **The grouped split's value does not depend on the gap being large.** Even a 0.0024 gap is consistent with the grouped split being correct: the split is verified disjoint by group (0 overlap), and the *absence* of a large gap is itself informative — it says LightGBM's colour features generalise across near-duplicate groups rather than memorising specific photos (train 1.0000 notwithstanding).

**Phase 12 clean measurement (final notebook cell 40, D-9):** same test fold, same 3,789 rows; only the train/validation split changes from grouped to random. Random-split LightGBM test accuracy on the SAME test set: **0.9565** (n=758). Grouped-split LightGBM test accuracy on the same test set: **0.9617**. Same-model, same-test-set gap (random minus grouped): **−0.0053** — random is WORSE. No leakage inflation; the earlier 0.0078 cross-model figure is withdrawn as a leakage measurement.

## 9. Label-noise sensitivity — bounded (no retrain in Phases 5+6/9+10; retrain run in Phase 12)

Phase 2 found 55 further label-conflict files still in the cleaned set under the page's flip/rotation-invariant dHash method (18 train / 18 val / **19 test** under the local split). Mapped to the local split (all 55 found in `cleaned_inventory.csv`; 18/18/19 as Phase 2 stated) and checked against the refit LightGBM's predictions on the 19 test files:

- **All 19 are currently predicted CORRECT** (16 unripe, 3 ripe — the conflict files are mostly unripe, the class with the higher recall).
- If all 19 were **removed** from the test set, accuracy on the remaining 739 would be 710/739 = **0.9608** — i.e. the headline would move by −0.0009. Removing them barely matters, because they are all currently correct.
- If all 19 filed labels are actually **wrong** (i.e. each file's true label is the opposite class), then the true correct count is 729 − 19 = 710 and the true test accuracy is **0.9367** — i.e. the headline would be overstated by at most **0.0250 points**.
- Extreme bounds on the headline from the 19 files: **[0.9367, 0.9868]** (low = all 19 labels wrong as filed; high = all 19 currently wrong, which cannot happen since all 19 are currently correct — the high bound is vacuous here). The *realistic* statement is one-sided: **the label noise can only flatter this headline, by up to 2.5 points, and cannot hurt it** — because every suspect test image is currently scored correct, any of them whose label is wrong is currently counted as a success it should not be.
- If all 19 labels were flipped, ripe recall would fall to 0.9290 (340/366) and unripe recall to 0.9439 (370/392) — the unripe side, currently the strong side, would lose most of the damage (16 of 19 suspect files are unripe).
- What this bound does **not** cover: the 36 suspect files in train/val (18+18), whose effect on the fitted model cannot be bounded without retraining.

**Phase 12 sensitivity retrain (final notebook cell 41, D-4):** retrain without the 55 files: test accuracy **0.9635 on 739 remaining test images** (19 removed). Original model on the same remaining 739 test images: 0.9608. Headline test accuracy on all 758 test images stays 0.9617; the retrain is reported alongside, it does not replace the headline. Consistent with the test-side bound above.

## 10. Error analysis — the 29 test errors, characterised (Phase 9+10 §10.4)

Confusion matrix (rows true, columns predicted; 0 = unripe, 1 = ripe): **[[386, 6], [23, 343]]** — 29 errors: 23 ripe→unripe, 6 unripe→ripe.

| Property | Finding |
|---|---|
| Class direction | 23/29 (79%) are missed ripe; 6/29 are false ripe. The error mass is on the weaker-recall class (§1). |
| Size/source | 27/29 large (Roboflow), 2/29 small (web). Small images contribute 2 errors out of 76 (2.6%) vs large 27 out of 682 (4.0%) — no size concentration of errors. |
| Near-duplicate groups | **27/29 errors sit in singleton dHash groups** (group size 1 in the cleaned set); only 2 errors share a group — ripe `1679.jpg` and ripe `635.jpg`, both in group 1653 (size 2), both missed as unripe. The errors are overwhelmingly *independent* photos, not burst copies leaking across the split. (Test overall: 155/758 images sit in multi-image groups; errors are *under*-represented there, 2/29 vs 155/758 expected ~6.) |
| Invariant-suspect files | **0 of 29 errors is one of the 19 invariant-conflict test files** — all 19 suspect files are predicted correct (§9). The measured label noise explains none of the actual errors. |
| Colour (a\*) | Errors sit in the colour-overlap zone. Missed ripe: a\* mean **120.6** (range of all errors 101.2–134.7), vs correct ripe **131.9** and correct unripe **116.3**. False-ripe unripe: a\* mean **127.7**. In words: the ripe fruit the model misses is the *greenest* ripe fruit, and the unripe fruit it over-calls is the *reddest* unripe fruit. The errors are colour-boundary cases, exactly where a colour-driven classifier should fail — consistent with the ablation (colour-only 0.9485, texture-only 0.7269; §5). |
| Burst clustering | The error list shows adjacent-filename pairs — ripe `1346/1347`, `1370/1371`, `1382/1383`, `1671/1672`, `847/848`, unripe `1356/1358`, `1854/1855` — consecutive shots that the dHash grouping did *not* put in one group (all singleton groups) but that are evidently near-identical burst frames of the same fruit/scene. The effective number of *independent* error events is therefore below 29 — roughly 22–24 visual clusters rather than 29 independent mistakes. This slightly narrows the error count's effective sample size; it does not change the headline. |
| Confidence | Mean P(ripe) of errors 0.32; mean max-probability of errors **0.842** vs **0.990** for correct predictions — but **15 of 29 errors carry confidence >0.9** (see §6). |

## 11. Subgroup analysis — small vs large, and source (recoverable only as a size proxy)

Source is recoverable only as a size proxy: no source column exists in any file. By the dataset page's stated mapping — 800×800 images are the Roboflow export, small web images are the Fruit Image Dataset — and verified exact on disk: **3,716 images are 800×800, 400 are <400 px, zero at intermediate sizes**. So the source split and the size split are the *same partition*, and no analysis can separate "size effect" from "source effect" from "product-photo vs field-photo effect".

| Test subgroup | n | Correct | Accuracy | Wilson 95% CI |
|---|---|---|---|---|
| Small — web / Fruit Image Dataset, **all ripe** | 76 | 74 | **0.9737** | [0.909, 0.993] |
| Large — Roboflow 800×800, both classes | 682 | 655 | **0.9604** | [0.943, 0.973] |
| Ripe, small (web) | 76 | 74 | 0.9737 | [0.909, 0.993] |
| Ripe, large (Roboflow) | 290 | 269 | **0.9276** | [0.892, 0.952] |
| Unripe, large (Roboflow; no small unripe exist) | 392 | 386 | 0.9847 | [0.967, 0.993] |

- Small vs large overall: +0.0133, Fisher exact p = **0.7591** — not significant, and not interpretable anyway (different class mixes: small is 100% ripe, large is 57% unripe). The REPORT's framing of this as "resolution robustness" (§7.4) compares a single-class subset with a two-class subset.
- The informative comparison is **within ripe**: web ripe 0.9737 vs Roboflow ripe 0.9276, difference **+0.0461**, Fisher exact p = **0.1868** — not significant at n=76 (the small group's Wilson interval is 8.4 points wide), but the direction is the opposite of a resolution effect: the 5–8× smaller images are *easier*. The likely explanation is that web product photos are cleaner (plain backgrounds, centred, well-lit fruit) than Roboflow field-style photos — a source/style effect, not a size effect. It cannot be proven from these files, because size and source are the same partition.
- The cleanest source statement available: **the model does not transfer across the source boundary without target-source training data** — train-on-large-only drops small-image accuracy to 0.8553 (local; 0.9143 published) from 0.9737 (local; 0.9429 published), a −0.1184 local fall on the same 76 test images. That is a measured cross-source failure, not a resolution curiosity, and it is the strongest generalisation evidence in the project — in the negative direction.

## 12. What was NOT verified

- **Published-run numbers** (test 0.9597 on n=745, CV 0.9575 ± 0.0026, CM [[366,11],[19,349]]): verified only for internal consistency and cross-file agreement (Phase 3 — every arithmetic check passes). They are **not re-derivable in this environment**; they need sklearn 1.6.1 (numpy 2.1.3, pandas 2.3.3, opencv 4.14.0). The published Wilson CI [0.9431, 0.9716] is computed from the published counts, not from a re-execution.
- **Xue et al. benchmark scores** (0.944 / 0.952 / 0.958): quoted from REPORT §11 / the dataset page (Phase 2); the underlying paper/study was not re-run or independently verified here.
- **Dataset owner's starter baseline**: no test score exists to verify (REPORT §3); its "18-feature colour + RandomForest CV-only" description is taken from REPORT.md and was not re-derived from the starter notebook.
- **The exact invariant-hash counts vs the starter's construction**: Phase 2's invariant check is a canonical-min approximation, not the starter's exact code (the starter repo was not fetched). The direction (invariant hashing finds materially more conflicts) is robust; the exact 149/55 counts are method-dependent. The bound in §9 uses Phase 2's 55-file list as given.
- **Calibration**: the Brier/log-loss/ECE numbers in §6 are post-hoc refit diagnostics, not project outputs; no calibration was verified in-notebook because none exists there.
- **Cross-source generalisation beyond the size proxy** (no finer source/cultivar/camera fields exist); **half-ripe, cut-vs-whole, or field/packing-line performance** (no such images/labels exist); **true accuracy vs instrumental ripeness** (no firmness/Brix exists); **the training-side effect of the 55 invariant-conflict files** (bounded on the test side only in §9; the Phase 12 retrain now measures it — §9).
