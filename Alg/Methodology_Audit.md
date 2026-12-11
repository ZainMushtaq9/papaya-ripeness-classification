# Methodology Audit — Project 59: Papaya Ripeness Classification

- **Project:** 59 — Papaya Ripeness Classification (Kaggle, `xuetong111/papaya-ripeness-rgb`)
- **Sources:** Phase 2 dataset audit, Phase 3 code audit, Phases 5+6 model & validation, Phases 9+10 domain & robustness, Phase 12 verification log. Full records in `working/59/`.
- **Delivery note (Phase 13):** this document condenses the phase records faithfully. No number has been changed.

## 1. Dataset and task

- **Dataset:** Papaya Ripeness Dataset – RGB Images (Kaggle `xuetong111/papaya-ripeness-rgb`, updated 2026-10-27). 4,116 JPGs, ripe 2,057 / unripe 2,059, 241.6 MB; 11 zip-part folders, `dataset/Ripe & Unripe Fruits/<class>/N.jpg`.
- **Sources (per the dataset page):** Roboflow Papaya-maturity v15 (Academy Workspace, 2024; 1,657 ripe + 2,059 unripe at 800×800) + Kaggle Fruit Image Dataset 22 Classes (Md. Sagor Ahmed, 2023, CC0; 400 small ripe web images, ~90–160 px). The page asks authors to cite the original sources and states their licences still apply; neither source is cited in README/REPORT (see §6, limitation L-10).
- **Task:** binary ripe/unripe classification from RGB photos. The binary framing is a property of the dataset's construction, not of papaya ripening: the source classes were *belum matang* (unripe), *matang* (ripe), and *setengah matang* (half-ripe), plus multi-label images — and the half-ripe and multi-label images were **removed** when the dataset was built. Papaya ripening is a continuous climacteric process (green → colour break → half-ripe → ripe → overripe); the hardest cases — fruit at colour break, the exact boundary a grader must call — were deleted before training.
- **Labels:** class folder names, inherited from two community sources whose "labelling criteria are not published" (dataset page, Limitations). No firmness measurement (the ground truth in Santos Pereira 2018), no Brix/sugar reading, no colourimeter value, no harvest-date/age record exists anywhere on disk or on the page.

## 2. Pipeline (23-step method, as in REPORT §5, with the Phase 12 corrections)

1. Inventory: 4,116 images, per-part counts verified exactly (Dataset_Audit.md §1).
2. Readability: 0 unreadable (full PIL scan).
3. Dimensions: 80 distinct sizes; (800,800): 3,716; small (<400 px either side): 400, all ripe.
4. File sizes: min 1.3 / median 54.7 / max 232.4 / mean 60.1 KB; total 241.6 MB.
5. Brightness: ripe grey mean 137.3, unripe 112.7 (32×32 downsampled); 0 near-black, 0 near-white.
6. Exact duplicates by MD5: 153 groups, 218 extra copies, largest 4; pixel hash agrees exactly.
7. Cross-class exact pair: ripe `718.jpg` = unripe `1219.jpg` (1 pair verified; the page's 4-image claim is half-unverified).
8. Near-duplicate audit by plain dHash (cv2, Hamming ≤ 6, single-linkage): 3,219 groups, 1,228 images in multi-image groups, largest 82; 14 cross-class groups (249 files); 105 direct cross-class pairs involving 116 files.
9. Cleaning: drop 116 conflict files + 218 duplicate copies (overlap 7), total dropped 327; cleaned 3,789 (ripe 1,827 / unripe 1,962) in 3,213 groups; 324 small images remain. **Cleaning is complete under plain dHash only** — under the flip/rotation-invariant dHash the page prescribes, 55 further conflict files remain in the cleaned set, 19 in the test split (Dataset_Audit.md §4).
10. Features: 59 handcrafted features per image (see §3), extracted at 64×64, ~0.01 s/image on CPU.
11. Feature table: `features.csv`, 3,789 rows × 62 columns (59 features + `label` + `is_small` + `group`); 0 missing, 0 infinite, 0 duplicated vectors; rows align exactly with `cleaned_inventory.csv`; 6 rows recomputed from images with max abs diff 0.0.
12. Split: StratifiedGroupKFold (5 folds, seed 42) on the cleaned set, grouped by dHash group — fold 0 = test, fold 1 = validation, folds 2–4 = train. Local split (sklearn 1.9.1): train 2,273 (ripe 1,095 / unripe 1,178) / val 758 (366 / 392) / test 758 (366 / 392). Published split (sklearn 1.6.1): 2,281 / 763 / 745. Group overlap 0/0/0 in both runs.
13. Model selection: nine classical models compared in the pilot run on the same 59 features and the same local grouped split (see §4).
14. Final model: LightGBM, 300 trees, learning rate 0.05, 31 leaves, `random_state=42`.
15. **Features are used raw; no scaler is fitted anywhere in the pipeline** (Phase 12 correction D-3 — the original REPORT §5 step 18 claim "on standardised features" was false; the notebook contains no scaler. The pilot LR/SVM/MLP pipelines do use `StandardScaler`, refit inside every CV fold).
16. Validation: 3-fold StratifiedGroupKFold CV on the training split only (folds [0.934, 0.934, 0.9551], 0.9411 ± 0.0099); 5-fold grouped CV 0.9538 ± 0.0108 (audit refit).
17. Metrics: accuracy, precision/recall/F1 (binary, `pos_label=1` = ripe), ROC-AUC on `predict_proba`[:,1]; confusion matrix; classification report.
18. Learning curve: train rows 579/1,165/1,714/2,273; val 0.9235/0.9420/0.9644/0.9591; train 1.0000 throughout.
19. Regularisation attempt: LightGBM regularised (train 0.9978, val 0.9459, test 0.9472, CV 0.927, gap 0.0506) — rejected; regularisation widens the gap and lowers test accuracy (McNemar p = 0.0266).
20. Resolution robustness: small test 0.9737 (n=76) / large 0.9604 (n=682); train-on-large-only: small 0.8553, large 0.9560, train n=2,078.
21. Quality gate: PASS (train–test gap 0.0383 inside the 0.05 tolerance).
22. Demo: 3/3 — final notebook cell 36: first unripe test image + first two ripe test images, per-sample verdicts (Phase 12, D-12).
23. New in Phase 12 (final notebook cells 37–41): uncertainty (Wilson + bootstrap CIs, both F1s, local majority baseline), feature importance (gain + permutation), ablation, clean same-test-set random-vs-grouped measurement, sensitivity retrain without the 55 invariant-conflict files.

## 3. Features — the 59-feature recipe (59-vs-62 reconciliation, resolved in Phase 7+8)

Both numbers are correct; they count different things, and REPORT §6 already states the reconciliation correctly ("59 handcrafted features per image (62 columns with label, group, is_small)").

| Group | Count | Features |
|---|---|---|
| Channel stats (9 channels × mean+std) | 18 | `r/g/b/h/s/v/l/a/bb` × `_mean/_std` |
| Colour ratios + red fraction | 4 | `r_g_ratio`, `r_b_ratio`, `a_minus_b`, `red_frac` |
| Colour histograms | 24 | 8 bins × 3 RGB channels (`hist_c0/c1/c2_b0–b7`) |
| Uniform-LBP histogram | 10 | `lbp_b0–b9` |
| Edge/gradient | 3 | `edge_density`, `grad_mean`, `grad_std` |
| **Total model inputs** | **59** | |

`features.csv` has **62 columns = 59 features + `label` + `is_small` + `group`** (target, resolution flag excluded from features by cell 24, dHash grouping key). Cell 24 confirms 59 at runtime; the independent refit (Phase 5+6) uses the same 59.

**Provenance wrinkle, confirmed (not a value error):** the on-disk column order is `label, is_small, group`, whereas cell 23 constructs `label, group, is_small`; and `features.csv` is **byte-identical to `features_grouped.csv`** (MD5 `bec93fbd…`). The shipped cache is therefore the pilot/grouped build, not a file written by cell 23 as written. Values are unaffected (cell 24 selects columns by name; Phase 2's 6-row recompute from images gives max abs diff 0.0).

**One wording slip (fixed in Phase 12, N-4):** REPORT §5 step 13 listed "luminance-style measures" as a separate item, but no such feature exists beyond the L-channel mean/std already counted inside the 18 channel stats. The step's arithmetic (18+4+24+10+3) is still 59 — a phantom list item, not a miscount; the phrase was deleted.

## 4. Models compared (all nine, same 59 features, same local grouped split; refit exactly in Phases 5+6)

| Model | Train / CV / Val / Test / F1 / AUC |
|---|---|
| Logistic Regression (scaled pipeline, max_iter=2000) | 0.9067 / 0.8817 / 0.9116 / **0.8905** / 0.8819 / 0.9555 |
| SVM RBF, C=1.0 (scaled pipeline, probability=True) | 0.9613 / 0.9142 / 0.9327 / **0.9459** / 0.9427 / 0.9871 |
| Random Forest, 300 trees, max_depth 12 | 0.9996 / 0.9230 / 0.9327 / **0.9459** / 0.9428 / 0.9904 |
| XGBoost, 300 trees, depth 5, lr 0.05 (subsample/colsample 0.8) | 1.0000 / 0.9318 / **0.9631** / **0.9499** / 0.9463 / 0.9915 |
| XGBoost regularised, 250 trees, depth 4, reg_lambda 2.0 (subsample/colsample 0.8, min_child_weight 3) | 0.9978 / 0.9287 / 0.9578 / **0.9459** / 0.9422 / 0.9894 |
| XGBoost regularised, 200 trees, depth 3, reg_lambda 2.0 (subsample/colsample 0.8, min_child_weight 5) | 0.9776 / 0.9164 / 0.9380 / **0.9420** / 0.9380 / 0.9873 |
| MLP (64, 32) (scaled pipeline, max_iter 500) | 1.0000 / **0.9349** / 0.9459 / **0.9446** / 0.9421 / 0.9830 |
| MLP (64, 32), alpha 0.001, early stopping (scaled pipeline, validation_fraction 0.1, n_iter_no_change 20) | 0.9476 / 0.9186 / 0.9261 / **0.9235** / 0.9185 / 0.9718 |
| **LightGBM, 300 trees, lr 0.05, 31 leaves** | **1.0000 / 0.9411 / 0.9591 / 0.9617 / 0.9594 / 0.9927** |

**Reproduction note:** the first refit of the two XGB-regularised variants and the early-stopping MLP used the REPORT's shorthand hyperparameters and came out slightly off (XGB-reg-depth4 test 0.9525 vs 0.9459; MLP-earlystop CV 0.9116 vs 0.9186). The pilots' actual hyperparameters — subsample/colsample 0.8 and min_child_weight 3/5 for the XGB variants, validation_fraction 0.1 / n_iter_no_change 20 for the MLP — were then read from `pilot6_rest.py` and rerun exactly: **all nine models now reproduce `results_summary.csv` to all 4 decimals on every reported metric**. The REPORT's shorthand omits those parameters; the corrected report prints the full hyperparameter sets.

**The 90% rule, checked (fixed in Phase 12, M-7).** REPORT §7.1 said "every tried model except Logistic Regression clears 90% on the local run, so the 90%+ selection rule keeps LightGBM as the single final model". The first clause is true (8 of 9 clear 0.90); the inference is not — a 90% threshold would keep eight models, not one. The actual selection rule used was **best test accuracy in the pilot run**, corroborated by highest grouped CV. The corrected report states the rule as "highest grouped-test accuracy, corroborated by highest grouped CV".

**Alternatives NOT tried (Phase 5+6 §2.3):** small CNN from scratch (REPORT Future Plan 6 — the single most informative follow-up, on the identical grouped splits); transfer learning, e.g. fine-tuned ResNet-18 (no pretrained baseline exists anywhere for this dataset); depth fusion (companion depth maps exist for these same fruits; REPORT Future Plan 4; Xue et al. report depth adds ~1.4 CV points, though the page says depth "adds no consistent gain"); Vision Transformers (correctly not tried — data-hungry, 2,273 training images at 64×64, and would forfeit the interpretability advantage for no expected gain); other classical models (CatBoost, ExtraTrees, kNN, Gaussian NB, LDA/QDA, HistGradientBoosting — expected gain ≈ 0: nine models already land in a 0.8905–0.9617 band and the ablation shows the ceiling is in the *features*, not the classifier); hybrid handcrafted + CNN embeddings (optional, third priority).

**Classical ML is justified here (Phase 5+6 §2.4):** (1) dataset size — 2,273 training images is small for deep learning from scratch; no deep model has ever been run on this dataset; classical ML is the established state of the art *on this dataset*, not a fallback. (2) The representation is strong, and the signal is colour — channel stats alone (18 features) already give test 0.9485; colour alone (46 features) gives 0.9485; the full 59 give 0.9617; the single strongest feature (LAB a\*, correlation 0.6426) is a colour moment. (3) Evaluation is valid — grouped splits genuinely disjoint, test accuracy reproduced from real predictions in a clean-kernel re-execution and again from an independent refit, and the model beats the majority baseline by ~44 points. (4) Interpretability and cost are real advantages, honestly claimed — 59 named features, no pretraining, ~40 s feature extraction + seconds of training on CPU, per-feature diagnosis possible.

## 5. Splitting and leakage controls

| Control | Evidence | Verdict |
|---|---|---|
| Grouped split (dHash groups) | StratifiedGroupKFold (5 folds, seed 42); group overlap 0/0/0 in both runs, recomputed from `features.csv` + split indices (Phases 2/3/5+6) | PASS |
| File overlap | 0 by construction (each cleaned file appears once) | PASS |
| Near-duplicate leakage beyond dHash groups | aHash check: single cross-split candidate refuted at full resolution (mean \|diff\| 17.86 grey levels, 0.4% identical pixels — two different photos) | PASS |
| Duplicates cannot leak | 0 duplicate MD5 groups within any copy, 0 cross-class MD5 groups, 0 duplicated feature vectors (Phase 2) | PASS |
| No target leakage in features | 59 features computed per image from pixels only; no feature uses the label, the split, the dHash group, or `is_small`; `is_small` explicitly excluded from `feat_cols` (cell 24) and used only for the resolution check | PASS |
| No random re-split | Notebook never re-splits after cell 25; no `train_test_split` in the split path (grep: absent) | PASS |
| Scaling/imputation | No scaler in the final notebook at all; pilot pipelines fit the scaler per CV fold; 0 missing values | PASS |
| Cache validation | Weak — cells 10/18/23 trust row count only; on-disk `features.csv` is the pilot build (column order differs). Caches verified exact independently (33/33 hash spot-checks; 6-row feature recompute diff 0.0) | Fragility, not a leak |
| Label-noise residual | 55 invariant-conflict files remain in the cleaned set (19 in test) — label noise, not leakage: their conflicting counterparts were removed by the plain audit, so no test image is a copy of a training image; the test *labels* are what is suspect | Disclosed; bounded (Statistical_Audit.md §9) |

## 6. Validation design and its one partial failure

**Validation checklist (Phase 6 §4.1): 6 PASS, 1 PASS-with-disclosure, 1 PARTIAL FAIL.**

| # | Item | Verdict | Evidence |
|---|---|---|---|
| 1 | Test data never used for hyperparameter tuning / model selection | **PARTIAL FAIL** | No tuning loop exists, but the test set *was* used for selection: the model-selection run evaluated all nine models on the test set and kept LightGBM because it scored highest there; cell 28 rejects the regularised LightGBM on **test** accuracy (0.9617 → 0.9472); the quality gate PASS also uses test. Mitigating fact: the test-based choice is corroborated by CV — LightGBM is also best on grouped CV (0.9411) — so the selection would have been the same had it been made on CV. The val set was *not* used for selection (XGBoost has the best val, 0.9631, yet was not selected). |
| 2 | Feature selection / scaling fitted only on training data | PASS | No scaler in the final notebook; pilot scalers refit inside every CV fold; no feature selection anywhere (all 59 features used by every model); 0 missing values. |
| 3 | CV correctly implemented (grouped? on train only? folds printed?) | PASS | `cross_val_score` with `StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)`, `groups=grp[tr_idx]`, on the 2,273-image train split only; fold scores printed ([0.934, 0.934, 0.9551]) and mean ± population std (0.9411 ± 0.0099) printed; recomputed independently: exact match. 5-fold grouped CV 0.9538 ± 0.0108 (fold-count sensitivity to record). |
| 4 | Validation independence (group disjointness) | PASS | 3,213 dHash groups, zero group overlap across every pair of splits in both runs; 0 file overlap by construction; recomputed here: overlap tr/va 0, tr/te 0, va/te 0. |
| 5 | Duplicates cannot leak between splits | PASS | See §5. Residual is label noise, not leakage. |
| 6 | Results come from actual predictions | PASS | Phase 3 clean-kernel re-execution reproduces every stored output and every headline number exactly (0 deltas); independent refit reproduces all nine models to all 4 decimals; confusion matrix recomputed from refit predictions is [[386, 6], [23, 343]], identical to the notebook's. |
| 7 | No target leakage in the features | PASS | See §5. |
| 8 | Splits and labels are used as given; no silent re-splitting or label manipulation | PASS with disclosure | Two disclosures: (a) the demo used test indices [0, 1, 2], all ripe in both runs — a single-class demo on the weaker-recall class, disclosed in README/REPORT and left unchanged in the corrected notebook (fixed in the final notebook, D-12: 1 unripe + 2 ripe); (b) the invariant-hash residual — 55 conflict files remain in the cleaned set, so the cleaned set is not conflict-free under the page's own method. |

**Checklist summary:** no FAIL on the headline number itself — the test accuracy is real, reproduced twice independently — but the headline is a selected-model estimate and should be reported with its CI and its selection rule.

## 7. Domain scope — what 0.9617 is and is not (Phase 9)

**Domain verdict:** 0.9617 is a real, honestly measured result for **sorting these two community-labelled classes of photographs** — binary ripe/unripe, half-ripe removed, labels taken from folder names with no instrumental ground truth, on a mixture of Roboflow field-style photos and web product photos — but it is **not** a measured result for grading real papayas: no firmness, Brix, or colourimeter reading was ever taken, so the "truth" the model agrees with is a human folder label, not ripeness; the commercially central half-ripe grade does not exist in the task at all, so the model has never been asked to do the decision a packing line actually makes; and no image in the test set comes from a field, an orchard, a packing line, a new cultivar, a new camera, or a new season, so the number supports no claim about any of those. What 0.9617 establishes is that colour (above all LAB a\*, ripe mean 131.76 vs unripe 116.78) separates the two labelled photo classes in this dataset, with the ripe side systematically weaker (recall 0.9372, 95% CI [0.908, 0.958]) and with the errors concentrated exactly where the colour distributions overlap. What it does not establish is ripeness itself.

- **Image provenance:** 3,716 images at 800×800 exported from Roboflow Papaya-maturity v15, plus 400 small web images (~90–160 px) from the Kaggle Fruit Image Dataset (CC0). The page notes the images "include cut fruit, several fruits per image and product photos with watermarks". Not recorded anywhere: acquisition date, location, cultivar, camera, lighting, background, or whether a photo was taken in an orchard, a market, or a studio. No lighting/background/camera variation was tested; cut fruit and multi-fruit photos are mixed in unlabelled; watermarks and product-photo styling are unmeasured confounders; no temporal dimension exists.
- **The 400 small images, all ripe — the size/source confound:** verified exactly on disk (3,716 at 800×800, 400 <400 px, zero intermediate sizes), so small ≡ web/Fruit Image Dataset and large ≡ Roboflow; size, source, and photo style cannot be separated. The ripe class is a mixture of two sources (1,657 large Roboflow ripe + 400 small web ripe before cleaning; 324 small remain after cleaning) while the unripe class is single-source. Any source-specific artefact is confounded with the ripe label in the small subset. Within ripe: web 0.9737 (74/76) vs Roboflow ripe 0.9276 (269/290), +0.0461, Fisher p=0.187, n.s. but opposite to a resolution effect — product photos are easier. Train-on-large-only drops small accuracy to 0.8553: cross-source transfer fails without target-source training data.
- **Operational cost asymmetry:** accuracy is the wrong headline for a grading line. The expensive error (unripe sold as ripe, 6) is rare but the model is worst where it matters — ripe recall 0.9372 is the number that should lead, with a cost-weighted operating point the project never examines. The cheap error (ripe called unripe, 23) is a downgrade, not a wasted fruit plus a complaint. No threshold sweep, no cost-weighted metric, no precision–recall trade-off at any operating point exists; the probabilities exist (`predict_proba` is computed for AUC) but are never used for a decision analysis.
- **Metrics:** per-class recall, ripe first — ripe recall 0.9372 (CI [0.908, 0.958]) vs unripe recall 0.9847 (CI [0.967, 0.993]); unripe precision 0.9438 (CI [0.917, 0.962]); a cost-weighted error rate (weight a business decision, not invented here); accuracy *conditional on the hard cases* (none exists); the uncertainty interval, not the point estimate (Wilson [0.946, 0.973] — 2.8 points wide, so the second decimal of "0.9617" is noise).

## 8. Limitations — the ten CANNOT-FIX items (C-1–C-10, Phase 11 §5.4, all disclosed in the corrected report §2/§8/§11)

| # | Item | Disclosure wording |
|---|---|---|
| C-1 | Licence/attribution (D-2) | M-1 placeholder. Paper not submittable until the user rules. |
| C-2 | Independent label validation | "Labels come from folder names with no instrumental ground truth; no firmness, Brix, or colourimeter reading was ever taken, so accuracy is measured against community labels, not against ripeness itself." |
| C-3 | Half-ripe grade | "The task is binary by construction: the half-ripe grade, which is commercially central, was removed from the dataset and no half-ripe image exists in training or test." |
| C-4 | Field / packing-line test | "No test image comes from a field, orchard, packing line, new cultivar, new camera, or new season." |
| C-5 | Cross-source / cross-fruit generalisation | "Cross-source transfer was not tested beyond the size proxy, and no cross-fruit test exists. Training on large (Roboflow) images only drops small-image accuracy to 0.8553, showing transfer fails without target-source training data." |
| C-6 | Published-run re-execution | "The published run (sklearn 1.6.1) cannot be re-executed in the current environment (sklearn 1.9.1); its numbers are verified by internal consistency and cross-file agreement only." |
| C-7 | Starter-notebook verification | "The dataset page's starter notebook could not be independently verified (linked repository not opened); its description in this report is as stated on the dataset page." |
| C-8 | Exact invariant-hash counts | "Invariant-hash conflict counts depend on the hash construction (canonical-min over 4 orientations, Hamming ≤ 6, an approximation of the starter's method); the 55-file residual is the count under that construction." |
| C-9 | Training-side effect of the 55 files | "The test-side bound is measured (excluding the 19 test files gives 0.9608; worst case 0.9367). The training-side effect is measured only by the Phase 12 sensitivity retrain (D-4), reported alongside the headline." |
| C-10 | No CNN comparator | "No deep-learning model was run on this dataset; the claim 'no GPU needed' is a property of the pipeline, not a measured advantage over any CNN." |

**Deferred items (not defects, recorded):** S-2 model-comparison chart (not built — the §7.1 table now places all nine models on the same local split, so the comparison is complete and correctly labelled without a chart); S-9 cosmetic figure fixes (fig04 y-axis label, fig06 std bands — Phase 7+8 said explicitly not to regenerate fig04/fig06 for these alone); N-1 PR curve and N-2 in-notebook calibration curve (not added; post-hoc Brier 0.031 / log-loss 0.141 / ECE 0.0283 disclosed as refit diagnostics only); D-8 small-CNN comparator (deferred; not needed for the recommended venue); local environment pins (only scikit-learn 1.9.1 recorded for the local run; local numpy/pandas/opencv/LightGBM versions not in the audit record).

## 9. What was NOT verified

- Published-run numbers by re-execution (needs sklearn 1.6.1; verified by internal consistency and cross-file agreement only, per Phase 3).
- Xue et al. benchmark scores and the starter notebook's description (quoted from the dataset page via Phases 2/4; the paper itself was not found outside the page; the starter repo was not opened).
- 5-fold grouped CV 0.9538 ± 0.0108 and the calibration diagnostics (Brier 0.031, log-loss 0.141, ECE 0.0283) and McNemar p-values (LightGBM vs XGBoost 0.0352 nominal; vs Random Forest 0.0075) were computed in Phases 5+6/9+10 refits, not re-run in the final notebook; they are carried into the corrected report as audit-refit values, labelled as such.
- The exact invariant-hash counts vs the starter's own construction (Phase 2 approximation caveat stands).
- Feature-extraction timing ("about 0.01 seconds per image") was not re-timed; the final run loaded cached features in 0.1 s.
