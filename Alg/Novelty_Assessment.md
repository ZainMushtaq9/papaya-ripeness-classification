# Novelty Assessment — Project 59: Papaya Ripeness Classification

- **Project:** 59 — Papaya Ripeness Classification (Kaggle, `xuetong111/papaya-ripeness-rgb`)
- **Phase:** 4 — Research gap & novelty investigation, 7–8 Dec 2026, worker e7f18414. Full record: `working/59/phase4_novelty.md`.
- **Ratings:** **Strong** = defensible as a real contribution; **Moderate** = real but narrow/incremental; **Weak** = not demonstrated or not new; **None** = no novelty. Dimensions follow project 58's phase-4 pattern, adapted to this project.
- **Delivery note (Phase 13):** verdicts are reproduced from Phase 4 §§3/5, with Phase 12 updates explicitly flagged. Phase 4's published-run numbers (0.9597/n=745) are quoted where Phase 4 used them, with the local-run numbers (0.9617/n=758) given alongside per coordinator decision D-1. No number has been changed.

## Verdicts A–J

### A. Algorithmic innovation — WEAK

- **What exists:** LightGBM, XGBoost, SVM RBF, Random Forest, MLP, Logistic Regression are all off-the-shelf with standard hyperparameters (LightGBM: 300 trees, lr 0.05, 31 leaves). The papaya literature already contains RF (Santos Pereira 2018), KNN/SVM/Naive Bayes (Behera 2021), ANN (Taufiq 2025) and seven pretrained CNNs (Behera 2021; Garillos-Manliguez 2021).
- **What is missing:** No new algorithm, loss, optimiser, or ensemble scheme. No comparison against a *tuned* classical baseline beyond the nine models tried (no CatBoost, ExtraTrees, stacking — and CatBoost ties LightGBM in the closest adjacent work, Marfath et al.).
- **What is proposed:** LightGBM as the best of nine standard models on this dataset (test 0.9597 vs XGBoost 0.9499, SVM/RF 0.9459, MLP 0.9446, LR 0.8905 on the local run — REPORT §7.1).
- **Why it is different:** It is not, algorithmically. The difference is the *dataset* it is applied to.
- **Evidence:** REPORT §7.1 model table; the winner is decided by ~1 point over XGBoost on the local run.
- **Experiment that demonstrates it:** None beyond the model comparison itself; a genuine algorithmic claim would need an ablation or a new ensemble. **Verdict: no algorithmic novelty. Do not claim any.**

### B. Architectural innovation — NONE

- **What exists:** No architecture is proposed — there is no network, no pipeline architecture beyond extract-features → classify, the standard classical-ML pipeline.
- **What is missing / proposed / different:** Nothing architectural is new. The "pipeline" (feature cache, grouped splits, quality gate) is good practice, not architecture. The depth-fusion architecture that *would* be architectural (RGB+depth) is explicitly future work (REPORT Future Plan 4), not done.
- **Evidence:** Notebook is 36 code cells, 0 markdown, 0 comments, a linear script (Phase 3).
- **Experiment:** N/A. **Verdict: none. Do not claim any.**

### C. Methodological innovation — MODERATE

- **What exists:** Grouped splits are recommended practice and were *prescribed by the dataset page itself* (Xue et al.'s 4.3-point inflation warning; page instruction to use `StratifiedGroupKFold`). Cross-class duplicate auditing by perceptual hash is standard data-cleaning practice; the page already notes 4 exact label-conflict images and recommends excluding them.
- **What is missing (in the literature on this dataset):** Nobody had *implemented* a grouped train/val/test evaluation with a held-out test set on this dataset, measured the random-vs-grouped gap on papaya, or audited cross-class *near-duplicate* (not just exact) conflicts.
- **What is proposed:** Grouped 5-fold split (train 2,281 / val 763 / test 745, zero group overlap, verified Phase 2/3) + 3-fold grouped CV on train only + quality gate (train–test gap 0.0403, CV/test agreement within 0.003) + learning curve + regularisation attempt honestly rejected + resolution-robustness check (small vs large test accuracy) + the cross-class audit (105 direct pairs / 116 files removed).
- **Why it is different:** Not in method — in *rigour applied to this dataset, and in measurement*. The random-vs-grouped comparison as reported has one flaw (Phase 3): the 0.9675 random-split figure is the pilot's best model (MLP), not LightGBM's random-split score, so the 0.0078 "leakage removed" gap is not a same-model comparison and must be labelled as such (the corrected notebook now does).
- **Evidence:** Phase 2 verified the grouped splits are genuinely disjoint; Phase 3 verified every headline number by clean-kernel re-execution (local run) and internal consistency (published run).
- **Experiment that demonstrates it:** The resolution check is a genuine empirical finding (train-on-large-only: small-image accuracy 0.9143 published / 0.8553 local vs 0.9429/0.9737 with small images in training — small images must stay in training). The label-conflict audit is a genuine measurement (116 files removed; Phase 2 shows the plain-dHash version is incomplete under the invariant method — 55 files remain — which itself is a finding, not a failure to disclose, provided the final report states it).
- **Phase 12 update:** the clean same-test-set random-vs-grouped measurement (final notebook cell 40, D-9) now exists: random 0.9565 vs grouped 0.9617 on the same 758 test images, gap −0.0053 — random is worse; no leakage inflation. The 0.0078 figure is withdrawn as a leakage measurement.
- **Verdict: moderate** — a methodological contribution of rigour, diagnosis and measurement on this dataset, not of new method. Downgraded from "strong" because the grouped split and the leakage warning were handed to the project by the dataset page.

### D. Feature-engineering innovation — MODERATE (narrow)

- **What exists:** Every component is standard: RGB/HSV/LAB channel moments, colour ratios, colour histograms, uniform LBP, edge/gradient statistics. Santos Pereira used 21 colour features (2018); Xue used 29 colour/texture/shape features; Taufiq used LAB + GLCM texture; Behera used LBP+HOG+GLCM. No new descriptor is introduced. LAB a\* as the strongest feature is Xue's finding as much as this project's.
- **What is missing:** No published handcrafted-feature set for *this* 4,116-image dataset beyond Xue's 29-feature CV baseline; no published measurement of how far colour+texture alone gets on these images with a held-out test.
- **What is proposed:** A specific 59-feature recipe (18 channel stats + 4 ratios/red-fraction + 24 histogram bins + 10 LBP bins + 3 edge/gradient) with measured class separations (a\* 131.76 vs 116.78; top correlation a_mean 0.6426, red_frac 0.6135) and a cached, exactly reproducible feature table (features recompute diff 0.0, Phase 2).
- **Why it is different:** The *combination, the scale, and the measurement* are new for this dataset; the *ingredients* are not new anywhere. The 59-vs-29 difference from Xue is more features, not different kinds of features — and the extra 30 features buy, on the comparable F1 quantity, nothing measurable (0.9588 test F1 vs Xue's 0.958 CV F1 for mask+depth; 0.944 for Xue's whole-image baseline — but see the protocol caveat: different protocols, so even that comparison is soft).
- **Evidence:** Feature values verified exact (Phase 2, 6-row recompute diff 0.0); nine models land within 0.89–0.96 on the same features, showing the signal is in the features, not the tuner.
- **Experiment that demonstrates it:** The strongest available is the model spread on identical features — but a *feature ablation* (colour-only vs texture-only vs combined; 59 vs Xue's 29) was **not run** in Phase 4, so the marginal value of LBP/histograms over colour moments alone was unmeasured, and the claim "59 features are needed" was unsupported. Only "59 features jointly suffice" was demonstrated.
- **Phase 12 update:** the ablation is now run in-notebook (final notebook cell 39, D-10): colour-only 0.9485, texture-only 0.7269, no-LBP (49) 0.9617 (Δ0.0), no-histograms 0.9644, no-ratios 0.9512. The verdict stands — the recipe is measured, not new — and the ablation shows LBP is removable without loss (the 59-feature pipeline is kept, D-7, with the result reported honestly).
- **Verdict: moderate, narrowly scoped** — "first measured 59-feature recipe with a held-out test on this dataset", not "new features".

### E. Dataset-specific innovation — STRONG (narrowly scoped)

- **What exists:** The dataset (published 27 Oct 2026, ~6 weeks old at audit time) with one quoted benchmark (Xue et al., grouped-CV weighted F1 only) and (per REPORT, unverified — §1.2 of Literature_Review.md) one starter notebook with a CV-only baseline.
- **What is missing:** Any held-out test result; any final trained model; any LightGBM result; any cross-class near-duplicate audit; any per-class, resolution, or learning-curve analysis.
- **What is proposed:** The first held-out grouped test evaluation on this dataset (LightGBM 0.9597, n=745), the first cross-class label-conflict audit (105 pairs / 116 files), the first LightGBM model, the first resolution-robustness and learning-curve analysis — all on the dataset's own images with verified grouped splits.
- **Why it is different:** It is literally the first of its kind on this dataset, on the evidence available. The scope is narrow (one 4,116-image Kaggle dataset, published 27 Oct 2026), but within that scope the claim is verifiable — subject to the two qualifications in §4.1 of Literature_Review.md (starter description unverified; Code-tab check still open).
- **Evidence:** Kaggle page publishes no test accuracy; four search rounds found no other notebook or result on this dataset; the only notebook surfaced is the user's own.
- **Experiment that demonstrates it:** The whole project *is* the experiment: grouped split, held-out test, directly comparable protocol to Xue's (same grouping idea, same seed family) — except that Xue's numbers are CV-F1 and this project's are test accuracy/F1, so the "comparison" is a protocol comparison, not a scoreboard.
- **Verdict: strong — but only at dataset scope.** This is the project's single strongest novelty dimension, and it must be phrased at that scope ("first held-out test evaluation / first LightGBM model / first cross-class label-conflict audit on the xuetong111 Papaya Ripeness RGB dataset"), never as a general claim about papaya ripeness classification.

### F. Domain contribution — WEAK

- **What exists:** A decade of papaya-ripeness work (Santos Pereira 2018 lab RF; Behera 2021; Garillos-Manliguez 2021 six-stage hyperspectral; Taufiq 2025 ANN; plus the 2025–26 CNN papers) and the five-fruit collection this dataset belongs to.
- **What is missing:** A field/orchard-validated papaya grader; a model that handles the intermediate (half-ripe) stage; any test on independently collected papaya photos.
- **What is proposed:** A binary ripe/unripe classifier on web + Roboflow photos.
- **Why it is different — it is not, in domain terms:** The task is *narrower* than the domain's state of the art (binary, half-ripe removed by the dataset's own construction; labels are community folder labels with unpublished criteria, not firmness measurements as in Santos Pereira 2018); there is no cultivar, location, or acquisition metadata, no orchard/field test, and no test on cut fruit vs whole fruit separately (the page notes cut fruit, multi-fruit and watermarked product photos are all mixed in). The binary framing is a property of the *dataset*, not a contribution of the *project*.
- **Evidence:** Page Limitations ("labels are binary; intermediate stages were either merged or removed… labelling criteria are not published"); Phase 2 §8–§9 (source skew, binary-by-construction).
- **Experiment that demonstrates it:** A test on an independently collected papaya set, or a 3-stage evaluation restoring the half-ripe class, would demonstrate it; neither was run.
- **Verdict: weak.** The domain contribution is "a benchmark on this dataset's binary task", not "a papaya ripeness solution".

### G. Explainability — WEAK (potential only, not demonstrated in the original notebook)

- **What exists:** Handcrafted-feature interpretability is a standard argument (Santos Pereira 2018 explicitly chose RF over deep nets so "we could see which features are really providing useful information"; SHAP/permutation importance on tree models is routine).
- **What is missing:** Any explainability analysis *on this dataset* beyond descriptive statistics.
- **What is proposed:** "59 interpretable features" — the claim that handcrafted features are inherently interpretable, plus the top-10 correlation table and the a\* means by class.
- **Why it is different:** It is not demonstrated to be different. Interpretability of *inputs* is not interpretability of *decisions*: the project runs no SHAP values, no permutation importance, no per-class feature analysis, no partial-dependence or decision-path inspection, and no error analysis by feature (e.g. do the 30 test errors share a colour/texture profile?). The correlation table (a_mean 0.6426 etc.) and the a\* means are *descriptive statistics*, not model explanations. LightGBM feature importances (gain/split) are not reported either, although the model computes them.
- **Evidence:** None in the notebook — no explainability cell exists (36 code cells, 0 markdown, 0 comments; no SHAP import — Phase 3 cell sweep).
- **Experiment that demonstrates it:** SHAP summary + per-class top features, or permutation importance with confidence intervals, would demonstrate it. Not run in Phase 4. (Note: this is cheap to add — LightGBM + SHAP on 59 features is minutes of work — and is the single highest-value strengthening experiment after the ablation.)
- **Phase 12 update:** feature importance is now computed in-notebook (final notebook cell 38, D-10): LightGBM gain, top 15 of 59 (r_g_ratio 15558.1, a_std 2913.0, bb_std 2681.2, h_std 846.0, red_frac 763.2, …), and permutation importance, top 10 (a_std 0.0529 ± 0.0048, r_g_ratio 0.0512 ± 0.0054, bb_std 0.0462 ± 0.0041, …). No SHAP was run; permutation importance answers the interpretability point, and the report says so. The verdict remains Weak as a *demonstrated* contribution in the original work; the Phase 12 evidence converts the design property into a measured result for the final build.
- **Verdict: weak.** "Interpretable features" is a defensible *design property* (a 59-number vector is auditable in a way a VGG19 is not), but as a *demonstrated contribution* it was undone work. Phrase as potential, never as a result — in the original work; the final build reports the measured importances.

### H. Validation methodology — MODERATE

- **What exists:** The grouped-split literature and the dataset page's own prescription (Xue et al.; page instruction to use `StratifiedGroupKFold`); the random-split inflation warning (4.3 F1 points on five fruits).
- **What is missing:** Any leakage-checked held-out evaluation of this dataset (Xue is CV-only; the starter is CV-only per REPORT).
- **What is proposed:** Grouped 5-fold split with zero overlap verified (Phase 2/3), 3-fold grouped CV on train only, learning curve, regularisation attempt, quality gate, resolution split, and the honest-ceiling discussion (label noise sets part of the ceiling).
- **Why it is different:** It is the only evaluation of this dataset that can *show* its number is not inflated by near-duplicate leakage — and Phases 2–3 verified the grouping is real, not assumed. Unlike project 58, the internal CV here **is** grouped (3-fold StratifiedGroupKFold on train only), so the §3H weakness in 58 does not apply here.
- **Evidence:** Group overlap 0/0/0 in both runs (Phase 2 §5, Phase 3 §5); CV 0.9575 vs test 0.9597 (published; gap 0.002, honest direction); local CV 0.9411 vs test 0.9617 (gap 0.020, also honest direction).
- **Caveats:** (i) The headline test set still contains 19 invariant-conflict images (Phase 2 §4) — the validation is leakage-clean but not label-clean, and the headline's sensitivity to removing them was unmeasured in Phase 4 (bounded at ~2.5 points). (ii) The random-vs-grouped gap as reported is not same-model (Phase 3). (iii) The demo is 3/3 on three ripe images only (Phase 3) — disclosed, but it proves little.
- **Phase 12 update:** the sensitivity retrain (final notebook cell 41, D-4) now measures the label-noise effect: without the 55 files, test 0.9635 on 739 vs 0.9608 for the original model on the same 739; headline unchanged. The demo now spans both classes (1 unripe + 2 ripe, D-12).
- **Verdict: moderate** — genuinely better validation than anything else published on this dataset, with the label-noise caveat as the identified weakness.

### I. Generalisation / robustness — WEAK

- **What exists:** Transfer tests in the adjacent literature (zero-shot cross-fruit transfer 70–82%; cross-city transfer drops in other fruit work); the five-fruit collection this dataset belongs to (banana, durian, guava, mango, papaya) is the obvious cross-fruit test bed.
- **What is missing:** Any out-of-distribution test for this project.
- **What is proposed:** Nothing beyond the single held-out test set — same sources, same (undated) acquisition period, same sensor mix, same label source. The resolution check (small vs large) is a *within-distribution* robustness check, not generalisation: both subsets come from the same two sources.
- **Why it is different:** It is not. No cross-source test (Roboflow-only vs web-only ripe — the source skew Phase 2 §8 flags), no cross-fruit test (train papaya → test mango from the same collection), no temporal test (no dates exist), no test on the removed half-ripe class, no test on independently collected papaya photos, no noise/robustness test (watermarks are unmeasured confounders).
- **Evidence:** The learning curve still rises at the largest training size (val 0.8807 → 0.9567 published) which shows the model is not data-saturated *within distribution* — a statement about this distribution, not about generalisation. Ripe recall is the weaker side (0.9484 published; 19 ripe missed vs 11 unripe missed).
- **Experiment that demonstrates it:** Train on this dataset → test on the Roboflow Papaya-maturity source's own held-out images (3-class, half-ripe included), or train papaya → test mango from the five-fruit collection, would demonstrate it. None run.
- **Verdict: weak.** Generalisation is untested, and the honest reading of the accuracy is "within-distribution, on this dataset's binary task, against community folder labels".

### J. Practical / applied contribution — MODERATE

- **What exists:** The dataset owner's starter (a demonstration notebook); many papaya CNN demos requiring GPUs and pretrained weights (Behera's VGG19: 1 min 52 s training on GPU-era hardware; Garillos-Manliguez's multimodal nets need hyperspectral hardware).
- **What is proposed:** A CPU-only, no-GPU, no-pretraining classifier: 59 features, a 300-tree LightGBM, feature extraction ~0.01 s/image on CPU (~40 s for the full data), full notebook run ~8 min (published) / ~89 s local with caches (Phase 3).
- **Why it is different:** Against a fine-tuned VGG19/ResNet50 it needs no GPU, no ImageNet weights, no deep-learning framework at inference, and its inputs are auditable numbers. That is a real deployment advantage for low-resource settings (the user's context: CPU-only, no GPU budget). It also matches Xue's best depth-assisted F1 region *without* needing depth maps at inference — no depth sensor, no monocular-depth model.
- **Evidence:** Feature-extraction timing is stated in REPORT (§4: ~0.01 s/image) and the published run took 8m 23s on Kaggle; the local re-execution took 89 s with caches (Phase 3). No inference-time / model-size / training-cost comparison vs a CNN baseline was measured (no CNN was run on this dataset at all), so the advantage is real but unquantified against the deep alternative.
- **Experiment that demonstrates it:** A lightweight CNN comparator on the same grouped split (REPORT Future Plan 6) with training/inference time and model size measured would convert this from an assertion into a result. Not run. (Deferred in Phase 12, D-8.)
- **Verdict: moderate** — a genuine practical advantage, weakened only by the missing CNN comparator and the missing cost measurement. It is also the most *honest* framing for the project: "as accurate as the reference benchmark's best number, at a fraction of the cost and without depth" rather than "more accurate".

## Summary table

| Dimension | Verdict | One-line reason |
|---|---|---|
| A. Algorithmic | Weak | Off-the-shelf LightGBM/XGBoost/SVM/RF; no new algorithm |
| B. Architectural | None | No architecture proposed; standard pipeline; depth fusion is future work |
| C. Methodological | Moderate | First leakage-checked, fully diagnosed held-out evaluation *of this dataset* (grouped split, quality gate, resolution check, cross-class audit) — but the grouped split and leakage warning were prescribed by the dataset page |
| D. Feature engineering | Moderate (narrow) | First *measured* 59-feature recipe with a held-out test on this dataset; ingredients all standard; a\* finding shared with Xue; ablation now run in-notebook (Phase 12) |
| E. Dataset-specific | **Strong (narrow)** | First held-out test evaluation, first LightGBM model, first cross-class near-duplicate audit on this dataset — the project's best claim, at dataset scope only |
| F. Domain | Weak | Binary by construction, half-ripe removed, community labels, no field/orchard/independent test |
| G. Explainability | Weak | "Interpretable features" is a design property, not a demonstrated result (no SHAP/importance in the original notebook; gain + permutation importance added in Phase 12) |
| H. Validation methodology | Moderate | Grouped held-out test + grouped internal CV is genuinely better than anything else on this dataset; headline test still carries 19 invariant-conflict labels (sensitivity now measured, Phase 12) |
| I. Generalisation/robustness | Weak | Untested: no cross-source, cross-fruit, temporal, or independent-data test; resolution check is within-distribution only |
| J. Practical/applied | Moderate | Real CPU-only, no-GPU, no-depth, no-pretraining advantage — but unquantified vs any CNN on this dataset (no comparator run) |

## Are the REPORT's "first …" claims defensible?

REPORT.md (§2, §4) claims: "the first full model built on the RGB images of this dataset", "the first grouped train/val/test evaluation with a held-out test set, the first cross-class label-conflict audit, and the first LightGBM model on these images."

**Mostly yes — at dataset scope, with three qualifications.**

1. **The scope must be the dataset, not the field.** Handcrafted colour features + classical ML for papaya ripeness is a decade old (Santos Pereira 2018: 21 colour features + RF, 94.7%; Behera 2021: LBP/HOG/GLCM + KNN/SVM, 100% on their set; Taufiq 2025: LAB+texture + ANN, 97.33%). LightGBM on fruit images is published adjacent work (Marfath et al.). What is first is the *application to this specific 4,116-image dataset* (xuetong111, published 27 Oct 2026), where the only published benchmark is Xue et al.'s grouped-CV F1. Phrased as "the first held-out test evaluation / first LightGBM model / first cross-class label-conflict audit on the Papaya Ripeness RGB dataset (xuetong111)", the claim is verified by the Kaggle page and by four failed search rounds for any competing result.
2. **"First cross-class label-conflict audit" must be qualified, not absolute.** Xue et al. / the dataset page *already knew* about label conflicts: the page states 4 images appear unchanged in both class folders and recommends excluding them. What this project did first is the *near-duplicate* cross-class audit (105 direct dHash pairs / 116 files, vs 4 exact images) and the *removal* of those files before training. The defensible wording is: *"the first cross-class near-duplicate label-conflict audit on this dataset (105 pairs / 116 files removed, beyond the 4 exact conflicts noted on the dataset page)"*. The unqualified "first label-conflict audit" overstates it. (And Phase 2's invariant re-check shows the audit itself is incomplete — 55 further files remain — so the final report must state the cleaning as plain-dHash, not conflict-free.)
3. **The starter-dependent part is unverified.** "First full model" and "first grouped train/val/test" both depend on the starter being CV-only with no held-out test and no final model. That description comes from REPORT.md alone; Phase 4 could not open the starter to confirm it. If the starter in fact contains a held-out test, "first grouped train/val/test" falls (though "first LightGBM" and "first cross-class audit" would survive, since the starter is RF-based and within-class-grouped per the same description). Verify the starter repo before the final build (open item).

Any broader phrasing — "first papaya ripeness model", "first handcrafted-feature papaya classifier", "first LightGBM papaya model" (without the dataset qualifier), "novel features/algorithm" — is **false** and must not be used.

## Strongest scientifically defensible contribution (one sentence — restated with local numbers per coordinator decision D-1; the Phase 4 draft quoted published numbers)

> **On the 4,116-image Papaya Ripeness RGB dataset (xuetong111, Kaggle), a 59-feature handcrafted colour/texture model with LightGBM gives the first held-out grouped test evaluation on these images — test accuracy 0.9617 (n=758), macro-F1 0.9616, ROC-AUC 0.9927 — matching the reference benchmark's best grouped-CV F1 region (0.958) with RGB alone and no depth, after the first cross-class near-duplicate label-conflict audit on the dataset (105 pairs / 116 files removed under plain dHash), using a CPU-only, no-pretraining pipeline with a leakage-checked grouped split.** (Published Kaggle-run numbers: test accuracy 0.9597, n=745, CV 0.9575 ± 0.0026; the difference is a sklearn-version split change.)

## What the project must NOT claim

- ❌ "100% worldwide novelty" / "first ever" (without the dataset qualifier).
- ❌ "First papaya ripeness model / first handcrafted papaya classifier / first LightGBM papaya model" (all false without "on this dataset"; Santos Pereira 2018 and Behera 2021 predate it by years).
- ❌ "Beats deep learning" (no CNN was run on this dataset; EfficientNetB0's 72.1% and VGG19's 100% are on *other* datasets and prove nothing about this one).
- ❌ "Beats Xue et al." / "beats the reference benchmark" (same F1 region, different metric/protocol; the depth-free parity is the claim, not a win).
- ❌ "First label-conflict audit" unqualified (the page already noted 4 exact conflicts; the project's first is the *near-duplicate cross-class* audit).
- ❌ "Novel features / novel algorithm / novel architecture" (all components standard).
- ❌ "Interpretable / explainable model" as a result (no SHAP/importance analysis was run in the original notebook; gain + permutation importance added in Phase 12).
- ❌ "Generalisable / robust across papaya / field-ready" (no cross-source, cross-fruit, or field test; half-ripe excluded by construction).
- ❌ "Duplicates and label conflicts removed — 100% ready" as a conflict-free claim (55 invariant-conflict files remain, 19 in test — Phase 2 §4; state the cleaning method, plain dHash).
- ❌ The starter notebook's cell count / feature count / CV-only status as verified fact (REPORT-only) until the repo is opened.
- ❌ A DOI, volume, or publication date for Xue et al. (under review; cited only as quoted on the dataset page).
- ❌ "Standardised features" (REPORT §5 step 18 — false; no scaler in the notebook, Phase 3; fixed in the corrected report).

## What would strengthen the claim (for the final build, not Phase 4)

1. **Verify the starter notebook** via its GitHub repo — closes the starter qualification and firms up the "firsts".
2. **Check Kaggle's Code tab in a live browser** — closes the "no other notebook" claim.
3. **Same-split head-to-head vs Xue's protocol** — run Xue's 29-feature / 5-classifier protocol and this project's 59-feature LightGBM on the identical grouped split, same metric (test accuracy + weighted F1) — converts "same ballpark" into a measured comparison, and tests whether the extra 30 features buy anything.
4. **Feature ablation** (colour-only vs texture-only vs combined; 59 vs 29 features) — done in Phases 5+6/12; converts "jointly sufficient" to a measured claim.
5. **SHAP or permutation importance + per-class top features** — permutation importance done in Phase 12; SHAP not run.
6. **Invariant-cleaned retrain** — remove the 55 Phase-2 invariant-conflict files (19 in test) and re-measure; done in Phase 12 (D-4): 0.9635 on 739 vs 0.9608 for the original model on the same 739.
7. **Lightweight CNN comparator on the same grouped split** (REPORT Future Plan 6) with training/inference time and model size measured — converts the "vs deep learning" question *on this dataset* into a result. Deferred (D-8).
8. **Cross-source / cross-fruit test** — train on Roboflow-only ripe vs web-only ripe; or train papaya → test mango from the same five-fruit collection — the single experiment that would most strengthen the domain/generalisation claims.
9. **Attribution** — the dataset page asks users to cite the original sources (Roboflow Papaya-maturity v15; Fruit Image Dataset, CC0) and states their licences still apply; README/REPORT carry no attribution. Unrelated to novelty, but a publication blocker; needs the same user/coordinator ruling as project 58's CC BY question.
