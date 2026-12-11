# Gap Analysis — Project 59: Papaya Ripeness Classification

- **Project:** 59 — Papaya Ripeness Classification (Kaggle, `xuetong111/papaya-ripeness-rgb`)
- **Sources:** Phase 4 novelty investigation (§§1–2, §4.2), Phase 11 reviewer simulation, Phase 12 verification log. Full records in `working/59/`.
- **Delivery note (Phase 13):** this document condenses the phase records faithfully. No number has been changed. Phase 4's published-run numbers (0.9597/n=745) are quoted where Phase 4 used them, with the local-run numbers (0.9617/n=758) given alongside per coordinator decision D-1.

## 1. The gap this project fills (dataset scope only)

The dataset (xuetong111, Kaggle, published 27 Oct 2026, ~6 weeks old at audit time) had exactly one published benchmark, quoted on the dataset page, from a paper still under review: Xue et al.'s 29-feature grouped-CV weighted F1 (0.944 whole-image / 0.952 masked / 0.958 mask+depth), plus the page's own leakage warning and its 4-image label-conflict note. No held-out test accuracy, no final trained model, no LightGBM result, and (subject to the starter-notebook and Code-tab qualifications in §4) no cross-class near-duplicate audit was published for this dataset.

Three questions were unanswered before this project, and each now has a measured answer:

### Q1. How far do handcrafted colour/texture features get on these images with a held-out test?
**Answered.** A 59-feature handcrafted colour/texture model with LightGBM gives test accuracy 0.9597 (715/745, Wilson [0.943, 0.972]) on the published run and 0.9617 (729/758, Wilson [0.946, 0.973]) on the verified local run, ripe-class F1 0.9588 / 0.9594, macro-F1 0.9597 / 0.9616, ROC-AUC 0.9909 / 0.9927, grouped CV 0.9575 ± 0.0026 / 0.9411 ± 0.0099. The ablation (Phases 5+6, run in-notebook in Phase 12) now measures *why*: colour-only 0.9485, texture-only 0.7269, channel-stats-only 0.9485, ratios-only 0.8971, no-LBP 0.9617 (Δ0.0), no-histograms 0.9644, no-ratios 0.9512. Colour is the signal; the 4 ratio features are disproportionately valuable; LBP contributes nothing measurable.

### Q2. What are the per-class errors, and where does the model fail?
**Answered.** Confusion matrix [[386, 6], [23, 343]] (local run): 23 ripe→unripe, 6 unripe→ripe. Ripe recall 0.9372 (Wilson [0.908, 0.958]) vs unripe recall 0.9847 (Wilson [0.967, 0.993]) — the intervals do not overlap, so the asymmetry is real, not noise. The errors are colour-boundary cases: missed ripe a\* mean 120.6 vs correct ripe 131.9 and correct unripe 116.3; false-ripe unripe a\* mean 127.7. 27/29 errors sit in singleton dHash groups (independent photos, not burst copies); 0/29 are invariant-suspect files, so the measured label noise explains none of the actual errors. 15/29 errors exceed 0.9 confidence, so a reject option catches at most half.

### Q3. Does the grouped split matter on this dataset — and does the cleaning actually remove the conflicts?
**Answered, with the honest correction.** The grouped split is verified disjoint (0 group overlap, all pairs, both runs) and the headline is measured on it. The leakage story, however, is weaker than the original report claimed: the 0.0078 grouped-vs-random gap is a cross-model, cross-test-set comparison (MLP random 0.9675 vs LightGBM grouped 0.9597), not a leakage measurement. The same-model LightGBM gap is only 0.0024 (0.9641 − 0.9617), indistinguishable from zero (Wilson CIs overlap almost completely), and the clean same-test-set measurement in Phase 12 (final notebook cell 40) gives −0.0053 — the random-split model is *worse* on the same 758 test images. There is no measured leakage inflation on this split. On cleaning: the plain-dHash audit removed 105 direct pairs / 116 files, but the invariant re-check (the page's own method) finds 188 pairs / 149 files, with 55 files still in the cleaned set (19 in test, 2.5% of test labels suspect). All 19 are currently predicted correct (excluding them gives 0.9608, −0.0009; worst case 0.9367), and the Phase 12 sensitivity retrain without the 55 files scores 0.9635 on the remaining 739 test images vs 0.9608 for the original model on the same 739 — headline unchanged at 0.9617.

## 2. What the gap is NOT

- **Not a general papaya-ripeness gap.** Handcrafted colour features + classical ML for papaya ripeness is a decade old (Santos Pereira 2018: 21 colour features + RF, 94.7%; Behera 2021: LBP/HOG/GLCM + KNN/SVM, 100% on their set; Taufiq 2025: LAB+texture + ANN, 97.33%). LightGBM on fruit images is published adjacent work (Marfath et al., fresh/rotten). What is first is the *application to this specific 4,116-image dataset*, where the only published benchmark is Xue et al.'s grouped-CV F1.
- **Not a methods gap.** No new algorithm, loss, optimiser, ensemble, or architecture is proposed. The grouped split and the leakage warning were handed to the project by the dataset page (Xue et al.'s 4.3-point inflation warning; page instruction to use `StratifiedGroupKFold`). The contribution is *implementing and measuring* the prescribed practice on this dataset, with rigour, diagnosis, and an audit — not new method.
- **Not an explainability gap closed.** "Interpretable features" is a design property, not a demonstrated result in the original notebook. Phase 12 adds LightGBM gain importance (top 15 of 59: r_g_ratio 15558.1, a_std 2913.0, bb_std 2681.2, …) and permutation importance (top 10: a_std 0.0529 ± 0.0048, r_g_ratio 0.0512 ± 0.0054, bb_std 0.0462 ± 0.0041, …), which converts the claim from potential to a measured result — but no SHAP was run.
- **Not a generalisation gap closed.** No cross-source test beyond the size proxy, no cross-fruit test, no temporal test, no field/packing-line test. Train-on-large-only drops small-image accuracy to 0.8553 — cross-source transfer fails without target-source training data. The headline generalises to unseen images from the same two sources, nothing more.
- **Not a "beats the benchmark" gap.** Test F1 0.9588 vs Xue et al.'s CV F1 0.958 ± 0.008 — the same region, different protocols. Any sentence claiming to "beat Xue" is statistically and methodologically illiterate; the correct statement is "matches the reference benchmark's best F1 region with RGB alone, without depth, and adds the held-out test evaluation the benchmark lacked".

## 3. Is 0.9597 / 0.9617 a genuine contribution or a weaker result on a small curated set?

**It is a genuine contribution, and the honest answer is that the number itself is unremarkable — the contribution is the benchmark, the audit, and the protocol.**

The arithmetic (Wilson 95% intervals, computed 7 Dec 2026):

| Model / result | Correct / n | Accuracy / F1 | Wilson 95% CI |
|---|---|---|---|
| LightGBM, published test (this project) | 715 / 745 | acc 0.9597, F1 0.9588 | acc [0.943, 0.972] |
| LightGBM, local test (this project) | 729 / 758 | acc 0.9617, F1 0.9594 | acc [0.946, 0.973] |
| Xue et al. mask+depth ensemble (CV weighted F1, same dataset) | — (CV, not a test count) | F1 0.958 ± 0.008 | n/a — different quantity |
| Xue et al. whole-image SVM (CV weighted F1, same dataset) | — | F1 0.944 ± 0.012 | n/a |
| Taufiq 2025 ANN (cross-dataset, test n=75) | 73 / 75 | acc 0.9733 | [0.908, 0.993] — **contains 0.9597** |
| Majority baseline (this project's test set) | 377 / 745 | 0.5060 | [0.470, 0.542] |

- **There is no measurable accuracy difference between this project and Xue et al.'s best number.** Test F1 0.9588 vs CV F1 0.958 ± 0.008 — the same region, different protocols. Any sentence claiming to "beat Xue" is statistically and methodologically illiterate; the correct statement is "matches the reference benchmark's best F1 region with RGB alone, without depth, and adds the held-out test evaluation the benchmark lacked".
- **It is not a "weaker result" either.** The test set (n=745, grouped, held-out) is the largest papaya test set in the Phase 4 table by an order of magnitude (next largest stated test: 75 images, Taufiq 2025; Behera's test-n is unstated). The number's job is to *certify* that the cheap, auditable, depth-free method gives nothing up against the reference benchmark on this task — and it does that job, because the F1s coincide.
- **It is a curated set, and the number must be read as such.** 4,116 images, binary by construction (half-ripe removed), community folder labels with unpublished criteria, 19 test labels suspect under the invariant hash, ripe class mixing two sources. The 0.9597 is accuracy *against those labels on that construction*, and part of the remaining error is label noise, not model error (REPORT §8 says this honestly; Phase 2 suggests it is, if anything, understated).
- **So the genuine contribution is not the number. It is the benchmark + the audit + the cost.** The number certifies the method; the audit (105 pairs, 116 files, plus the invariant residual) and the protocol (grouped held-out test where the literature reports random-split validation) are the durable parts.

## 4. Remaining open gaps (future work, not claims made here)

1. **Verify the starter notebook** via its GitHub repo — closes the §1.2 qualification and firms up the "first full model / first grouped train/val/test" claims.
2. **Check Kaggle's Code tab in a live browser** — closes the "no other notebook on this dataset" claim (web search cannot prove absence).
3. **Same-split head-to-head vs Xue's protocol** — run Xue's 29-feature / 5-classifier protocol and this project's 59-feature LightGBM on the identical grouped split, same metric (test accuracy + weighted F1) — converts "same ballpark" into a measured comparison, and tests whether the extra 30 features buy anything.
4. **SHAP or permutation importance + per-class top features** — permutation importance added in Phase 12; SHAP not run.
5. **Lightweight CNN comparator on the same grouped split** (REPORT Future Plan 6) with training/inference time and model size measured — converts the "no GPU needed" claim from a pipeline property into a measured advantage. Deferred in Phase 12 (coordinator decision D-8); not needed for the recommended venue.
6. **Cross-source / cross-fruit test** — train on Roboflow-only ripe vs web-only ripe; or train papaya → test mango from the same five-fruit collection — the single experiment that would most strengthen the domain and generalisation claims.
7. **Instrumental validation** — firmness/Brix on a subsample, or a field/packing-line test set. Not available; disclosed as a limitation, not promised.
8. **Cost-weighted operating point** — ripe recall vs unripe precision trade-off, computable from the existing probabilities; discussed only, no threshold tuning applied.
9. **Attribution** — the dataset page asks users to cite the original sources (Roboflow Papaya-maturity v15; Fruit Image Dataset, CC0) and states their licences still apply; README/REPORT carry no attribution. Unrelated to novelty, but a publication blocker; needs the same user/coordinator ruling as project 58's CC BY question.
