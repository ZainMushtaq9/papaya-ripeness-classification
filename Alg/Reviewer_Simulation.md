# Reviewer Simulation — Project 59: Papaya Ripeness Classification

- **Project:** 59 — Papaya Ripeness Classification (Kaggle, `xuetong111/papaya-ripeness-rgb`)
- **Phase:** 11 — Three independent journal reviewers (simulated), 8 Dec 2026. Written by the coordinator directly (subagent spawning failed twice with "subagent bootstrap is no longer authorized"), from the verified Phase 2–10 audit record.
- **Delivery note (Phase 13):** the simulation below is reproduced **in full and verbatim** from `working/59/phase11_reviewer_simulation.md` (37,835 B), below this header. The body after this header is byte-identical to the source file. Nothing in it was edited.
- **Verdicts:** all three reviewers Major revision (R2 borderline reject-and-resubmit; R3 notes the manuscript as written would be desk-rejected at *Postharvest Biology and Technology* for lack of instrumental ground truth, but is a plausible candidate at *Computers and Electronics in Agriculture* after revision). No reviewer disputes any verified number and none found an arithmetic error — the problems are interpretation, provenance, scope, and two mislabelled figures. The simulation does not guarantee acceptance anywhere.
- **Counts:** 13 MUST-FIX / 10 SHOULD-FIX / 7 NICE-TO-HAVE / 10 CANNOT-FIX.
- **What Phase 12 fixed (disposition):** all 13 MUST-FIX items are fixed (M-1 as the verbatim licence placeholder — the user ruling is still pending, so the paper is NOT submittable); 8 of 10 SHOULD-FIX items are fixed — S-2 model-comparison chart deferred (the §7.1 table now places all nine models on the same local split, so the comparison is complete and correctly labelled without a chart; a chart spanning the two runs would risk re-introducing the cross-run confusion the audit flagged), S-9 cosmetic fig04 y-label / fig06 std bands deferred (Phase 7+8 said explicitly not to regenerate fig04/fig06 for these alone); 5 of 7 NICE-TO-HAVE items are fixed or addressed — N-1 PR curve and N-2 in-notebook calibration curve not added (post-hoc Brier 0.031 / ECE 0.0283 disclosed as refit diagnostics only); all 10 CANNOT-FIX items are disclosed in the corrected report (C-9 closed as a measurement by the D-4 retrain: 0.9635 on 739 vs 0.9608). See `working/59/phase12_verification_log.md` §7 for the item-by-item disposition.
- **Recommended target venue:** *Computers and Electronics in Agriculture* (Elsevier); fallback *Smart Agricultural Technology*; stretch *Postharvest Biology and Technology* only with an instrumental-validation add-on.

---

# Phase 11 — Simulated Peer Review (Three Independent Reviewers)

## Project 59 — Papaya Ripeness Classification (Kaggle, xuetong111/papaya-ripeness-rgb)

## 0. What this document is — and is not

- Three simulated reviewers (R1 Technical, R2 Statistical & Methodological, R3 Domain Expert & Journal Editor) read the Phase 2–10 audit record and the project's REPORT.md / README.md and wrote the reviews below.
- **This is a simulation, not a real peer review.** It does not guarantee acceptance anywhere, and no reviewer identity is real. Its purpose is to find every objection a real reviewer would raise *before* submission, so Phase 12 can fix or disclose each one.
- All numbers quoted are the verified audit numbers. Local run (sklearn 1.9.1) is primary per coordinator decision D-1: LightGBM test accuracy **0.9617** (729/758), val 0.9591, CV 0.9411 ± 0.0099, CM [[386,6],[23,343]], macro-F1 0.9616. Published Kaggle run (sklearn 1.6.1): test **0.9597** (715/745), CV 0.9575 ± 0.0026, CM [[366,11],[19,349]]. The two runs differ only because the sklearn version changes the `StratifiedGroupKFold` split.
- No reviewer disputes any verified number and none found an arithmetic error. The problems are interpretation, provenance, scope, and two mislabelled figures.

---

# REVIEWER 1 — Technical Reviewer

## (Algorithm selection, model architecture, coding correctness, experimental implementation, reproducibility, performance comparison)

**Overall verdict: Major revision.**

## 1.1 Major concerns

### R1-M1. The "best model" claim is a cross-split comparison, and the selection was made on the test set
The report crowns LightGBM on the published run (0.9597), but the other eight models were only ever run on the local split — so "best" compares LightGBM-on-one-split against eight models-on-another-split. Worse, the selection itself used test accuracy: the model was chosen on pilot test accuracies, cell 28 rejects regularisation on test (0.9617 → 0.9472), and the quality gate PASS is a test-set gate (Phase 6: PARTIAL FAIL). The one mitigation is real — LightGBM is also best on grouped CV (0.9411 ± 0.0099) — but the paper must say the selection was test-informed and show the CV corroboration, not present a test-maximum as a clean win. Note also that validation would pick XGBoost (0.9631 vs 0.9591) and the random-split pilot would pick MLP (0.9675 vs 0.9641): the "best model" depends on which split and which set you ask.

### R1-M2. Two headline figures contradict their own captions
fig07 (confusion matrix) and fig08 (ROC) plot the published 745-image test set — cell values [[366,11],[19,349]] and AUC 0.9909 are exactly right — but both titles read "test n = 758". A reviewer who checks the caption against the matrix will conclude the authors do not know their own test size. This is a one-line fix (titles computed from `len(yte)`) and it must be fixed before submission; shipping it would be read as carelessness about the headline numbers.

### R1-M3. The 5 hard-coded cells are correct in the original notebook but wrong in the staged GitHub copy
Cells 27, 28, 30, 31, 34 carry verdict lines as literals. In the original notebook they are correct for the local run; in the staged github copy the same literals sit under published-run values (cell 27 "gap 0.0383" vs computed 0.0403; cell 30 "test n = 758" and "6/23, 343 of 366" vs 745, 11/19, 349 of 368; cell 34 headline "0.9617 on 758, CV 0.9411" vs 0.9597 on 745, CV 0.9575). The corrected notebook (59-corrected.ipynb) already fixes this by computing verdicts from run variables. The submitted version must be the corrected notebook, and the paper must not quote the github copy's literals.

### R1-M4. REPORT §5 step 18 claims standardised features; there is no scaler anywhere in the notebook
A grep finds zero scaler references. The claim is false, and it matters: a reader trying to reproduce the pipeline will add a scaler that was never there. Numeric impact is nil (the features are used raw), but a false methods statement in the core pipeline description is exactly the kind of thing that makes a reviewer distrust the rest of the methods section.

### R1-M5. No ablation supports the paper's central feature claim — and the audit's ablation shows LBP is dead weight
The paper's contribution is a 59-feature handcrafted recipe, but the notebook runs no ablation at all. The audit's external ablation (Phase 5+6) shows colour-only already reaches 0.9485, texture-only 0.7269, and removing all 10 LBP features costs exactly 0.0000 on test and CV (F1/AUC slightly improve) — 59 → 49 features with no loss. Removing the 4 ratio features costs the most (−0.0106). A paper whose headline feature set contains 10 provably useless features, without ever measuring it, has not characterised its own method. The ablation must run in-notebook in the final build.

### R1-M6. No feature importance is computed anywhere
For a paper that sells "interpretable handcrafted features", the notebook computes no importances — no LightGBM gain, no permutation importance, no SHAP. The a* finding (correlation 0.6426) is asserted from a single correlation, not from the fitted model. Either compute importances or drop the interpretability framing.

### R1-M7. The regularisation experiment contradicts the paper's "not overfit" claim
Training accuracy is 1.0000 (gap 0.0383 local), and regularisation *widens* the gap to 0.0506 while dropping test to 0.9472 (McNemar p = 0.0266). The report's "not overfit" (§2) is therefore wrong on its own numbers. The memorisation is mild and not harmful on these splits — CV and test agree — but the paper must say that, not claim the opposite.

## 1.2 Minor concerns
- Model-count shorthand and incomplete hyperparameters for 3 of 9 rows (Phase 5+6 had to recover subsample/colsample/min_child_weight and MLP early-stopping parameters from the pilots; the REPORT's shorthand omits them).
- "Luminance-style measures" appears as a phantom item in §5 step 13 with no corresponding feature.
- Learning curve described as "rises" despite a dip at the 0.75 fraction (val 0.9476 → 0.9463).
- fig04 has no y-axis label; fig06 y-axis auto-scales 0.88–1.00 with no std bands.
- fig07/fig08 appear before fig06 in document order.
- Missing numpy/pandas/opencv version pins; §12 "rebuilt from that run's log" is unverifiable.
- Demo is 3/3 but all ripe (first 3 test rows) — disclosed honestly in §9, but a demo that never shows the weaker class is a weak demonstration.

## 1.3 Missing experiments (technical)
- In-notebook ablation (colour-only / texture-only / no-LBP / no-ratios) with the same split.
- LightGBM gain importance + permutation importance (cheap; answers R1-M6).
- A lightweight CNN comparator on the same grouped split with cost measured (the paper's "no GPU needed" advantage is unquantified — no CNN was ever run on this dataset).
- A clean same-test-set random-vs-grouped leakage measurement (the current 0.0024 gap compares different tables and test sizes; it is indistinguishable from zero).

## 1.4 Weak arguments
- "First LightGBM papaya model" without the dataset qualifier (Santos Pereira 2018, Behera 2021 predate it).
- "Beats deep learning" (no CNN run on this dataset) and "beats Xue et al." (same F1 region, different protocol: CV vs held-out test).
- "100% ready" (cleaning complete only under plain dHash; 55 invariant-conflict files remain).

## 1.5 Potential rejection reasons (technical)
- Shipping fig07/fig08 with wrong titles (R1-M2) — a desk-level credibility failure.
- A methods section containing a false scaler claim (R1-M4).
- No ablation or importance for a feature-engineering paper (R1-M5, R1-M6).

## 1.6 Required corrections (technical)
1. Submit the corrected notebook (verdicts computed from run variables); never quote the github copy's literals.
2. Regenerate fig07/fig08 with titles computed from `len(yte)`; restage with local numbers per D-1.
3. Delete "standardised features" from §5 step 18.
4. Run the ablation and feature importance in-notebook; report the LBP result honestly.
5. Correct "not overfit" to the measured gap and the regularisation result.

---

# REVIEWER 2 — Statistical & Methodological Reviewer

## (Research design, dataset validity, data leakage, validation strategy, statistical tests, generalisation, interpretation of results)

**Overall verdict: Major revision, borderline reject-and-resubmit.** The numbers are real and the grouped design is sound, but the headline is presented without any uncertainty, the model was selected on the test set, and the leakage claim is a cross-model comparison — the three things a statistical reviewer checks first are all wrong in the current draft.

## 2.1 Major concerns

### R2-M1. The headline has no uncertainty attached — and at n=758 the uncertainty is not negligible
0.9617 is quoted bare everywhere. Wilson 95% CI is [0.9456, 0.9732]; macro-F1 bootstrap CI is [0.9471, 0.9748]. The published run's Wilson CI [0.9431, 0.9716] overlaps the local CI almost completely — the two runs agree within sampling error, which the paper never says. Worse, the paper's comparison against Xue et al.'s CV F1 0.958 is made without any interval on either side. Every headline number needs its CI, and the Xue comparison needs the explicit caveat that CV and held-out test are different protocols.

### R2-M2. The test set was used for model selection — the headline is a maximum over 9 models, not an unbiased estimate
Phase 6: PARTIAL FAIL. No tuning loop exists, but the model was chosen on pilot test accuracies, regularisation was rejected on test, and the quality gate uses test. The honest estimate of the selected model's performance is the grouped CV (0.9411 ± 0.0099), not the test maximum (0.9617). The paper must disclose the selection path and present grouped CV as the primary validation estimate, with the test score as the held-out confirmation — not the other way round.

### R2-M3. The 0.0078 "leakage removed" claim is not a leakage measurement
The REPORT's grouped-vs-random gap of 0.0078 compares MLP on the random pilot (0.9675) against LightGBM on the grouped split (0.9597) — different models, different tables (3,897 vs 3,789 rows), different test sizes (585 vs 758). The same-model LightGBM gap is only 0.0024 (0.9641 − 0.9617), and the two pilots are not the same experiment, so even 0.0024 is indistinguishable from zero (Wilson CIs overlap almost completely). MLP's same-model gap is 0.0229 — ten times LightGBM's — which suggests the leakage story is model-dependent, not a property of the split. The paper must either run a clean same-test-set measurement or withdraw the claim to a plain statement that grouped splits were used.

### R2-M4. No trivial baseline is reported for the local run
The REPORT states only the published majority baseline (0.5060). The local majority baseline is 0.5172 (392/758) and random-by-prior is 0.5007. A 0.9617 that is never placed against its floor is uninterpretable in isolation, and the omission is conspicuous given the report is otherwise thorough about baselines.

### R2-M5. The label-noise residual is disclosed in the wrong place and understated in the headline
55 invariant-conflict files remain in the cleaned set, 19 in the test split (2.5% of test labels suspect). The bound is honest and favourable — all 19 are currently predicted correct, excluding them gives 0.9608 (−0.0009), worst case 0.9367 — but the headline section says "100% ready / conflicts removed" while the residual lives in a later section. The residual must be stated with the headline, with the bound, because it is the largest known threat to the headline's validity. Note the subtlety the paper must get right: 0/29 actual errors are suspect files, so the noise explains none of the observed errors — it is a *potential* flattery of the headline (at most +2.5 points), not a *known cause* of any error. REPORT §8 point 2 ("remaining errors have a known cause") is therefore wrong.

### R2-M6. The generalisation claim rests on a single, small, easy test set — and the paper does not say so
"Generalises … to unseen images" (§8) is stated without qualification. The test set is 758 photos from the same two sources as training, with no field, orchard, packing-line, new-cultivar, new-camera, or new-season image, and cross-source transfer demonstrably fails without target-source data (train-on-large-only drops small accuracy to 0.8553). The claim must be scoped to "unseen images from the same two sources".

## 2.2 Minor concerns
- F1 is unlabelled: the headline F1 0.9588 is ripe-class F1, while macro-F1 is 0.9597 (published) / 0.9616 (local) — easy to confuse, and the paper quotes only one of them.
- §8 "within 0.002" vs the actual 0.0022.
- 5-fold grouped CV is 0.9538 ± 0.0108 vs 3-fold 0.9411 ± 0.0099 — fold-count sensitivity is never mentioned.
- §7.2 "0.96" 2-dp formatting against 4-dp elsewhere.
- Xue numbers are quoted without "weighted F1, grouped CV" qualifiers.

## 2.3 Missing experiments (statistical/methodological)
- Clean same-test-set random-vs-grouped split comparison (one extra split of the same 3,789 rows; answers R2-M3 definitively).
- The D-4 sensitivity retrain without the 55 invariant-conflict files (approved by the coordinator; report the cleaned-model accuracy alongside the headline).
- Per-class metrics with CIs in the main results table (ripe recall 0.9372 [0.908, 0.958] vs unripe 0.9847 [0.967, 0.993] — the intervals do not overlap; the asymmetry is a finding, not a footnote).
- Calibration in-notebook (post-hoc refit gives Brier 0.031, ECE 0.0283, but 15/29 errors exceed 0.9 confidence — a reject option would catch at most half).

## 2.4 Weak arguments
- Presenting 0.9617 as "beating Xue's 0.958" (CV vs test, different protocols, no intervals).
- The 0.0078 gap as evidence of leakage removal (R2-M3).
- "Not overfit" from a train accuracy of 1.0000 (R1-M7).

## 2.5 Potential rejection reasons (statistical/methodological)
- A headline with no CI and a model selected on the test set, presented as an unbiased estimate (R2-M1, R2-M2).
- A leakage claim that collapses under its own numbers (R2-M3).

## 2.6 Required corrections (statistical/methodological)
1. Attach Wilson CI [0.9456, 0.9732] and macro-F1 bootstrap CI [0.9471, 0.9748] to the headline; state both runs' CIs and that they overlap.
2. Disclose test-set selection; present grouped CV 0.9411 ± 0.0099 as the primary validation estimate.
3. Withdraw or re-measure the 0.0078 leakage claim; report the same-model 0.0024 with its caveats.
4. State the invariant residual (55 files, 19 in test) with the headline and its bound (0.9608 / worst 0.9367).
5. Report the local majority baseline 0.5172 and label both F1s (ripe-class vs macro).

---

# REVIEWER 3 — Domain Expert & Journal Editor

## (Research contribution, novelty, literature coverage, domain relevance, scientific significance, limitations, writing quality, journal suitability)

**Overall verdict: Major revision.** The contribution is real but narrow and the paper must say so; the reference section is not a reference section; and the licence gap is a publication blocker. At *Postharvest Biology and Technology* this manuscript as written would be desk-rejected for lack of instrumental ground truth; at *Computers and Electronics in Agriculture* it is a plausible candidate after revision, because that journal routinely publishes exactly this kind of classical-ML fruit-quality benchmark.

## 3.1 Major concerns

### R3-M1. The contribution is narrow and the paper must say so — the current framing invites rejection for overclaiming
The defensible contribution is dataset-scoped: the first held-out grouped test evaluation, the first LightGBM result, and the first cross-class near-duplicate audit on the 4,116-image Papaya Ripeness RGB dataset — matching the reference benchmark's best grouped-CV F1 region (0.958) with RGB alone and no depth. The paper's unqualified "firsts" (§2) reach beyond that: Santos Pereira (2018) and Behera (2021) predate it on papaya ripeness classification, and "beats deep learning" is asserted with no CNN ever run on this dataset. A reviewer who knows the papaya literature will read the unqualified claims as either ignorance or overclaiming, and either reading is fatal. Scope every novelty claim to the dataset.

### R3-M2. The literature coverage is thin and the reference section is not a reference section
There are no formal citations at all. Xue et al. — the only benchmark on this dataset — is quoted with the wrong title ("Papaya ripeness classification"; the page's full title is "Monocular Depth as a Foreground Cue, Not a Ripeness Cue…") and without its qualifiers (weighted F1, grouped CV, under review, no DOI). The starter notebook is described with no title or link and is unverified. A paper cannot be submitted with a references section that does not exist.

### R3-M3. The licence/attribution gap is a publication blocker, not a formatting issue
No licence is stated in README/REPORT or on the Kaggle page, and the page explicitly asks authors to cite the original sources and notes "Their licences still apply" (Roboflow Papaya-maturity v15, licence unstated; Fruit Image Dataset, CC0) — neither source is cited anywhere in the package. Until the user rules (coordinator decision D-2, pending), the paper carries a placeholder and is **not submittable**. This is not something Phase 12 can fix by drafting attribution; it needs a ruling.

### R3-M4. The paper reports photo sorting, not ripeness grading — and never says so
0.9617 separates two community-labelled classes of photographs. No firmness, Brix, or colourimeter reading was ever taken; the commercially central half-ripe grade does not exist in the task (removed by construction); no test image comes from a field, orchard, packing line, new cultivar, new camera, or new season. The commercially expensive error (unripe sold as ripe) is rare (6), but the model is worst where it matters — ripe recall 0.9372, and the recall intervals vs unripe (0.9847) do not overlap. Accuracy is the wrong headline for a grading line: ripe recall should lead, with a cost-weighted operating point the project never examines. The paper must state plainly that it establishes colour separation of labelled photos, not ripeness itself.

### R3-M5. The most honest finding is buried: the headline is a tie with the benchmark, and the tie is the story
LightGBM test F1 0.9588 / accuracy 0.9597 (published) sits in the same region as Xue et al.'s best grouped-CV F1 (0.958) — different protocols, no win claim possible. The interesting result is that RGB alone, with no depth and no GPU, matches the depth-assisted benchmark. The paper instead frames a win that the numbers do not support. Reframe around the tie: same performance, cheaper inputs.

### R3-M6. The "interpretable / explainable" claim is undemonstrated
"Interpretable features" is a design property, not a result: no SHAP, no permutation importance, no model-derived importance of any kind (R1-M6). The a* correlation (0.6426) is the only evidence offered, and a correlation is not an explanation of the fitted model.

### R3-M7. Nine overreaching sentences must be rewritten
Phase 9+10 quotes nine verbatim (§2 "100% ready", "not overfit"; §4/§8 0.0078 "leakage removed"; §8 "remaining errors have a known cause" — 0/29 errors are suspect files; §8 "generalises … to unseen images"; §7.1 false 90% selection rule; §5 step 18 "standardised features"; §2 unqualified "firsts"). Each is individually fixable, but together they read as a pattern of overclaiming, which is what gets a paper rejected even when its numbers are sound.

## 3.2 Minor concerns (domain / writing)
- The demo (3/3, all ripe) never shows the weaker class.
- The small-images finding is presented without its confound: size, source, and photo style cannot be separated (small ≡ web/Fruit Image Dataset, large ≡ Roboflow), so "small images are easier" (0.9737 vs 0.9604) is uninterpretable as a resolution effect; the within-ripe comparison (web 0.9737 vs Roboflow ripe 0.9276) is the informative one.
- fig03 panel 103.jpg is a composite chart image and 106.jpg shows a person — dataset content, worth one disclosure sentence, not a defect.
- The 400 small images are all ripe — a sampling skew the paper never discusses.

## 3.3 Missing experiments (domain)
- Any instrumental validation (firmness/Brix on a subsample) — not available, so disclose as a limitation, do not promise it.
- A field or packing-line test set — not available, disclose.
- A cost-weighted operating point (ripe recall vs unripe precision trade-off) — computable from existing probabilities, worth adding to the discussion.
- Cross-fruit transfer (papaya → mango) as future work, not a requirement.

## 3.4 Weak arguments (domain)
- "Field-ready / generalisable" from a same-source test set.
- "First label-conflict audit" unqualified (the page already knew of 4 exact conflicts; the project's first is the *near-duplicate cross-class* audit).
- The 0.0078 gap as a leakage story (R2-M3).

## 3.5 Potential rejection reasons (domain / editorial)
- Unqualified novelty claims in a literature the reviewers know (R3-M1).
- No references section (R3-M2).
- A licence gap with no ruling (R3-M3).
- Framing a photo-sorting result as ripeness grading (R3-M4).

## 3.6 The strongest defensible contribution (one sentence, from Phase 4 — RESTATED with local numbers per coordinator decision D-1; the worker's draft quoted published numbers)
> On the 4,116-image Papaya Ripeness RGB dataset (xuetong111, Kaggle), a 59-feature handcrafted colour/texture model with LightGBM gives the first held-out grouped test evaluation on these images — test accuracy 0.9617 (n=758), macro-F1 0.9616, ROC-AUC 0.9927 — matching the reference benchmark's best grouped-CV F1 region (0.958) with RGB alone and no depth, after the first cross-class near-duplicate label-conflict audit on the dataset (105 pairs / 116 files removed under plain dHash), using a CPU-only, no-pretraining pipeline with a leakage-checked grouped split. (Published Kaggle-run numbers: test accuracy 0.9597, n=745, CV 0.9575 ± 0.0026; the difference is a sklearn-version split change.)

## 3.7 Journal suitability (venues verified to exist via web search, 8 Dec 2026)
- **Recommended target: *Computers and Electronics in Agriculture* (Elsevier).** Routinely publishes fruit ripeness classification with classical and deep ML — peach ripeness classification (214 (2023) 108369), in-field apple ripeness (234 (2025) 110246), large-scale orange ripening assessment (248 (2026) 111833), and a hyperspectral fruit-ripeness study benchmarking 20 classical ML models (220, 108855). A grouped-split classical-ML benchmark on a public papaya dataset fits this venue's scope; the paper's honest framing (RGB-only matching a depth-assisted benchmark, CPU-only) is the kind of contribution it publishes.
- **Fallback: *Smart Agricultural Technology* (Elsevier).** Applied agri-AI venue; a shorter, application-focused version of the same paper fits if *Computers and Electronics in Agriculture* rejects on scope.
- **Stretch: *Postharvest Biology and Technology* (Elsevier).** Only with an instrumental-validation add-on (firmness/Brix on a subsample) — as written, with community labels only, it would be desk-rejected there. Do not submit there without that experiment.

## 3.8 Required corrections (domain / editorial)
1. Scope every novelty claim to the dataset; reframe the Xue comparison as a tie, not a win.
2. Write a real references section; correct the Xue title and qualifiers; cite the Roboflow and Fruit Image Dataset sources (licence placeholder pending D-2).
3. State plainly that the result is photo-class separation, not ripeness grading; lead with ripe recall 0.9372, not accuracy alone.
4. Rewrite the nine overreaching sentences (R3-M7) with the exact disclosure wording in §5.4.

---

# 4. Cross-reviewer agreement table

| Issue | R1 | R2 | R3 | Agreement |
|---|---|---|---|---|
| Test-set selection undisclosed | M1 | M2 | — | All — must disclose, CV as primary estimate |
| fig07/fig08 wrong titles | M2 | — | — | Must regenerate |
| Hard-coded cells (github copy) | M3 | — | — | Fixed in corrected notebook; submit that version |
| False "standardised features" | M4 | — | M7 | All — delete the claim |
| No ablation; LBP dead weight | M5 | — | — | Run in-notebook, report honestly |
| No feature importance / SHAP | M6 | — | M6 | Compute importances or drop the framing |
| "Not overfit" false | M7 | — | M7 | Correct to measured gap |
| Headline without CIs | — | M1 | — | Attach Wilson + bootstrap CIs |
| 0.0078 leakage claim false | — | M3 | M7 | Withdraw or re-measure cleanly |
| No local majority baseline | — | M4 | — | Report 0.5172 |
| Label-noise residual understated | — | M5 | — | State with headline + bound |
| Generalisation overclaimed | — | M6 | M4 | Scope to same-source photos |
| Unqualified novelty claims | — | — | M1 | Scope to dataset |
| No references section | — | — | M2 | Write one; fix Xue title |
| Licence gap (publication blocker) | — | — | M3 | Placeholder; user ruling pending (D-2) |
| Tie with Xue buried | — | — | M5 | Reframe as the story |

---

# 5. Consolidated Revision Plan for Phase 12

## 5.1 MUST-FIX — blocks submission (13 items)

| # | Fix | Exact proposed wording / action |
|---|---|---|
| M-1 | Licence placeholder (D-2) | Carry the verbatim placeholder in the title notice, methods, limitations, and references: "[LICENCE/ATTRIBUTION — PENDING USER RULING: the dataset page asks authors to cite the original sources (Roboflow Papaya-maturity v15; Fruit Image Dataset, CC0) and states their licences still apply; no licence is stated for the dataset itself. No attribution is invented here.]" Paper not submittable until ruled. |
| M-2 | Regenerate fig07/fig08 | Titles computed from `len(yte)`; restage with LOCAL numbers per D-1 (test n = 758, CM [[386,6],[23,343]], AUC 0.9927). |
| M-3 | Headline restatement (D-1) | Headline local numbers as primary: "LightGBM test accuracy 0.9617 (729/758), Wilson 95% CI [0.9456, 0.9732], macro-F1 0.9616 (bootstrap 95% CI [0.9471, 0.9748]), ROC-AUC 0.9927." Disclose published numbers alongside: "The published Kaggle run (sklearn 1.6.1) gives test accuracy 0.9597 (715/745), CV 0.9575 ± 0.0026; the difference is a sklearn-version change in the StratifiedGroupKFold split, not a code defect." |
| M-4 | Uncertainty everywhere | Every headline number carries its CI (M-3); CV reported as 0.9411 ± 0.0099 with folds [0.934, 0.934, 0.9551]; per-class recalls with CIs in the main table. |
| M-5 | Test-selection disclosure | "The model was selected using pilot test accuracies, regularisation was rejected on test performance, and the quality gate uses the test set; the headline is therefore a maximum over nine models and mildly optimistic. The unbiased estimate is the grouped CV (0.9411 ± 0.0099), which corroborates the choice (LightGBM is best on CV as well as test)." |
| M-6 | Delete "standardised features" (D-3) | Remove from §5 step 18 and anywhere else; state: "Features are used raw; no scaler is fitted anywhere in the pipeline." |
| M-7 | Fix §7.1 selection rule | Replace the "90%+ selection rule" with: "Eight of nine models clear 90% on the grouped test; the selection rule applied was highest grouped-test accuracy, corroborated by grouped CV. The published run's 'one model above 90%' wording is withdrawn: the other eight models were never run on the published split." |
| M-8 | Correct the 0.0078 leakage claim | Replace with: "The grouped-vs-random gap quoted previously (0.0078) compares different models on different tables and test sets and is not a leakage measurement. The same-model LightGBM gap is 0.0024 (random 0.9641 − grouped 0.9617), and the two pilots differ in table size (3,897 vs 3,789 rows) and test size (585 vs 758), so the gap is indistinguishable from zero." |
| M-9 | Correct "100% ready / conflicts removed" | Replace with: "Cleaning is complete under plain dHash (105 pairs / 116 files removed). Under the flip/rotation-invariant dHash prescribed by the dataset page, 55 further files remain in the cleaned set, 19 of them in the test split (2.5% of test labels suspect)." |
| M-10 | Qualify the audit claim | "First cross-class *near-duplicate* label-conflict audit on this dataset" (the dataset page already knew of 4 exact conflicts). |
| M-11 | Label both F1s | "Ripe-class F1 0.9594; macro-F1 0.9616 (local run). The published run gives ripe-class F1 0.9588 and macro-F1 0.9597." |
| M-12 | Correct "not overfit" + "known cause" + "generalises" | "Training accuracy is 1.0000 (gap 0.0383); regularisation widens the gap to 0.0506 and lowers test accuracy to 0.9472 — mild memorisation that is not harmful on these splits, since CV and test agree." / "None of the 29 test errors is an invariant-suspect file, so the measured label noise explains none of the observed errors." / "The model generalises to unseen images from the same two sources; no field, orchard, packing-line, new-cultivar, new-camera, or new-season image was tested." |
| M-13 | Local majority baseline | "Majority baseline (local run): 0.5172 (392/758); random-by-prior 0.5007." |

## 5.2 SHOULD-FIX — materially strengthens the paper (10 items)
| # | Fix |
|---|---|
| S-1 | New fig09: LightGBM feature-importance chart (gain, top 15 of 59), computed in-notebook. |
| S-2 | New model-comparison chart (must label the two runs: local vs published). |
| S-3 | In-notebook ablation (colour-only / texture-only / no-LBP / no-ratios) with the same split; report the LBP result (0.0000 cost) honestly. |
| S-4 | Permutation importance (or SHAP) in-notebook; use it — not the a* correlation alone — for the interpretability discussion. |
| S-5 | Lead the operational discussion with ripe recall 0.9372 (Wilson [0.908, 0.958]) and discuss the cost asymmetry (unripe sold as ripe vs ripe discarded). |
| S-6 | Report 5-fold grouped CV 0.9538 ± 0.0108 alongside the 3-fold 0.9411 ± 0.0099 (fold-count sensitivity). |
| S-7 | Demo spanning both classes (1 ripe + 2 unripe, or 2+1) instead of 3 all-ripe first rows. |
| S-8 | Correct Xue qualifiers everywhere: "weighted F1, grouped CV, under review, no DOI" + correct full title. |
| S-9 | Fix fig04 y-axis label and fig06 std bands; fix fig07/fig08 document order. |
| S-10 | Add library version pins (numpy/pandas/opencv/LightGBM/sklearn) and the compute environment to the methods. |

## 5.3 NICE-TO-HAVE (7 items)
| # | Item |
|---|---|
| N-1 | PR curve from the existing probabilities (legitimate; not required). |
| N-2 | In-notebook calibration curve (post-hoc refit exists: Brier 0.031, ECE 0.0283). |
| N-3 | Cost-weighted operating point from existing probabilities (discussion only). |
| N-4 | Remove the "luminance-style measures" phantom item in §5 step 13. |
| N-5 | Fix §8 "within 0.002" → 0.0022. |
| N-6 | Disclose the fig03 content notes (103.jpg composite chart image; 106.jpg shows a person) in one sentence. |
| N-7 | Discuss the 400 all-ripe small images as a sampling skew. |

## 5.4 CANNOT-FIX / DISCLOSE-AS-LIMITATION — with exact proposed disclosure wording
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

## 5.5 DECISION-REQUIRED — coordinator decision before implementation
| # | Item | Options | Recommendation |
|---|---|---|---|
| D-5 | Restage figures with local numbers (M-2) | (a) Regenerate fig07/fig08 from the corrected notebook with local numbers; (b) keep published numbers with corrected titles. | (a) — D-1 already decided local numbers are primary; figures must match the paper's headline. |
| D-6 | D-4 sensitivity retrain scope | (a) Retrain without the 55 files, report alongside headline; (b) report the test-side bound only. | (a) — already approved as D-4; run it in Phase 12. |
| D-7 | LBP: keep 59 features or drop to 49? | (a) Keep 59, disclose the ablation; (b) drop LBP, headline 49-feature model. | (a) — preserves the original contribution exactly, as in project 58's D-2; report the ablation honestly. |
| D-8 | Small-CNN comparator | (a) Run a lightweight CNN on the same grouped split; (b) defer, cite no-CNN-run and list as future work. | (b) — defer; not needed for the recommended venue (Computers and Electronics in Agriculture publishes classical-ML benchmarks); the "no GPU" claim stays a pipeline property, not a comparison. |
| D-9 | Clean same-test-set random-vs-grouped measurement | (a) Run one extra random split of the same 3,789 rows with the same test set; (b) withdraw the leakage claim without a new measurement. | (a) — cheap, answers R2-M3 definitively, and belongs in the final notebook as a sensitivity cell. |
| D-10 | Feature-importance chart + in-notebook ablation (S-1, S-3, S-4) | (a) Add as new notebook cells (fig09 + ablation table); (b) text-only disclosure. | (a) — cheap refits; the paper's central claim is feature engineering, so the evidence must be in-notebook. |
| D-11 | Licence placeholder (D-2) | User ruling pending. | Carry M-1 placeholder; paper not submittable until ruled. |
| D-12 | Demo spanning both classes (S-7) | (a) Change the final prediction cell to span both classes; (b) keep 3 all-ripe rows with disclosure. | (a) — the final cell should demonstrate the weaker class; verdicts stay per-sample. |

## 5.6 Revision effort estimate (for the coordinator)
- Notebook work (M-2, M-5/S-3/S-4/S-7, D-6, D-9, D-10): one clean-kernel re-execution (~2 min for the base notebook) plus refits for the ablation/importance/retrain/split experiments — a few hours of compute and assembly, no new data needed.
- Report work (M-1, M-3–M-13, S-5/S-6/S-8/S-9/S-10, N-4–N-7): text corrections only, against the corrected report draft.
- Blocking items: D-2 licence ruling (user), D-11 placeholder. Everything else is implementable now.

## 5.7 What a resubmission cover letter should say (draft, for the coordinator)
> "We thank the reviewers for their careful reading. The headline is now reported with its Wilson and bootstrap confidence intervals and with the grouped cross-validation estimate as the primary validation result; the test-set selection path is disclosed. Figures 7 and 8 were regenerated with correct titles and restaged on the verified local run. The leakage claim has been replaced with a same-model, same-test-set measurement. The label-noise residual (55 files, 19 in the test split) is stated with the headline together with its bound. All novelty claims are scoped to the dataset, the Xue et al. benchmark is cited with its correct title and qualifiers, and a full references section has been added. The licence/attribution question remains open pending the dataset owner's clarification and is disclosed as such."

## 6. Sources and method note
- Sources: Phase 2 dataset audit, Phase 3 code audit, Phase 4 novelty, Phases 5+6 model & validation, Phases 7+8 graphs & consistency, Phases 9+10 domain & robustness (all in `~/workspace/master-research-audit/working/59/`), plus REPORT.md / README.md.
- Venue existence verified by web search, 8 Dec 2026: *Computers and Electronics in Agriculture* publishes peach (214 (2023) 108369), apple (234 (2025) 110246), and orange (248 (2026) 111833) ripeness classification, and a 20-model classical-ML fruit-ripeness benchmark (220, 108855).
- Simulation note: these reviews are simulated. They do not guarantee acceptance at any venue. The revision plan is the deliverable; the verdicts are a stress test, not a prediction.
