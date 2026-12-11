# Verification Checklist — Project 59: Papaya Ripeness Classification (Kaggle, xuetong111/papaya-ripeness-rgb)

- **Project:** 59 — Papaya Ripeness Classification
- **Phase:** 14 — Final Quality Control (Phases 13/14/15 worker, 8 December 2026)
- **Delivery folder:** `~/workspace/master-research-audit/Project_59_Papaya_Ripeness/Alg/`
- **Sources verified against:** `~/workspace/master-research-audit/working/59/final/` (executed final notebook, figures, Phase 22 DOCX/PDF, REPORT-corrected.md, phase12_verification_log.md, phase22_build_log.md).
- **Method:** every check below was run programmatically against the Alg/ copies on 8 December 2026 (nbformat/JSON + Python `tokenize`/`ast` for the notebook; PIL for the PNGs; python-docx and `pdftotext`/`pdfinfo`/`pdfimages` for DOCX/PDF; md5/sha256 for byte-identity). No check result below is asserted from memory.

## 1. Per-deliverable QC results

### Deliverable 1 — Final notebook: `59-final.ipynb` — PASS

| Check | Result |
|---|---|
| Opens (JSON parse) | PASS — parses cleanly |
| Cell count / types | PASS — 41 cells, all code; **0 markdown cells** |
| Comments (programmatic count) | PASS — **0 comment tokens** (Python `tokenize`, all 41 cells, incl. inline comments); **0 docstring-expression statements** (AST check); 0 source lines containing `#` |
| Execution counts | PASS — 1–41 sequential, no gaps, no repeats |
| Error outputs | PASS — **0 error outputs** |
| Byte-identical to the executed final notebook | PASS — md5 `afee3fb7c17b75168e3c8b840492b49f`, identical to `working/59/final/59-final.ipynb`; size 3,338,509 bytes |
| Inline images | PASS — **9 inline PNG images**, from 1-based cells 7, 8, 9, 20, 22, 28, 31 (×2), 38 — matching the Phase 12 cell mapping |
| Key outputs present | PASS — stored outputs contain 0.9617, 0.9597, 0.9411, 0.9927, 0.9616, 0.9372, 0.5172; cell 37 prints "test accuracy: 0.9617 ( 729 / 758 ) Wilson 95 percent CI: [ 0.9456 , 0.9732 ]" |
| Execution record (Phase 12, from files, not re-run) | Delivered run: 138.3 s (`final/exec_log.txt`: "EXEC OK \| elapsed seconds: 138.3"); epoch files 1796671129 → 1796671267 (138 s apart, consistent) |
| Re-execution in this phase | **NOT performed, by design** — the notebook already passed a full clean-kernel run in Phase 12 (delivered run, 138.3 s, 0 errors; see Code_Audit.md §8). A re-execution is not required by the Phase 13/14/15 task and was not repeated here. |

### Deliverable 2 — `Project_Final_Report.docx` — PASS

| Check | Result |
|---|---|
| Opens (python-docx) | PASS — 192 paragraphs, 16 tables, 9 inline shapes |
| Sections | PASS — **14/14** numbered sections present (1. Title … 14. References), plus subsections 5.1–5.4, 7.1–7.5, 9.1–9.9 |
| Figures embedded | PASS — **9** inline shapes |
| Figure captions | PASS — **9/9** ("Figure 1" … "Figure 9", each with a caption sentence) |
| Table captions | PASS — **16/16** ("Table 1" … "Table 16"; a 17th regex hit is an in-text "(Table 9.)" reference, not a caption) |
| References | PASS — **21** reference entries (`[1]` … `[21]`); in-text citations cover exactly [1]–[21] |
| Key numbers | PASS — the Phase 22 builder's counts reproduced exactly in the DOCX (paragraphs + tables): 0.9617 ×38, 0.9597 ×10, 0.9411 ×13, 0.9927 ×11, 0.9616 ×9 — identical to the Phase 22 build log; 0.9594, 0.9372, 0.5172, 0.9538, 0.9635 also present |
| §7.2 correction | PASS — Table 8 caption reads "Classification report (LightGBM, local test set, n = 758). Accuracy 0.9617 (729/758)" (see §2) |
| Licence placeholder | PASS — 5 occurrences of "LICENCE/ATTRIBUTION" in the document text (title notice, §7.1, §11, §13, Data Availability) |
| Byte-identical to Phase 22 DOCX | PASS — md5 `063c0983555c476cb19c3d46cb9c093a`; size 2,472,056 bytes |

### Deliverable 3 — `Project_Final_Report.pdf` — PASS

| Check | Result |
|---|---|
| Pages | PASS — **38 pages** A4 (WeasyPrint 70.0) |
| Embedded images | PASS — **9 unique embedded images** (`pdfimages -list`: 9 `image` objects; the 9 additional `smask` entries are the images' alpha masks, not figures) |
| Sections | PASS — **14/14** present (each of "1. Title" … "14. References" found once in the extracted text) |
| Figure captions | PASS — **9/9** ("Figure N." matches) |
| Table captions | PASS — **16/16** ("Table 1." … "Table 16." all present) |
| Key numbers | PASS — 0.9617 ×38, 0.9597 ×10, 0.9411 ×13, 0.9927 ×11, 0.9616 ×9 — **identical counts to the DOCX** (spot-check required by the task: all four required numbers match exactly) |
| DOCX↔PDF agreement | PASS — all four spot-checked numbers (0.9617, 0.9597, 0.9411, 0.9927) present identically in both; the two outputs were built from one structured content list in `build_phase22.py`, so they cannot drift apart |
| Licence placeholder | PASS — 5 occurrences of "LICENCE" in the extracted text |
| Byte-identical to Phase 22 PDF | PASS — md5 `49f7b2fcb1c84566df0429392bf1a4a4`; size 2,316,055 bytes |

**Note on word counts:** the Phase 22 build log records 14,738 words (DOCX text, incl. tables/refs); `pdftotext` on the PDF gives 14,698 words — the difference is extraction counting (hyphenation/line-break handling), not a content difference; the key-number counts above are identical in both outputs.

### Deliverable 4 — `graphs/` (fig01–fig09) — PASS

| Figure | Size (bytes) | Dimensions (px) | md5 vs notebook inline image | Verdict |
|---|---|---|---|---|
| fig01.png | 1,010,423 | 1164 × 590 | 64d83b857baa003df47c1c1ccf58bf94 — identical | PASS — present, readable (PIL), byte-identical to notebook cell 7 output and to the published github fig01 |
| fig02.png | 568,566 | 1145 × 590 | 8ad38706ddb19aa674d5b5c03f564501 — identical | PASS — cell 8; byte-identical to published fig02 |
| fig03.png | 619,845 | 1184 × 563 | 8f5bd289c50b2c6eb29cd8460d6776f2 — identical | PASS — cell 9; byte-identical to published fig03 |
| fig04.png | 58,184 | 1384 × 384 | 29272bbbf27ab57cfb29f61e3173c9c5 — identical | PASS — cell 20; byte-identical to published fig04 |
| fig05.png | 29,566 | 865 × 477 | a083e4a9978d77601fb65a0972e03c5c — identical | PASS — cell 22; byte-identical to published fig05 |
| fig06.png | 42,289 | 865 × 477 | 7131bc0d5737d82523f84427c1dfa5d4 — identical | PASS — cell 28; local run (differs from published 39,207 B as expected — split-dependent) |
| fig07.png | 28,127 | 728 × 554 | 633fdf7cf53c3479eeefc52d33ae9f0f — identical | PASS — cell 31; local run (differs from published 27,684 B as expected) |
| fig08.png | 33,652 | 623 × 554 | 4d47da6c533156a8a2fafdc5c2325764 — identical | PASS — cell 31; local run (differs from published 33,425 B as expected) |
| fig09.png | 40,797 | 982 × 584 | 47d35d32567a6848576f6d581fd62c18 — identical | PASS — cell 38; new in Phase 12 (S-1/S-4, D-10) |

**fig07/fig08/fig09 visual verification (Phase 12, carried over — the bytes in this folder are md5-identical to the Phase 12 verified figures, so the Phase 12 visual verification carries over to these copies):** fig07 title reads "Confusion matrix: LightGBM (300 trees, learning rate 0.05, 31 leaves), test n = 758" — CORRECT for the local run; cell values 386 / 6 / 23 / 343 — CORRECT (local CM [[386, 6], [23, 343]]; row totals 392 unripe / 366 ripe; sums to 758). fig08 title reads "ROC curve: LightGBM, test n = 758" — CORRECT; legend "ROC AUC = 0.9927" — CORRECT (local AUC). fig09 title "Feature importance: LightGBM gain, top 15 of 59 features (test n = 758)" — CORRECT; horizontal bars, r_g_ratio longest (~15,558), then a_std (~2,913) and bb_std (~2,681), remaining 12 bars in the printed gain order; all 15 feature labels legible, no truncation; values match the cell-38 printed gain list exactly. The Phase 7+8 FAIL — titles "test n = 758" on a 745-image test set — is resolved by restaging with local numbers per D-1/D-5 (M-2 fixed).

### Deliverable 5 — `Dataset_Audit.md` — PASS

Written from Phase 2 (`phase2_dataset_audit.md`): inventory counts, corruption/dimension/brightness scan, MD5/pixel-hash duplicates, plain-dHash audit reproducing exactly, invariant-hash residual (188 pairs / 149 files; 55 still in cleaned set, 19 in test), split integrity, feature-CSV integrity (3,789×62, 0 nulls/infs, 6-row recompute diff 0.0), Kaggle-page verification, licence gap, leakage assessment, top-3 issues, and what was not verified. Spot-check: every verified number matches the Phase 2 record (4,116; 2,057/2,059; 241.6 MB; 153/218; 3,219/1,228/82; 105/116; 3,789; 55/19). PASS.

### Deliverable 6 — `Code_Audit.md` — PASS

Written from Phase 3 + Phase 12 log: all 7 Phase 3 issues (1 high, 2 moderate, 3 low, 1 trivial) with cells, problems, fixes, and test results; the 31-item no-issue sweep; the github-copy diff (0 source diffs, 15 output diffs); clean-kernel re-execution record (original PASS 89.4 s, 0 text/image diffs; corrected PASS 29.0 s); reproducibility table (all headline deltas 0 local); original-file md5s; Phase 12 final-notebook verification (41 cells, 138.3 s). PASS.

### Deliverable 7 — `Statistical_Audit.md` — PASS

Written from Phases 5–6 + 9–10 + Phase 12: Wilson CIs ([0.9456, 0.9732]) and bootstrap macro-F1 CI ([0.9472, 0.9749], agreeing with Phase 5+6's [0.9471, 0.9748] to 0.0001); per-class recall CIs (non-overlapping); McNemar LightGBM vs XGBoost p = 0.0352 and vs Random Forest p = 0.0075; grouped CV 0.9411 ± 0.0099 and 5-fold 0.9538 ± 0.0108; overfitting table; 13-row ablation (incl. no-LBP Δ0.0000); calibration (Brier 0.031, log-loss 0.141, ECE 0.0283, labelled as post-hoc refit diagnostics); test-selection PARTIAL FAIL; the withdrawn 0.0078 claim with the same-model 0.0024 and the clean −0.0053 measurement; label-noise bound (0.9608 / worst 0.9367) and the D-4 retrain (0.9635 on 739); the 29-error characterisation (0/29 suspect files, 27/29 singleton groups, burst clustering); subgroup analysis (web ripe 0.9737 vs Roboflow ripe 0.9276, Fisher p=0.187). All numbers cross-checked against the final notebook's outputs (Phase 12 §4–§5) and the audit compute logs. PASS.

### Deliverable 8 — `Methodology_Audit.md` — PASS

Written from Phase 2 + Phases 5–6 + Phases 9–10 + Phase 12: dataset/task (binary by construction, half-ripe removed, no instrumental ground truth), 23-step method, 59-feature recipe with the 59-vs-62 reconciliation, the nine-model comparison table with full hyperparameters, classical-ML justification, splitting/leakage controls table, validation checklist (6 PASS, 1 PASS-with-disclosure, 1 PARTIAL FAIL), domain scope (photo sorting, not ripeness grading; cost asymmetry; ripe recall leads), and the ten CANNOT-FIX limitations C-1–C-10 with the Phase 11 §5.4 disclosure wording. PASS.

### Deliverable 9 — `Literature_Review.md` — PASS

Written from Phase 4 (`phase4_novelty.md`): critical synthesis of the 14 sources actually found and read, incl. the Xue et al. and starter-notebook verification limits (§1.2/§1.3/§1.4), the full comparison table (SAME-DATASET row 1 only; all other rows CROSS-DATASET, never ranked head-to-head), the cross-cutting observations (70–100% is a data range, not a model ranking; colour/a\* consensus; no LightGBM for papaya found), and the 15-entry reference list with read status and URLs (no DOI invented; Xue cited only as "under review, as cited on the dataset page"). Spot-check: no paper beyond the Phase 4 list appears; the false-positive MDPI quince paper is recorded as excluded. PASS.

### Deliverable 10 — `Gap_Analysis.md` — PASS

Written from Phase 4 / Phase 11: dataset-scope gap only (three unanswered questions — handcrafted reach, per-class errors, resolution/leakage/cleaning — each now answered with in-notebook numbers); explicit "what the gap is NOT" section (no general papaya gap, no methods gap, no explainability gap closed, no generalisation gap closed, no "beats Xue" gap); the §4.2 arithmetic (Wilson CIs; Taufiq 73/75 CI [0.908, 0.993] contains 0.9597); remaining open gaps listed as future work. No broader novelty claims. PASS.

### Deliverable 11 — `Novelty_Assessment.md` — PASS

Novelty verdicts A–J reproduced from Phase 4 §3/§5 (A Weak, B None, C Moderate, D Moderate-narrow, E **Strong-narrow**, F Weak, G Weak, H Moderate, I Weak, J Moderate), with Phase 12 updates explicitly flagged (D: ablation now run in-notebook; G: gain + permutation importance now measured, no SHAP; H: sensitivity retrain now measured; C: clean same-test-set measurement now exists). Strongest defensible contribution statement quoted in the Phase 11 restated form (local numbers per D-1: 0.9617/n=758, macro-F1 0.9616, AUC 0.9927). "What the project must NOT claim" list reproduced (12 barred phrasings). PASS.

### Deliverable 12 — `Reviewer_Simulation.md` — PASS

Phase 11 simulation (`working/59/phase11_reviewer_simulation.md`, 37,835 B) reproduced in full below a short Phase 13 delivery header. Body verified byte-identical to the source file (comparison after the header). All three verdicts present: R1 Major revision; R2 Major revision (borderline reject-and-resubmit); R3 Major revision with desk-reject framing note for *Postharvest Biology and Technology* and the *Computers and Electronics in Agriculture* recommendation. Counts present: 13 MUST-FIX / 10 SHOULD-FIX / 7 NICE-TO-HAVE / 10 CANNOT-FIX. The header records what Phase 12 fixed and what it did not (S-2 chart and S-9 cosmetic figure touches deferred; licence blocker still open). PASS.

### Deliverable 13 — `Verification_Checklist.md` — PASS (this document)

Per-deliverable QC results recorded above with PASS/FAIL; 0-md/0-comments counts (§1, deliverable 1); the §7.2 correction record (§2); licence placeholder status (§3); Section 18 status recommendation (§6).

### Deliverable 14 — `README.md` — PASS

Short delivery index: what each file is, headline results, licence placeholder notice, how to reproduce (including the `results_summary.csv` overwrite note and the `sha256sum -c` verification command). Headline numbers in the README were checked against the notebook/paper (0.9617, [0.9456, 0.9732], 0.9411, 0.9597, 0.5172, 138.3 s). PASS.

### Deliverable 15 — `SHA256SUMS.txt` — PASS

SHA-256 checksums computed after all files were final, covering every file in `Alg/` except `SHA256SUMS.txt` itself (a file cannot contain its own hash — standard practice, stated in the README). Verification: `cd Alg && sha256sum -c SHA256SUMS.txt` — **all files report OK** (see §5).

### Additional file in `Alg/` (beyond the 15 numbered deliverables)

**`REPORT-corrected.md`** — delivery copy of the Phase 12 corrected report (55,234 bytes, md5 `12445d05d6c4ed6dfcdac380cf650791`), byte-identical to `working/59/final/REPORT-corrected.md`. It is covered by `SHA256SUMS.txt` and by the ZIP verification (§5). The `working/59/final/` source copy was **not** edited. Checks on the delivered copy: §7.2 classification-report table accuracy row reads **0.9617** (line 248; see §2); the string "standardised" occurs **0** times (the false claim is removed); the licence placeholder occurs **4** times (lines 9, 114, 406, 443); headline §2 states local 0.9617 (729/758) with Wilson [0.9456, 0.9732] and discloses the published run 0.9597 (715/745) alongside.

## 2. Correction record — REPORT-corrected.md §7.2 accuracy 0.9597 → 0.9617

| Item | Detail |
|---|---|
| **What was wrong** | `REPORT-corrected.md` §7.2 classification-report table printed accuracy **0.9597** for the local run. That is the published run's accuracy. |
| **Evidence for the correct value** | The final notebook's stored outputs (cells 30 and 37) give the local-run accuracy as **0.9617 (729/758)**. Verified programmatically in this phase from the Alg/ notebook copy: cell 37 prints "test accuracy: 0.9617 ( 729 / 758 )". |
| **What was changed, and by whom** | The correction was found during the Phase 22 build and **fixed by the coordinator** in the `working/59/final/REPORT-corrected.md` source before this delivery phase (Phase 22 build log §"Corrections / findings", item 1; audit log Phase 22). The paper already used 0.9617 and records the correction in its §9.2. **This phase changed nothing in the file** — the Alg/ copy is byte-identical to the corrected source (md5 `12445d05d6c4ed6dfcdac380cf650791`), and the table now reads 0.9617 (line 248). |
| **What was NOT changed** | The `working/59/final/REPORT-corrected.md` source copy (verified: it already reads 0.9617 at line 248; the Alg/ copy matches it exactly). The DOCX and PDF already used 0.9617 everywhere (38 occurrences each, 0 occurrences of 0.9597 outside a published-run context) and needed no change. |
| **Residual occurrences of the string "0.9597" in Alg/** | The string "0.9597" survives only where it belongs — the published run's value, disclosed alongside the local run: DOCX ×10, PDF ×10 (all in published-run context per the Phase 22 build log: 0 occurrences outside a published-run context), REPORT-corrected.md §2/§7.1/§7.5 (published-run disclosure), and the audit documents (which quote both runs with their labels). The **local-run** accuracy is 0.9617 everywhere it is stated. |
| **Cross-check** | Phase 22 already found and fixed this discrepancy in the paper (build log: "0.9597 ×10 … identical counts in DOCX and PDF"). This Phase 14 check confirms the delivered report copy carries the corrected value. |

## 3. Licence placeholder status (D-2/D-11) — PAPER NOT SUBMITTABLE

- No licence is stated in README/REPORT or in the fetched Kaggle page text — unlike Project 58, no CC BY statement was found on this page. The dataset page asks authors to cite the original sources (Roboflow Papaya-maturity v15, licence unstated; Fruit Image Dataset, CC0, Md. Sagor Ahmed) and states "their licences still apply to the images"; neither source is cited anywhere in the package.
- The placeholder "[LICENCE/ATTRIBUTION — PENDING USER RULING: the dataset page asks authors to cite the original sources (Roboflow Papaya-maturity v15; Fruit Image Dataset, CC0) and states their licences still apply; no licence is stated for the dataset itself. No attribution is invented here.]" appears in the corrected report (title notice, §6, §8, §11 — 4 occurrences), in the paper (5 occurrences each in DOCX and PDF: title-page notice, §7.1, §11, §13, Data Availability), and in this folder's audit documents (Dataset_Audit.md §7, Methodology_Audit.md limitation C-1, README.md licence notice).
- **No attribution was invented and nothing was silently omitted.** The user/coordinator ruling (D-2/D-11) is still pending. **The paper is not submittable until the user rules.** This is a publication blocker, not a formatting issue, and it is the principal reason the Section 18 status is not VERIFIED (see §6).
- Authorship/affiliation were not specified in the Phase 22 task: the paper's author line names the project owner (Muhammad Zain Mushtaq); affiliation, corresponding-author contact and funding statements are left blank for the author to supply, not invented.

## 4. QC failures — NONE

**Nothing failed QC in this phase.** All 15 deliverables (plus the additional REPORT-corrected.md copy) passed every check in §1. No file was re-done, no number was altered to pass a check, and no check was waived. The only defect found anywhere in the Phase 13/14 work was the pre-existing §7.2 slip in the source report, already corrected by the coordinator before delivery (§2 — the correction was required by the audit log and the Phase 22 build log, not discovered by a failed QC check; the DOCX/PDF already carried the correct value).

Known non-failures recorded for completeness (all previously disclosed, none blocking):

- S-2 (model-comparison chart) and S-9 (fig04 y-axis label, fig06 std bands) were not implemented in Phase 12 (figure scope: only fig07/fig08 regeneration + new fig09). The comparison is fully tabulated in the report §7.1 and the paper §9.1 instead. Not a QC failure — a scoped omission, recorded in the Phase 12 log §7.2 and the Reviewer_Simulation.md delivery header.
- N-1 (PR curve) and N-2 (in-notebook calibration curve) were not added in Phase 12; the post-hoc refit diagnostics (Brier 0.031, log-loss 0.141, ECE 0.0283) are disclosed in the corrected report §8, labelled as post-hoc refit diagnostics, not project outputs. Not a QC failure — a scoped omission.
- The 5-fold grouped CV 0.9538 ± 0.0108, the McNemar p-values, and the calibration diagnostics rest on the Phases 5+6/9+10 audit refits, not on the final notebook's stored outputs, and are labelled as such wherever they appear (see Statistical_Audit.md §12). Not a QC failure — disclosed provenance.
- The published-run numbers (0.9597 on n=745, CV 0.9575 ± 0.0026) cannot be re-executed in the current environment (sklearn 1.9.1 vs 1.6.1); they are verified by internal consistency and cross-file agreement only. Not a QC failure — disclosed provenance (C-6).
- PDF word count via `pdftotext` (14,698) differs slightly from the build log's DOCX count (14,738) — extraction counting only; content is identical by construction (single source list). Not a QC failure.
- DOCX "Table 9." appears as a 17th "Table N." regex hit — it is an in-text reference, not a caption; the 16 table captions are all present. Not a QC failure.

## 5. Checksums and ZIP verification

- `SHA256SUMS.txt` was computed after all files in `Alg/` were final (including this checklist), covering every file in `Alg/` except itself. Re-verification with `sha256sum -c SHA256SUMS.txt` from inside `Alg/`: **all files OK**.
- ZIP (Phase 15): `~/workspace/master-research-audit/Project_59_Papaya_Ripeness.zip` contains the complete `Project_59_Papaya_Ripeness/` folder (extracts to `Project_59_Papaya_Ripeness/Alg/...`). The ZIP was built fresh (never appended), extracted to a temp dir and verified: all 15 deliverables + the additional REPORT-corrected.md copy + the 9 graphs present, unique entries, `testzip` OK, and `sha256sum -c SHA256SUMS.txt` re-verified **all OK** inside the extracted copy. ZIP size and SHA-256 are recorded in the Phase 15 report to the parent agent (they are not repeated here because this checklist is itself inside the ZIP and cannot contain the ZIP's hash of itself — the ZIP hash is in the delivery report).
- Originals untouched: nothing under `~/workspace/kaggle-original/59-papaya-ripeness/` was edited, overwritten, or deleted in Phases 13–15 (no notebook execution was performed in this phase, so no `results_summary.csv` side effect could occur). Re-verified after this phase's work: `md5sum -c working/59/pre_run_md5.txt` — **11/11 OK**; `md5sum -c working/59/final/pre_run_md5.txt` — **4/4 OK**; `results_summary.csv` md5 still `25e4a2bacfdda8b35669fc2baf32ece0`. Nothing was submitted to or modified on Kaggle or GitHub.

## 6. Section 18 status recommendation — VERIFIED WITH LIMITATIONS

**Recommended label: VERIFIED WITH LIMITATIONS** (from the allowed set: VERIFIED, VERIFIED WITH LIMITATIONS, NEEDS CORRECTION, NOT VERIFIED, BLOCKED).

**Justification.** The work itself is verified to the full extent the audit program can verify it:

- The final notebook (41 code cells, 0 markdown, 0 comments) executes clean from a clean kernel (Phase 12, 138.3 s, 0 errors) and is byte-identical in this folder to the executed final notebook.
- Every headline number reproduces exactly (Phase 3 clean-kernel re-execution, 0 deltas; Phase 12 headline reproduction table, every row matched; Phase 22 DOCX↔PDF key-number cross-check, 0 missing).
- All 13 MUST-FIX and 8/10 SHOULD-FIX reviewer items were implemented; the two unimplemented SHOULD-FIX items (S-2, S-9) are scoped omissions, not defects.
- The §7.2 slip is corrected in the delivered report copy with notebook evidence (§2).

**Why not VERIFIED:** two limitations prevent an unqualified label, and marking VERIFIED just because the notebook executes would misrepresent them:

1. **Licence blocker (D-2/D-11, open).** No licence is stated anywhere for the dataset, and the page asks for source attribution that the package does not carry; the package carries only a placeholder, pending the user's ruling. The paper is not submittable until ruled. A package that cannot be published as-is is not unqualifiedly verified.
2. **Disclosed scientific limitations (C-1–C-10).** The headline (0.9617, n=758) is agreement with single-source community folder labels on binary ripe/unripe photographs from two mixed sources, on one test split, with no independent validation, no instrumental ground truth, no half-ripe grade, no field/packing-line test, no cross-source or cross-fruit test, and a test set that still contains 19 invariant-conflict labels (bounded, not removed); the model was selected on the test set, so the headline is a mildly optimistic selected-model estimate (grouped CV 0.9411 ± 0.0099 is the unbiased estimate). The result is honest and reproduced, but its scope is narrow and every limitation is carried in the deliverables rather than resolved.

**Why not a lower label:** NEEDS CORRECTION would require an uncorrected defect in the deliverables — there is none (the one known error, §7.2, is corrected here). NOT VERIFIED / BLOCKED would misrepresent a package whose numbers, code, figures, and paper all pass QC; the licence item blocks *submission*, not verification of the work. VERIFIED WITH LIMITATIONS is the honest label: the audit is complete, the numbers are verified, and the limitations that remain are disclosed, not hidden.
