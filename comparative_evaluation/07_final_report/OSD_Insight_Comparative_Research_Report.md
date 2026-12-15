# OSD-Insight — Comparative Research Report

**Date:** 2026-11-19  
**Scope:** Comparative evaluation per `docs/OSD_Insight_Comparative_Evaluation_Agent_Prompt.md`  
**Execution mode:** Phase 1 audit + sealed-evidence synthesis · **no new GPU eval · no P5/P7 reopen · no P8**  
**Env:** conda `ridoy` · project root `/home/sda/Users/temp_user/Ridoy/Other_Projects/DL_project` · git `83bf4fb` (`main`)

---

## 1. Executive summary

OSD-Insight is a **shared-detector** open-set study: torchvision **Faster R-CNN ResNet-50-FPN** (`e1_baseline.pt`, SHA256 `029c7c76…11f9`) with competing **open-set scoring/rejection** rules.

| Finding | Evidence |
|---------|----------|
| Tier A and Tier B share **20 known** classes but **disjoint unknowns** | `category_mapping.csv` |
| Original Tier A vs P5/P7 A-OSE numbers are **not** a controlled head-to-head | Different populations |
| On sealed **matched-recall** comparisons with shared detector, **Energy ≺ E1 ≺ C2_nor** (A-OSE ↓) | FREEZE, P5, P7 |
| **LVIS transfer (P7) completed** — 19 809/19 809 images, audit PASS | `P7_TRANSFER_METRICS_INNER.json` |
| Confirmatory common-OI Tier A vs Tier B benchmark | **BLOCKED** (no untouched test; GPU not authorized) |
| Visibility/occlusion-aware reliability | **Not validated** (historical vis≡1) |

**Headline scientific answer from sealed evidence:** Tier B’s `c2_nor` does **not** improve A-OSE over Energy (or E1) under FREEZE/P5/P7. A new population-matched confirmatory OI benchmark was **not** executed in this pass.

---

## 2. Research question and scope

**Question:** When methods are compared fairly, does Tier B (`c2_nor`) improve open-set detection over Tier A methods / Energy?

**In scope this pass:** inventory, feasibility, sealed-metric synthesis, LVIS documentation comparison, integrity audit, final report.  

**Out of scope this pass:** new downloads, GPU inference, P5/P7 rerun, P8, modifying FREEZE/Tier A locks.

---

## 3. Detector architecture and checkpoint provenance

- Architecture: Faster R-CNN · ResNet-50 · FPN (torchvision).  
- Checkpoint: `checkpoints/e1_baseline.pt` — SHA256 **`029c7c7606b81cf88ce9942aa9960c99a86ed551e9c47193249ceef2f2b111f9`**.  
- Matches FREEZE `code_hashes.e1` and P7 `checkpoint_sha256`.  
- Prototypes ROI: `d755aa23…06c7`. E5 head: `6b4827e6…d6f8f2`.  
- **Implication:** Tier A vs Tier B is a comparison of **scoring/rejection**, not of two detectors.

---

## 4. Tier A protocol and original findings

**Unknowns:** val = Suitcase/Stool/Mug/Briefcase/Wheelchair · test = Bench/Printer/Headphones/Desk/Shelf.  

**N1 metrics** (`results/oi/metrics_tier_a.json`, n=400): known mAP50 **0.5047**, mAP75 **0.3467**, AUROC **0.5721**, FPR95 **0.9333**, OSCR proxy **0.5048**, WI proxy **−0.3025**.

**Correction matched unk-test** (239 imgs, 379 unk GT, recall 0.5251):

| Method | thr | A-OSE ↓ |
|--------|----:|--------:|
| E1 | 0.65 | **86** |
| Energy (corrected) | −7.829 | **87** |
| E4 legacy | 0.70 | 108 |
| E4_sc | 0.65 | 115 |
| E2 | 0.70 | 175 |
| E5 legacy | 0.45 | 195 |

Decision: **Remain Tier A — analysis**; method claim rejected (`TIER_A_CORRECTION_REPORT.md`).

---

## 5. Tier B R2.2.1 protocol and original findings

**FREEZE** (`862d2ac8…09c4`): `c2_nor`, τ_d=0.5, τ_s=0, τ_r=0, τ_e≈−6.879, e1_τ_d=0.55; G4 fail; RPC dropped.  

**FREEZE Stage-B** (recall 0.5517, unk_gt 493): Energy **93** < E1 **165** < C2_nor **190**.

**P5 OI final-test** (2212 imgs, 3260 unk GT, recall ≈0.2798): Energy **301** < E1 **420** < C2_nor **487**.

**P7 LVIS** (19809 imgs, 10115 unk GT, recall ≈0.1523): Energy **781** < E1 **854** < C2_nor **964**.

---

## 6. Why Tier A and Tier B used different unknowns

Tier B protocol (`classes_tier_b.yaml`) **excludes** all Tier A unknowns to avoid contamination of thr selection / final-test by previously examined classes. This is scientifically deliberate — and it makes raw cross-tier A-OSE tables **non-comparable** as head-to-head results.

---

## 7. Why original Tier A / Tier B metrics are not controlled head-to-head

Different unknown categories, different image IDs, different GT counts, and (for historical Tier A locked thr=0.45) different operating-point logic than FREEZE. Rates do not erase category-difficulty or sampling differences.

---

## 8. Common Open Images comparison

**Status:** Confirmatory benchmark **BLOCKED**. Exploratory retrospective **not run**.  

See `02_common_oi_protocol/COMMON_OI_PROTOCOL.md` and `01_feasibility_audit/decision.json`.  
`03_common_oi_results/` is intentionally empty.

---

## 9. LVIS transfer comparison

**P7 completed and audited** (see §5 and `06_harmonized_lvis_comparison/`).  

Controlled **scoring** comparison on identical LVIS population + shared detector + frozen thr: **Energy best A-OSE**.  

New Tier A-only suite (E2/E4/E5) on LVIS: **not executed** (`05_tier_a_lvis_results/` empty). Mapping available with limitations (`dataset/lvis/resolved_categories.json`; door excluded from LVIS unk metrics).

---

## 10. Ablation findings (RPC / c2_nor)

FREEZE Stage-A: `rpc_decision=drop`, `u_sem_choice=margin`, method **`c2_nor`**.  
P6 efficiency (unk_dev, 30 imgs, 5 reps): E1 ≈**41.2** ms/img · Energy ≈**69.8** · c2_nor ≈**70.2** · c2_full ≈**153.1** (RPC dominates full). Selecting `c2_nor` over `c2_full` is consistent with efficiency + FREEZE keep/drop.

---

## 11. Efficiency (P6) — verified

Source: `experiments/phases/p6/P6_EFFICIENCY_METRICS.json` (remeasured; final_test/lvis not accessed). Device historically `cuda:0` RTX A4000.

---

## 12. Failure analysis

- Near unknowns dominate Tier A failures (high semantic overlap).  
- At locked thr=0.45, E2/E4 were inactive (correction R1).  
- P5/P7: identical recall across E1/Energy/C2 ⇒ localization reject-invariant; A-OSE differences are false-known assignments.  
- Residual FN risk on LVIS non-exhaustive labels disclosed in P7.

---

## 13. Limitations and threats to validity

1. No confirmatory common-OI population-matched Tier A vs Tier B run this pass.  
2. Incomplete OI/LVIS annotations.  
3. Proxy metrics (WI/OSCR) in Tier A N1.  
4. Agent sandbox lacked CUDA; did not re-measure efficiency.  
5. Historical path strings still mention `research_tier_b/`; live data under `dataset/`.

---

## 14. Reproducibility

See `REPRODUCIBILITY_MANIFEST.json`, `RESULTS_SUMMARY.csv`, `CLAIM_EVIDENCE_MATRIX.csv`, Phase 1 inventory hashes.  
Commands this pass: read-only inspection + writes **only** under `comparative_evaluation/`.

---

## 15. Conclusions and future work

**Conclusions**

1. Shared-detector open-set ranking is stable: **Energy > E1 > C2_nor** on A-OSE (FREEZE/P5/P7).  
2. Do **not** claim C2_nor superiority or detector improvement from Tier B.  
3. LVIS transfer evaluation **was done** and sealed.  
4. A true Tier A vs Tier B identical-population confirmatory OI study remains **future authorized work** (Option A/B in `archive/github_layout_20261119/docs/AB_COMPARE_OI_COMMON_PLAN.md` (executed as `experiments/ab_compare_oi_common/`)).

**Recommended next step (owner authorization required):** Authorize **AB_COMPARE Option A or B** + GPU inference under `comparative_evaluation/03_common_oi_results/` (or `experiments/ab_compare_oi_common/`), with leakage audit and new thr freeze — still never touching P5/P7/FREEZE/Tier A locks.

---

## Update — cross-tier matched comparison (2026-11-19)

**AB_COMPARE (sealed):** Energy **51** < E1 **73** = C2_nor **73**.

**Tier A, same AB test (retrospective):**
- e1: A-OSE **61** (thr=0.65)
- e2: A-OSE **65** (thr=0.75)
- e4_legacy: A-OSE **67** (thr=0.7)
- e4_sc: A-OSE **75** (thr=0.65)
- e5_legacy: A-OSE **166** (thr=0.45)

**Tier A LVIS (P7 population, new run):**
- e1: A-OSE **672**
- e4_legacy: A-OSE **782**
- e4_sc: A-OSE **803**
- e2: A-OSE **1049**
- e5_legacy: A-OSE **1521**
Sealed Tier B P7: Energy 781 < E1 854 < C2 964.
