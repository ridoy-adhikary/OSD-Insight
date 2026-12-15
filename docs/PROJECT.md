# OSD-Insight — Project guide (unified)

Single reference for GitHub collaborators: setup, layout, seals, and where post-P7 work lives.  
**Architecture verdict:** [`FINAL_REPORT.md`](FINAL_REPORT.md).  

| Topic | One file in repo | Archived long-form (local `archive/`, gitignored) |
|-------|------------------|--------------------------------------------------|
| Scratch→report + slide kit | This file §10 + root `README.md` | `archive/.../docs/COMPLETE_PROJECT_GUIDE.md` |
| Tier A + P5/P7 seal index | §6 below | `archive/.../docs/TIER_A_AND_P5_P7_SEALS.md`, `PRIORITY_SEALS_ONEFILE.md` |
| AB compare plan | [`../experiments/README.md`](../experiments/README.md) | `archive/.../docs/AB_COMPARE_OI_COMMON_PLAN.md` |
| Comparative Phase 1 | [`../comparative_evaluation/README.md`](../comparative_evaluation/README.md) | section markdown under `archive/.../comparative_evaluation/` |
| Agent / prompt artifacts | — | `archive/.../docs/*Prompt*.md` |

**Remote:** `git@github.com:ridoy-adhikary/OSD-Insight.git`  
**Status:** closed at P7 · COMPLETE WITH DOCUMENTED LIMITATIONS · P8 not authorized

---

## 1. Environment (`ridoy` only)

```bash
source /home/sda/Anaconda/etc/profile.d/conda.sh
conda activate ridoy
which python   # .../.conda/envs/ridoy/bin/python
export PYTHONPATH=src:$PYTHONPATH
# or: pip install -r requirements.txt  (into ridoy only)
```

Do not use `base` / `dl` / other shared envs.

---

## 2. GitHub repository layout

```text
OSD-Insight/
├── README.md                      # public landing + key figures
├── · requirements.txt · .gitignore
├── docs/
│   ├── PROJECT.md                 # this file (collaborator hub)
│   ├── FINAL_REPORT.md            # architecture investigation + verdict
│   └── assets/                    # README figures (png)
├── src/                           # models · datasets · evaluation · implementation
├── configs/
├── dataset/                       # OI · ab_compare_oi_common · lvis · meta (images gitignored)
├── experiments/
│   ├── README.md                  # index: P3a–P7 · AB · cross-tier
│   ├── FREEZE.json
│   ├── phases/p3a–p7/
│   ├── ab_compare_oi_common/
│   ├── cross_tier_matched_comparison/
│   └── oi/
├── comparative_evaluation/        # README.md only + data + one final report .md
├── reports/ · results/ · checkpoints/ · scripts/ · tools/
└── archive/                       # gitignored: old guides, exploded presentation tree, logs
```

Extra markdown and duplicated trees live under `archive/github_layout_20261119/` (local only).

**Bulk sync after an earlier upload:** build an incremental ZIP that skips bytes already in `OSD-Insight-github-ready.zip`:

```bash
python scripts/build_github_upload_zip.py
# → archive/github_layout_20261119/root_bundles/OSD-Insight-github-upload-delta-<date>.zip
```

Unzip on top of your existing clone (`OSD-Insight/` prefix). See `GITHUB_UPLOAD_MERGE.md` inside the ZIP. Use `--full` only for a complete refresh.

---

## 3. Problem & pipeline

**Task:** open-set object detection — detect knowns; localize/flag unknowns (not full OWOD / COCO).

**Pipeline:** Faster R-CNN R50-FPN → semantic + reliability signals → condition-aware calibration (E5 / C2_nor) → compare to Energy → FREEZE → OI final-test (P5) → efficiency (P6) → LVIS transfer (P7, 19 809 images).

**Novelty boundary:** claim only condition-aware evidence calibration; not CA-RPN / prototypes / FPN / naive fusion alone. Method bar was **not** met (Energy stronger on A-OSE).

---

## 4. Datasets (locked)

| Role | Path | Notes |
|------|------|--------|
| Primary | `dataset/open_images_v7/` | 20 known / 5 unk-val / 5 unk-test; see `classes.yaml` |
| Extra OI unk | `dataset/open_images_v7_p1/` | used in later phases |
| Transfer | `dataset/lvis/` | P7 eval set **19 809** images (not full dump) |

- No COCO. Do not expand OI class caps without unlock.  
- On disk totals are larger than eval counts (full LVIS train/val downloaded for materialization).

---

## 5. Protocol (R2.2.1, short)

- Stage A (unk-dev) → provisional τ / gates; Stage B (unk-val) → final τ → **FREEZE**  
- Gates G1–G3 passed; **G4 failed** → C2-MLP (P3b) not required  
- `c2_method = c2_nor`; RPC dropped  
- P5 oneshot after FREEZE; P7 frozen transfer, no LVIS recalibration  
- Door excluded from LVIS unk metrics (D2)

Full historical protocol text lives under `archive/` (consolidated markdown).

---

## 6. Sealed results (read these)

| Artifact | Path |
|----------|------|
| FREEZE | `experiments/FREEZE.json` |
| P7 transfer metrics | `experiments/phases/p7/P7_TRANSFER_METRICS_INNER.json` |
| P7 execution summary | `experiments/phases/p7/P7_EXECUTION_SUMMARY.json` |
| P7 reporting seal | `reports/phases/P7_REPORTING_SEAL.json` |
| P5 final-test metrics | `experiments/phases/p5/P5_FINAL_TEST_METRICS.json` |
| P6 efficiency | `experiments/phases/p6/P6_EFFICIENCY_METRICS.json` |
| AB_COMPARE (Option A) | `experiments/ab_compare_oi_common/reports/AB_COMPARE_REPORT.md` |
| Cross-tier comparison | `experiments/cross_tier_matched_comparison/FINAL_COMPARATIVE_REPORT.md` |
| Architecture verdict | `docs/FINAL_REPORT.md` |

**Headline (P7 A-OSE raw, same recall):** Energy **781** < E1 **854** < C2_nor **964**.

**AB_COMPARE confirmatory (common OI test):** Energy **51** < E1 **73** ≈ C2_nor **73** (separate population and `AB_COMPARE_FREEZE.json`; does not replace P5/P7).

---

## 7. Compute (summary)

- GPU: 1× RTX A4000 (`cuda:0`)  
- Documented GPU-hours ≈ **1.9 h** sealed (≈ 2–3 h including earlier OI work)  
- Disk ≈ **25 GB** with images (not in git)

---

## 8. Path migration (old → new)

| Old | New |
|-----|-----|
| `data/` (former dual root) | **`dataset/`** (single root) |
| `dataset/open_images_v7` alias → `data/...` | `dataset/open_images_v7/` |
| `research_tier_b/datasets/lvis_p7/` | `dataset/lvis/` |
| `research_tier_b/FREEZE.json` | `experiments/FREEZE.json` |
| `research_tier_b/experiments/p*` | `experiments/phases/p*` |
| `research_tier_b/implementation/` | `src/implementation/` |
| `outputs/checkpoints/` | `checkpoints/` |
| `ref_paper/` | `papers/` (PDFs gitignored) |

All project datasets live under **`dataset/`** only.

---

## 9. Contributors

| Person | Role | Commits (plan) |
|--------|------|----------------|
| Rafi | System & training | 10 |
| Ridoy | Open-set method & metrics | 10 |
| Fahim | Transfer, efficiency & delivery | 10 |


---

## 10. Collaborator quick map (report + slides)

| Deliverable | Where |
|-------------|--------|
| Sealed OI / LVIS numbers | §6 JSON paths · root `README.md` tables |
| AB confirmatory report | `experiments/ab_compare_oi_common/reports/AB_COMPARE_REPORT.md` |
| Cross-tier tables | `experiments/cross_tier_matched_comparison/FINAL_COMPARATIVE_REPORT.md` |
| Comparative research write-up | `comparative_evaluation/07_final_report/OSD_Insight_Comparative_Research_Report.md` |
| Full project narrative (long) | `archive/github_layout_20261119/docs/COMPLETE_PROJECT_GUIDE.md` |

**Novelty boundary (unchanged):** condition-aware calibration evaluated honestly; Energy strongest on sealed A-OSE; no universal SOTA detector claim.
