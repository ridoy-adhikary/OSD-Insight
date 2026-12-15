# OSD-Insight

**Open-Set Detection: Experimental Insight and Analysis**  
*Historical framework name: VSC-OSOD*

[![Status](https://img.shields.io/badge/status-closed%20at%20P7-blue)](docs/FINAL_REPORT.md)
[![Finding](https://img.shields.io/badge/finding-honest%20negative-orange)](docs/FINAL_REPORT.md)
[![Env](https://img.shields.io/badge/conda-ridoy%20only-green)](docs/PROJECT.md)
[![Remote](https://img.shields.io/badge/github-ridoy--adhikary%2FOSD--Insight-black)](https://github.com/ridoy-adhikary/OSD-Insight)

What happens when an object detector sees a category it never learned? **OSD-Insight** tests whether a detector can flag an unfamiliar object as unknown while still recognizing familiar objects.

![Five annotated E1 examples from Open Images. Desk and shelf are near unknowns. Bench, printer and headphones are far unknowns.](docs/assets/open-set-examples.gif)

The examples come from the [qualitative results](#qualitative-examples). Near unknowns resemble familiar classes more closely and caused more confusion in our experiments.

| | |
|--|--|
| **Detector** | torchvision Faster R-CNN · ResNet-50-FPN |
| **Primary data** | Open Images V7 locked subset (20 known / 5 unk-val / 5 unk-test) |
| **Transfer** | LVIS frozen eval (**19,809** images) |
| **Status** | COMPLETE WITH DOCUMENTED LIMITATIONS · P8 not authorized |
| **Post-P7** | AB_COMPARE (OI confirmatory) · cross-tier matched comparison · presentation package |

<p align="center">
  <img src="docs/assets/system_architecture.png" alt="OSD-Insight system architecture" width="860"/>
  <br/>
  <em>Figure 1. System overview — detector, semantic / reliability evidence, and open-set decision path.</em>
</p>

---

## Highlights

- End-to-end experimental pipeline: E1→E5 ablations, Energy baseline, FREEZE, OI final-test, efficiency (P6), LVIS transfer (P7)
- Sealed metrics under controlled thresholds (no silent retuning on transfer)
- **Main finding:** the proposed calibration path (**C2_nor** / E5-style fusion) did **not** outperform the **Energy** baseline on A-OSE — reported with full audit trail
- **AB_COMPARE (Option A, confirmatory):** new shared OI unknown population (**863** images); Energy **51** < E1 **73** ≈ C2_nor **73** — does not replace FREEZE / P5 / P7 seals
- **Cross-tier matched comparison:** Tier A methods on the AB population + LVIS Tier A transfer tables; report at `experiments/cross_tier_matched_comparison/FINAL_COMPARATIVE_REPORT.md`

<p align="center">
  <img src="docs/assets/decision_pipeline.png" alt="Open-set decision pipeline" width="820"/>
  <br/>
  <em>Figure 2. Decision pipeline — scores, thresholds, and known / unknown assignment.</em>
</p>

---

## Results at a glance

**Energy recorded the fewest open-set errors in both evaluations.** A-OSE counts instances where the detector assigns a known label to an unknown object. Compare methods within each dataset because the two evaluations use different populations.

![Open-set errors for Energy, E1 and C2_nor respectively. Open Images recorded 51, 73 and 73. LVIS recorded 781, 854 and 964.](docs/assets/error-comparison.gif)

### Open Images — failure structure

Near-unknowns (high semantic overlap) dominate confusion; far-unknowns are comparatively easier.

<p align="center">
  <img src="docs/assets/near_far.png" alt="Near vs far unknown analysis" width="820"/>
  <br/>
  <em>Figure 3. Near vs far unknown behavior (OI analysis).</em>
</p>

### Energy baseline

<p align="center">
  <img src="docs/assets/energy_baseline.png" alt="Energy baseline bootstrap analysis" width="720"/>
  <br/>
  <em>Figure 4. Energy open-set score analysis (OI).</em>
</p>

### LVIS transfer (P7, sealed)

Same recall **0.152**; lower A-OSE is better:

| Method | A-OSE raw | Unk GT |
|--------|----------:|-------:|
| **Energy** | **781** | 10115 |
| E1 | 854 | 10115 |
| C2_nor | 964 | 10115 |

Source: `experiments/phases/p7/P7_TRANSFER_METRICS_INNER.json` · FREEZE: `experiments/FREEZE.json`

### Open Images — AB_COMPARE (common population, sealed Tier B track)

Confirmatory comparison on a **new** Option A unknown set (disjoint from P5/P7). Lower A-OSE is better:

| Method | A-OSE raw | Evidence |
|--------|----------:|----------|
| **Energy** | **51** | `experiments/ab_compare_oi_common/` |
| E1 | 73 | (shared detector, one-shot test) |
| C2_nor | 73 | Primary claim **C2_nor wins: false** |

Report: `experiments/ab_compare_oi_common/reports/AB_COMPARE_REPORT.md` · Plan (archived): `archive/github_layout_20261119/docs/AB_COMPARE_OI_COMMON_PLAN.md`

### Cross-tier summary (descriptive — different protocols)

| Context | Energy | E1 | C2_nor / fusion methods |
|---------|-------:|---:|-------------------------|
| Tier B OI (AB test) | **51** | 73 | 73 |
| Tier B LVIS (P7) | **781** | 854 | 964 |
| Tier A retrospective (same AB IDs) | — | 61 … E5 166 | see cross-tier report |

Full tables: `experiments/cross_tier_matched_comparison/FINAL_COMPARATIVE_REPORT.md` · Do not mix Tier A `known_thr` with Tier B FREEZE without labeling.

### Qualitative examples

<p align="center">
  <img src="docs/assets/qualitative.png" alt="Qualitative detection panel" width="860"/>
  <br/>
  <em>Figure 5. Qualitative detections on Open Images examples.</em>
</p>

---

## Repository layout

```text
OSD-Insight/
├── README.md · requirements.txt
├── docs/                         PROJECT.md (hub) · FINAL_REPORT.md · assets/
├── src/ · configs/ · dataset/ · reports/ · results/ · checkpoints/ · scripts/ · tools/
├── experiments/                  README.md · FREEZE · phases/ · ab_compare/ · cross_tier/
├── comparative_evaluation/       README.md · data/ · 07_final_report/*.md (one report)
└── archive/                      gitignored — zips, deck, long guides, bundles (local)
```

---

## Quick start

```bash
git clone git@github.com:ridoy-adhikary/OSD-Insight.git
cd OSD-Insight

# shared server — ridoy only
source /home/sda/Anaconda/etc/profile.d/conda.sh
conda activate ridoy
export PYTHONPATH=src:$PYTHONPATH

# or: pip install -r requirements.txt  (into ridoy only)
```

Images and `*.pt` weights are **not** in git (see `.gitignore`). Place local data under `dataset/` as described in [`docs/PROJECT.md`](docs/PROJECT.md).

---

## Documentation

| Doc | Description |
|-----|-------------|
| [`docs/PROJECT.md`](docs/PROJECT.md) | **Collaborator hub** — env, GitHub layout, seals, post-P7 pointers |
| [`docs/FINAL_REPORT.md`](docs/FINAL_REPORT.md) | Architecture investigation and final verdict |
| [`experiments/README.md`](experiments/README.md) | P3a–P7 · AB_COMPARE · cross-tier index |
| [`comparative_evaluation/README.md`](comparative_evaluation/README.md) | Phase 1 tree + link to final report |
| [`comparative_evaluation/07_final_report/OSD_Insight_Comparative_Research_Report.md`](comparative_evaluation/07_final_report/OSD_Insight_Comparative_Research_Report.md) | Comparative research report (markdown) |

Long-form guides (complete project guide, seal one-file, AB plan, agent prompts) live under **`archive/github_layout_20261119/`** on the server (gitignored).

---

## Contributors

| Person | Role |
|--------|------|
| **Rafi** | System & training |
| **Ridoy** | Open-set method & metrics |
| **Fahim** | Transfer, efficiency & delivery |

---

## Novelty boundary

Claim novelty only for **condition-aware evidence calibration** (visual reliability × semantic compatibility).  
Do **not** claim novelty for CA-RPN, prototypes, FPN, or naive fusion alone.

---

## License / data

Code in this repository is for research documentation of OSD-Insight.  
Open Images and LVIS remain under their original licenses. Raw image dumps are not redistributed here.
