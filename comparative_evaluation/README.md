# Comparative evaluation

**Phase 1:** feasibility + sealed-evidence report (no P5/P7 rerun).  
**Confirmatory GPU OI/LVIS:** executed later under `experiments/ab_compare_oi_common/` and `experiments/cross_tier_matched_comparison/` — see [`../experiments/README.md`](../experiments/README.md).

Protected Tier A / FREEZE / P5 / P7 / P8 boundaries were **not** modified in this tree.

## Layout (data only — no extra markdown per subfolder)

| Path | Content |
|------|---------|
| `00_inventory/` | `environment.json`, `artifact_inventory.csv` |
| `01_feasibility_audit/` | `decision.json`, overlap/mapping CSVs |
| `02_common_oi_protocol/` | Protocol CSV/JSON (design; GPU confirmatory was AB_COMPARE) |
| `03_common_oi_results/` | `ab_compare_sealed_snapshot.json` |
| `04_tier_a_lvis_preparation/` | *(protocol prose archived)* |
| `05_tier_a_lvis_results/` | `tier_a_lvis_matched.json` |
| `06_harmonized_lvis_comparison/` | `LVIS_COMPARISON.json` / `.csv` |
| `07_final_report/` | **Primary report** + manifests |
| `logs/` | Phase 1 run log |

## Primary deliverable

[`07_final_report/OSD_Insight_Comparative_Research_Report.md`](07_final_report/OSD_Insight_Comparative_Research_Report.md)

Supporting tables: `RESULTS_SUMMARY.csv`, `CLAIM_EVIDENCE_MATRIX.csv`, `REPRODUCIBILITY_MANIFEST.json`.

## Archived prose

Feasibility audit, protocol write-ups, harmonized LVIS narrative, integrity audit, and subfolder README stubs →  
`archive/github_layout_20261119/comparative_evaluation/`.

Agent prompt that drove Phase 1 → `archive/github_layout_20261119/docs/OSD_Insight_Comparative_Evaluation_Agent_Prompt.md`.