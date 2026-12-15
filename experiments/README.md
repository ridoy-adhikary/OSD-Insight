# Experiments (GitHub index)

Sealed phases **P3a–P7** and **`FREEZE.json`** are under `phases/` and repo root — do not reopen for tuning.

## Post-P7 tracks (new writes only here)

| Tree | Status | Primary output |
|------|--------|----------------|
| [`ab_compare_oi_common/`](ab_compare_oi_common/) | **COMPLETE** (Option A) | [`reports/AB_COMPARE_REPORT.md`](ab_compare_oi_common/reports/AB_COMPARE_REPORT.md) |
| [`cross_tier_matched_comparison/`](cross_tier_matched_comparison/) | **COMPLETE** | [`FINAL_COMPARATIVE_REPORT.md`](cross_tier_matched_comparison/FINAL_COMPARATIVE_REPORT.md) |
| [`oi/`](oi/) | Tier A history + audit_corrections (read-only locks) | `results/oi/metrics_tier_a.json` (outside tree) |

## AB_COMPARE (Option A)

- Plan (archived): `archive/github_layout_20261119/docs/AB_COMPARE_OI_COMMON_PLAN.md`
- Population: `dataset/ab_compare_oi_common/` (863 images; new unknown val/test)
- Freeze: `ab_compare_oi_common/thresholds/AB_COMPARE_FREEZE.json` (**not** `experiments/FREEZE.json`)
- Headline (common test, A-OSE raw, lower better): **Energy 51** < E1 **73** ≈ C2_nor **73**; `c2_nor_wins: false`
- Detached run: `scripts/start_detached.sh` · status: `scripts/status.sh`

## Cross-tier matched

- Tier A methods on the AB test IDs + LVIS Tier A transfer metrics
- JSON/CSV under `combined/`, `open_images/`, `lvis/`
- Sealed Tier B references copied for comparison only (P5 AB ref, P7 ref)

## Protected (never overwrite)

`FREEZE.json`, `phases/p5/*`, `phases/p7/*`, `results/oi/tier_a_locked.json`, `oi/audit_corrections/results/*`