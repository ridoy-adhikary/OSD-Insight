# AB_COMPARE_OI_COMMON — Option A Report

- Generated: `2026-11-18T23:44:15.165211+00:00`
- Env: conda `ridoy`
- Detector: `checkpoints/e1_baseline.pt` (read-only)
- Matching: `original_argmax`
- Writes: only under `experiments/ab_compare_oi_common/` + `dataset/ab_compare_oi_common/`
- Seals: FREEZE / P5 / P7 / Tier A **untouched**

## Primary claim

- Question: Does C2_nor strictly lower A-OSE raw vs both E1 and Energy on common_test?
- E1 A-OSE raw: **73**
- Energy A-OSE raw: **51**
- C2_nor A-OSE raw: **73**
- C2_nor wins vs both: **False**

## Ranking (common_test, lower A-OSE better)

| rank | method | a_ose_raw | a_ose/gt | recall | known_mAP50 (known_val@frozen) |
|-----:|--------|----------:|---------:|-------:|-------------------------------:|
| 1 | energy | 51 | 0.1067 | 0.3787 | 0.4994 |
| 2 | e1 | 73 | 0.1527 | 0.3787 | 0.5043 |
| 3 | c2_nor | 73 | 0.1527 | 0.3787 | 0.5043 |
| 4 | e2_usem | 181 | 0.3787 | 0.3787 | 0.5473 |

## Limitations

- Detached overnight run focuses on **E1 / Energy / e2_usem / C2_nor**.
- E4 / E5 full reliability+calib paths not re-run here (`r_pc≡1`).
- Population is new Option A unknowns; do not overwrite sealed P5/P7 numbers.
