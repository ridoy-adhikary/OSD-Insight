#!/home/sda/Users/temp_user/.conda/envs/ridoy/bin/python
"""Lock Tier A: clean eval at thr=0.45 + analysis write-up (no Tier B claim)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

SRC_SRC_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = SRC_ROOT.parent
PROJECT_ROOT = SRC_ROOT.parent
sys.path.insert(0, str(SRC_ROOT))

from evaluation.fix_e5 import DET_THR, e5_known_conf, eval_unk, known_ap  # noqa: E402
from evaluation.research_pipeline import OUT, _proto_dict, assert_ridoy, load_model, write_json  # noqa: E402
from models.calibration_head import CalibrationHead  # noqa: E402

THR = 0.45  # joint-feasible: keeps known AP; tiny A-OSE change only


def main() -> int:
    assert_ridoy()
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    model, cfg = load_model(device)
    prototypes = _proto_dict(device)

    ckpt_path = PROJECT_ROOT / "experiments" / "oi" / "e5_calibrated" / "calibration_head_fixed.pt"
    head = CalibrationHead(hidden=64).to(device)
    if ckpt_path.exists():
        blob = torch.load(ckpt_path, map_location=device)
        head.load_state_dict(blob["state_dict"])
        print(f"[tierA] loaded {ckpt_path}")
    else:
        raise SystemExit(f"missing {ckpt_path} — run fix_e5 train first")
    head.eval()

    print(f"[tierA] unk-val @ thr={THR}...")
    val_m, n_val = eval_unk(model, prototypes, head, device, "validation", cfg["unknown_val"], 0, THR)
    print(f"[tierA] known AP @ thr={THR}...")
    kap = known_ap(model, prototypes, head, cfg, device, THR, max_images=400)
    print(f"[tierA] unk-test @ thr={THR}...")
    test_m, n_test = eval_unk(model, prototypes, head, device, "test", cfg["unknown_test"], 0, THR)

    # Load S1 near/far baseline for report
    s1 = {}
    s1p = OUT / "s1_e1_eval.json"
    if s1p.exists():
        s1 = json.loads(s1p.read_text())

    result = {
        "decision": "Tier_A_analysis",
        "locked": True,
        "thr": THR,
        "det_thr": DET_THR,
        "known_ap": kap,
        "unk_val": val_m,
        "unk_test": test_m,
        "n_val_images": n_val,
        "n_test_images": n_test,
        "s1_known_mAP50": s1.get("known_mAP50"),
        "s1_unknown_counts": s1.get("unknown_counts"),
        "why_not_tier_b": (
            "Joint thr sweep: thr>=0.50 cuts A-OSE but known mAP drops >5%; "
            "thr=0.45 keeps known AP but A-OSE barely improves vs E1/E2/E4. "
            "Near-unknowns dominate failures (high semantic overlap)."
        ),
        "checkpoint": str(ckpt_path),
    }
    write_json(OUT / "tier_a_locked.json", result)
    write_json(PROJECT_ROOT / "experiments" / "oi" / "e5_calibrated" / "tier_a_locked.json", result)

    e1, e5 = test_m["e1"], test_m["e5"]
    decision_md = f"""# Research decision — LOCKED

## **Tier_A_analysis** (locked)

Method claim (Tier B) is **not** supported with current signals.

### Locked operating point
- `known_thr = {THR}`
- `det_thr = {DET_THR}`
- Checkpoint: `{ckpt_path}`

### Known AP (val, n={kap.get('n', kap.get('n_images', '?'))})
- E1 mAP50: **{kap['e1_mAP50']:.4f}**
- E5@thr mAP50: **{kap['e5_mAP50']:.4f}**
- Drop: **{kap['drop']:.4f}** (≤0.05 required for Tier B)

### Unk-test (n={n_test})
| Method | Recall | A-OSE rate |
|--------|--------|------------|
| E1 | {e1['recall']:.3f} | {e1['a_ose_rate']:.3f} |
| E2 | {test_m['e2']['recall']:.3f} | {test_m['e2']['a_ose_rate']:.3f} |
| E4 | {test_m['e4']['recall']:.3f} | {test_m['e4']['a_ose_rate']:.3f} |
| E5 | {e5['recall']:.3f} | {e5['a_ose_rate']:.3f} |

### Why not Tier B
{result['why_not_tier_b']}

### Primary evidence for analysis paper
- S1 known mAP50 ≈ {s1.get('known_mAP50')}
- Near unknowns drive A-OSE (see S1 unknown_counts / baseline failure report)
- Reliability+semantic calibration hits a **Pareto wall**: suppress A-OSE ↔ destroy known AP

See also: `docs/tier_a_analysis.md`
"""
    (PROJECT_ROOT / "docs" / "research_decision.md").write_text(decision_md, encoding="utf-8")

    analysis = f"""# Tier A analysis notes (VSC-OSOD)

## Claim boundary
Do **not** claim condition-aware calibration as a successful method on this subset.
Valid claim: **failure-mode / calibration analysis** under semantic near/far uncertainty.

## What worked
1. Closed-set Faster R-CNN E1 trains and reaches known mAP50 ≈ **{s1.get('known_mAP50', kap['e1_mAP50']):.3f}**.
2. Unknowns are often **localized but misclassified as known** (A-OSE ≈ localization recall).
3. Near-unknown pairs dominate hard errors (Backpack↔Suitcase, Chair↔Stool, etc.).

## What failed (hypothesis test)
E5 condition-aware calibration (semantic × reliability + MLP gate):
- At thr that preserves known AP (**{THR}**): A-OSE almost unchanged vs E1/E2/E4.
- At thr that zeros A-OSE (≥0.50): known mAP collapses (~0.13–0.53 drop).

So E5 does **not** beat E2 and E4 under the architecture go/no-go rule.

## Interpretation
Near-unknowns are semantically close to known prototypes **and** visually reliable,
so reliability cannot down-weight them the way the 2×2 table hopes for “low semantic + high reliability”.
Need a different unknownness signal (e.g. class-margin / energy / OV contrast) for Tier B retries.

## Artifacts
- `outputs/research/tier_a_locked.json`
- `outputs/research/s1_e1_eval.json`
- `docs/research_decision.md`
- `docs/baseline_failure_report.md`
"""
    (PROJECT_ROOT / "docs" / "tier_a_analysis.md").write_text(analysis, encoding="utf-8")

    # Update failure report with Tier A lock pointer
    (PROJECT_ROOT / "docs" / "baseline_failure_report.md").write_text(
        Path(PROJECT_ROOT / "docs" / "baseline_failure_report.md").read_text(encoding="utf-8").rstrip()
        + "\n\n## Tier A lock\n"
        + f"- Decision locked: **Tier_A_analysis** @ thr={THR}\n"
        + "- See `docs/research_decision.md` and `docs/tier_a_analysis.md`.\n",
        encoding="utf-8",
    )

    gate = PROJECT_ROOT / "docs" / "gates" / "tier_a.ok"
    gate.parent.mkdir(parents=True, exist_ok=True)
    gate.write_text(json.dumps({"locked": True, "decision": "Tier_A_analysis", "thr": THR}, indent=2) + "\n")
    print("[tierA] LOCKED", json.dumps({
        "known": kap,
        "test_e1": e1,
        "test_e5": e5,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
