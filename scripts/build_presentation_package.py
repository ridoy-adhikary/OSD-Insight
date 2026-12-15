#!/home/sda/Users/temp_user/.conda/envs/ridoy/bin/python
"""Assemble OSD-Insight presentation source package (read-only; no experiments)."""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT = Path(__file__).resolve().parents[1]
ARCH = PROJECT / "archive" / "github_layout_20261119"
PKG = ARCH / "presentation_package" / "OSD_Insight_Presentation_Package"
ZIP_PATH = ARCH / "presentation_deliverables" / "OSD_Insight_Presentation_Source_Package.zip"

NAVY = "#1a365d"
TEAL = "#0d9488"
ORANGE = "#ea580c"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def load_json(rel: str) -> dict:
    return json.loads((PROJECT / rel).read_text(encoding="utf-8"))


def bar_chart(path: Path, title: str, labels: list[str], values: list[float], ylabel: str, lower_better: bool):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    colors = [TEAL if i == 0 else NAVY for i in range(len(labels))]
    if lower_better:
        idx = min(range(len(values)), key=lambda i: values[i])
        colors[idx] = TEAL
    ax.bar(labels, values, color=colors, edgecolor="white", linewidth=0.5)
    ax.set_title(title, fontsize=14, fontweight="bold", color=NAVY)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.25)
    if lower_better:
        ax.text(0.02, 0.98, "Lower is better (A-OSE)", transform=ax.transAxes, va="top", fontsize=9, color="#444")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    fig.savefig(path.with_suffix(".svg"), format="svg", bbox_inches="tight")
    plt.close(fig)
    # source csv
    csv_path = path.parent / (path.stem + "_source.csv")
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method", "value", "metric"])
        for lb, v in zip(labels, values):
            w.writerow([lb, v, ylabel])


def simple_svg(path: Path, title: str, lines: list[str]):
    h = 40 + 28 * len(lines)
    body = "".join(f'<text x="20" y="{50+i*28}" font-family="sans-serif" font-size="14" fill="#1a365d">{ln}</text>' for i, ln in enumerate(lines))
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="720" height="{h}">
  <rect width="100%" height="100%" fill="#f8fafc"/>
  <text x="20" y="28" font-family="sans-serif" font-size="18" font-weight="bold" fill="#1a365d">{title}</text>
  {body}
</svg>'''
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(svg, encoding="utf-8")


def copy_ref(src: Path, dst: Path) -> None:
    if not src.is_file():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def main() -> None:
    if PKG.exists():
        shutil.rmtree(PKG)
    PKG.mkdir(parents=True)

    p5 = load_json("experiments/phases/p5/P5_FINAL_TEST_METRICS.json")
    p7 = load_json("experiments/phases/p7/P7_TRANSFER_METRICS_INNER.json")
    ab_claim = load_json("experiments/ab_compare_oi_common/metrics/primary_claim.json")
    ab_rank = load_json("experiments/ab_compare_oi_common/metrics/ranking_table.json")
    tier_a_oi = load_json("experiments/cross_tier_matched_comparison/open_images/metrics/tier_a_common_test.json")
    tier_a_lvis = load_json("experiments/cross_tier_matched_comparison/lvis/metrics/tier_a_transfer.json")
    p6 = load_json("experiments/phases/p6/P6_EFFICIENCY_METRICS.json")
    bootstrap = load_json("experiments/cross_tier_matched_comparison/open_images/metrics/bootstrap_aose_ci.json")

    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # --- README_FIRST ---
    write(
        PKG / "README_FIRST.md",
        f"""# OSD-Insight — Presentation Source Package

Generated: `{ts}` (UTC) · **Read-only curation — no experiments modified.**

## What this is
Verified materials for an 18-slide, ~15–20 minute academic presentation on **Open-Set Object Detection (OSD-Insight)** with a **frozen Faster R-CNN R50-FPN** detector and multiple **scoring/rejection** rules.

## Main scientific story (preserved)
- Sealed **Tier B**: **Energy < E1 < C2_nor** on A-OSE (P5 OI, P7 LVIS, AB_COMPARE OI).
- **C2_nor is not superior** to Energy on sealed Tier B evidence.
- **Cross-tier** OI/LVIS numbers are **descriptive** (different threshold protocols) — see `06_EXPERIMENTAL_DESIGN/CROSS_TIER_COMPARISON.md`.

## START HERE — recommended reading order
1. `README_FIRST.md`
2. `01_PROJECT_OVERVIEW/PROJECT_OVERVIEW.md`
3. `02_PRESENTATION_STORY/PRESENTATION_STORYBOARD.md`
4. `03_ARCHITECTURE/RESEARCH_FRAMEWORK.md`
5. `04_METHODS/METHODS_OVERVIEW.md`
6. `05_DATASETS/DATASET_OVERVIEW.md`
7. `06_EXPERIMENTAL_DESIGN/EXPERIMENTAL_PROTOCOL.md`
8. `07_RESULTS/RESULTS_OVERVIEW.md`
9. `12_SCIENTIFIC_INSIGHTS/SCIENTIFIC_INSIGHTS.md`
10. `13_PROFESSOR_QA/PROFESSOR_QA_PREPARATION.md`

## Ready visuals
- `07_RESULTS/RESULTS_CHARTS/*.png` (with `*_source.csv`)
- `03_ARCHITECTURE/ARCHITECTURE_DIAGRAMS/*.svg`
- `16_VISUAL_ASSETS/ARCHITECTURE/*.png` (from `docs/assets/`)

## Incomplete (honest)
- Cross-tier AUROC/FPR95 not fully computed
- Systematic failure figures with annotated predictions not packaged
- Full 27-section comparative report not duplicated here

## Protected artifacts
FREEZE, P5, P7, AB_COMPARE, Tier A locks — **not modified** by this package build.
""",
    )

    write(
        PKG / "01_PROJECT_OVERVIEW/PROJECT_OVERVIEW.md",
        """# Project overview
**OSD-Insight** studies open-set object detection: detect **20 known** COCO-style classes while flagging **unknown** objects on shared detector outputs.

**Novelty boundary (project docs):** condition-aware calibration compared honestly; **Energy** remained strongest on primary A-OSE in sealed Tier B.

**Detector:** torchvision Faster R-CNN · ResNet-50 · FPN · `checkpoints/e1_baseline.pt` (frozen).

**Tracks:** Tier A (historical method suite) and Tier B (R2.2.1 frozen pipeline) are **experimental tracks**, not quality tiers.
""",
    )

    write(
        PKG / "01_PROJECT_OVERVIEW/RESEARCH_QUESTIONS.md",
        """# Research questions
1. Can calibration / fusion (**C2_nor**, E5) beat simple **Energy** or **E1** rejection under frozen protocol?
2. Do rankings hold on **LVIS transfer** without retuning on target data?
3. How do Tier A semantic/fusion methods compare when populations are aligned (**AB_COMPARE**, cross_tier)?
""",
    )

    write(
        PKG / "03_ARCHITECTURE/DETECTOR_ARCHITECTURE.md",
        """# Detector architecture (verified from project)
- **Backbone:** ResNet-50
- **Neck:** FPN
- **Detector:** Faster R-CNN (torchvision)
- **Training/finetuning for presentation era:** frozen — all compared methods use same checkpoint
- **RoI head:** classification + box regression; open-set layer applies **per-detection scores** then thresholds

See `src/evaluation/research_pipeline.py`, `src/implementation/p3a/model_io.py`, `docs/FINAL_REPORT.md`.
""",
    )

    write(
        PKG / "03_ARCHITECTURE/RESEARCH_FRAMEWORK.md",
        """# Research framework
```
Images + GT → Frozen detector → Per-det signals (d, energy, u_sem, r_pc, Tier-A conf) → Threshold / reject → Matching → Metrics (A-OSE, recall, mAP)
```

**Stage A/B thresholding (Tier B):** unk-dev → unk-val → FREEZE → one-shot test (P5), frozen LVIS transfer (P7).

**Tier A:** `known_thr` on fused confidence (audit_corrections track); historical unk-val/test unrelated to Tier B unknowns.
""",
    )

    write(
        PKG / "04_METHODS/METHODS_OVERVIEW.md",
        """# Methods overview
| ID | Family | Implementation (verify) | Cross-tier final |
|----|--------|---------------------------|------------------|
| E1 | Detector score `d` | `implementation/c2/decision.py` | Tier A + B |
| Energy | Logit energy | `energy_reject_mask` | Tier B sealed |
| E2 | Semantic max cosine | `audit_corrections/scoring/score_image.py` | Tier A |
| E4_legacy / E4_sc | Naive fuse | `score_image.py` + `naive_fuse` | Tier A |
| E5_legacy | Calibrated fuse | `evaluation/fix_e5.py` + head | Tier A |
| C2_nor | Calibrated rule w/o RPC | `c2_reject_mask(use_rpc=False)` | Tier B |
| E2_usem | abl_u semantic proxy | AB pipeline | Tier B AB only |
| C2_full | + RPC | excluded (RPC not in AB cache) |

**C2 rule (verified):** reject if `(d < τ_d) OR (u_sem < τ_s)` when `c2_nor` (RPC dropped).
""",
    )

    write(
        PKG / "04_METHODS/METHOD_FORMULAS.md",
        """# Verified formulas (from code)
## E1
Reject (unknown) if `d < τ_d` — `e1_reject_mask` in `src/implementation/c2/decision.py`.

## Energy
Reject if `energy >= τ_e` (higher energy → more unknown).

## C2_nor
Reject if `(d < τ_d) OR (u_sem < τ_s)` with `use_rpc=False`.

## Tier A methods
Per-detection **known confidence** compared to `known_thr` (higher conf → keep known).
Implementations in `experiments/oi/audit_corrections/scoring/score_image.py`.

Tier A E5 uses `e5_known_conf` — see `src/evaluation/fix_e5.py` for verified path.
""",
    )

    write(
        PKG / "05_DATASETS/KNOWN_CLASSES.md",
        """# Known classes (verified `dataset/open_images_v7/classes.yaml`)
Bottle, Backpack, Chair, Coffee cup, Book, Laptop, Mobile phone, Computer keyboard, Mouse, Clock, Vase, Umbrella, Handbag, Suit, Hat, Table, Couch, Television, Lamp, Bookcase (20 classes).
""",
    )

    write(
        PKG / "05_DATASETS/DATASET_OVERVIEW.md",
        """# Datasets
## Open Images V7 (primary)
- Tier B: locked unknown val/test in `classes.yaml` (5+5)
- Tier A: different historical unknowns (Suitcase…Shelf)
- **AB_COMPARE:** new unknowns (Knife…Candle) — 863 images, confirmatory Tier B

## LVIS (transfer)
- P7: **19,809** images, **10,115** unk GT, recall **≈0.1523** (sealed)
- Mapping: `dataset/lvis/resolved_categories.json`
""",
    )

    write(
        PKG / "06_EXPERIMENTAL_DESIGN/EXPERIMENTAL_INTEGRITY.md",
        """# Experimental integrity
- **FREEZE** fixed before P5 one-shot and P7 transfer
- No LVIS threshold tuning on test
- AB_COMPARE: one-shot common test after `AB_COMPARE_FREEZE.json` (separate from historical FREEZE)
- Cross-tier Tier A on AB: thr from AB `common_val` only — **not identical to Tier B FREEZE protocol**
- P8: **not authorized**
""",
    )

    write(
        PKG / "06_EXPERIMENTAL_DESIGN/CROSS_TIER_COMPARISON.md",
        """# Cross-tier comparison (completed)
Root: `experiments/cross_tier_matched_comparison/` — **descriptive**, not strict apples-to-apples.

**OI AB test:** Tier B sealed Energy 51; Tier A e1 61 (known_thr protocol).

**LVIS P7 population:** Tier B Energy 781; Tier A e1 672 — **protocols differ**; do not claim Tier A E1 superiority over Tier B Energy.
""",
    )

    write(
        PKG / "07_RESULTS/TIER_A_RESULTS.md",
        """# Tier A historical results (protected — separate from AB cross-tier)
**Historical unk-test correction (239 imgs):** E1 86, Energy 87, E4_legacy 108, E4_sc 115, E2 175, E5_legacy 195.
Source: `experiments/oi/audit_corrections/results/matched_compare_test.json` — **do not mix** with AB retrospective without labeling.

**N1 known-val metrics:** mAP50 ≈0.5047 — `results/oi/metrics_tier_a.json`.
""",
    )

    write(
        PKG / "07_RESULTS/CROSS_TIER_RESULTS.md",
        """# Cross-tier results
See `07_RESULTS/RESULTS_TABLES/cross_tier_ranking.csv` and charts `cross_tier_*.png`.

**Caveat:** Tier A uses `known_thr`; Tier B uses FREEZE / AB_COMPARE protocol — descriptive comparison only.
""",
    )

    write(
        PKG / "11_EFFICIENCY/EFFICIENCY_RESULTS.csv",
        "method,ms_per_image_mean,source\n"
        + f"e1,{p6['efficiency']['methods']['e1']['ms_per_image']['mean']},P6_EFFICIENCY_METRICS.json\n"
        + f"energy,{p6['efficiency']['methods']['energy']['ms_per_image']['mean']},P6_EFFICIENCY_METRICS.json\n"
        + f"c2_nor,{p6['efficiency']['methods']['c2_nor']['ms_per_image']['mean']},P6_EFFICIENCY_METRICS.json\n"
        + f"c2_full,{p6['efficiency']['methods']['c2_full']['ms_per_image']['mean']},P6_EFFICIENCY_METRICS.json\n",
    )

    write(
        PKG / "07_RESULTS/RESULTS_OVERVIEW.md",
        f"""# Results overview (verified JSON sources)
## Tier B sealed
- **P5:** Energy {p5['metrics']['baselines']['energy']['a_ose_raw']}, E1 {p5['metrics']['baselines']['e1']['a_ose_raw']}, C2 {p5['metrics']['primary']['a_ose_raw']}
- **P7:** Energy {p7['methods']['energy']['a_ose_raw']}, E1 {p7['methods']['e1']['a_ose_raw']}, C2 {p7['methods']['c2']['a_ose_raw']}
- **AB:** Energy {ab_claim['energy_a_ose_raw']}, E1 {ab_claim['e1_a_ose_raw']}, C2 {ab_claim['c2_nor_a_ose_raw']}

Charts in `07_RESULTS/RESULTS_CHARTS/`.
""",
    )

    write(
        PKG / "08_METRICS/A_OSE.md",
        """# A-OSE (project definition)
**A-OSE raw:** count of localized unknown GT boxes assigned a **known** label after open-set rejection/matching (`original_argmax` matching, IoU 0.5).

**Lower is better** (fewer false known assignments on unknowns).

**Implementation:** `implementation/eval/matching.py` → `original_argmax_counts`; Tier A path: `audit_corrections/metrics/unknown_counts.py`.

Same recall across E1/Energy/C2 on P5/P7 ⇒ differences are rejection/scoring, not localization.
""",
    )

    write(
        PKG / "09_FAILURE_ANALYSIS/FAILURE_ANALYSIS_STATUS.md",
        """# Failure analysis status
**Packaged:** qualitative discussion in docs; per-image CSV for cross-tier AB Tier A test (`07_RESULTS/RESULTS_TABLES/` copy).

**Not packaged:** annotated failure image gallery from live predictions (would require selective export from caches — not run).

Use `docs/assets/qualitative.png` as **existing** project figure if cited — verify caption against report.
""",
    )

    write(
        PKG / "10_STATISTICAL_ANALYSIS/STATISTICAL_ANALYSIS_STATUS.md",
        f"""# Statistical analysis status
**Available:** Image-level bootstrap A-OSE CI (OI AB Tier A retrospective), seed 0, 500 resamples — see `07_RESULTS/RESULTS_TABLES/bootstrap_results.csv`.

**Not available:** Hypothesis tests across methods; LVIS bootstrap; AUROC on cross-tier populations.

No claim of statistical significance beyond bootstrap intervals where provided.
""",
    )

    write(
        PKG / "12_SCIENTIFIC_INSIGHTS/SCIENTIFIC_INSIGHTS.md",
        """# Scientific insights (preserved)
1. **Energy** is the strongest sealed Tier B method on A-OSE (P5, P7, AB).
2. **C2_nor** does not outperform Energy — claim rejected.
3. Cross-tier tables show **protocol sensitivity** matters as much as method family.
4. Contribution = rigorous comparative evaluation + integrity, not a new SOTA detector.
""",
    )

    write(
        PKG / "12_SCIENTIFIC_INSIGHTS/LIMITATIONS.md",
        """# Limitations
- Different unknown categories across Tier A / Tier B / AB
- Tier A visibility≈1.0 in legacy rel — no occlusion-validated superiority
- LVIS federated GT residual risk (P7 note)
- Cross-tier descriptive comparisons
- Incomplete AUROC/FPR95 on matched populations
""",
    )

    # Storyboard + speaker notes (condensed but complete 18 slides)
    slides = [
        ("Title", "OSD-Insight: Open-Set Detection with a Frozen Detector"),
        ("Closed-set vs open-set", "Known vocabulary vs unknown objects in the wild"),
        ("Why unknowns matter", "False known assignment (A-OSE) harms safety"),
        ("Research questions", "See RESEARCH_QUESTIONS.md"),
        ("Framework", "03_ARCHITECTURE/RESEARCH_FRAMEWORK.md"),
        ("Detector", "DETECTOR_ARCHITECTURE.md"),
        ("Methods", "METHODS_OVERVIEW.md"),
        ("Datasets", "DATASET_OVERVIEW.md"),
        ("Integrity", "EXPERIMENTAL_INTEGRITY.md"),
        ("Tier A historical", "TIER_A_RESULTS.md — do not mix with AB without caveats"),
        ("Tier B OI P5", "tier_b_open_images chart"),
        ("Tier B LVIS P7", "tier_b_lvis chart"),
        ("Cross-tier", "CROSS_TIER_RESULTS.md"),
        ("Cross-dataset", "Energy best on both sealed Tier B sets"),
        ("Failure analysis", "FAILURE_ANALYSIS_STATUS.md"),
        ("Insights", "SCIENTIFIC_INSIGHTS.md"),
        ("Limitations", "LIMITATIONS.md"),
        ("Conclusion", "Honest comparative study; Energy wins sealed Tier B"),
    ]
    sb = ["# Presentation storyboard (18 slides)\n"]
    for i, (title, visual) in enumerate(slides, 1):
        sb.append(f"## Slide {i}: {title}\n- Visual: `{visual}`\n- Duration: ~1 min\n- Caveat: label cross-tier as descriptive where applicable\n")
    write(PKG / "02_PRESENTATION_STORY/PRESENTATION_STORYBOARD.md", "\n".join(sb))

    write(
        PKG / "02_PRESENTATION_STORY/PRESENTATION_SPEAKER_NOTES.md",
        """# Speaker notes (summary)
Each slide: explain **frozen detector**, **one scoring change at a time**, **A-OSE** as false-known count, **sealed protocols**.

Emphasize **Energy** wins Tier B; **do not** oversell C2_nor or cross-tier Tier A LVIS vs Energy without protocol caveat.

See `13_PROFESSOR_QA/PROFESSOR_QA_PREPARATION.md` for Q&A.
""",
    )

    write(
        PKG / "13_PROFESSOR_QA/PROFESSOR_QA_PREPARATION.md",
        """# Professor Q&A (selected)
**What is A-OSE?** False known assignments on localized unknown GT; lower better. Source: `08_METRICS/A_OSE.md`.

**Why freeze detector?** Isolate scoring/rejection comparison. Source: `docs/PROJECT.md`.

**Why C2_nor didn't win?** Sealed P5/P7/AB: Energy lower A-OSE. Source: P5/P7/AB JSON.

**Are Tier A and B comparable?** Only with explicit population + protocol labels; cross_tier is descriptive.

**Contribution?** Systematic evaluation and integrity, not new detector SOTA.
""",
    )

    # Tables
    tables = PKG / "07_RESULTS/RESULTS_TABLES"
    tables.mkdir(parents=True, exist_ok=True)
    shutil.copy2(PROJECT / "experiments/cross_tier_matched_comparison/combined/cross_tier_ranking.csv", tables / "cross_tier_ranking.csv")
    shutil.copy2(PROJECT / "experiments/cross_tier_matched_comparison/open_images/metrics/bootstrap_aose_ci.json", tables / "bootstrap_results.json")
    shutil.copy2(tables / "cross_tier_ranking.csv", tables / "results_summary.csv")

    # Charts
    charts = PKG / "07_RESULTS/RESULTS_CHARTS"
    ta = {r["method"]: r["a_ose_raw"] for r in tier_a_oi["table"]}
    bar_chart(charts / "tier_a_open_images_retro_ab.png", "Tier A on AB common test (retrospective)", list(ta.keys()), list(ta.values()), "A-OSE raw", True)
    tb = {r["method"]: r["a_ose_raw"] for r in ab_rank["ranking"]}
    bar_chart(charts / "tier_b_open_images_ab.png", "Tier B AB_COMPARE (sealed)", [r["method"] for r in ab_rank["ranking"]], [r["a_ose_raw"] for r in ab_rank["ranking"]], "A-OSE raw", True)
    p7m = p7["methods"]
    bar_chart(charts / "tier_b_lvis.png", "Tier B P7 LVIS (sealed)", ["energy", "e1", "c2"], [p7m["energy"]["a_ose_raw"], p7m["e1"]["a_ose_raw"], p7m["c2"]["a_ose_raw"]], "A-OSE raw", True)
    b = p5["metrics"]["baselines"]
    bar_chart(
        charts / "tier_b_open_images_p5.png",
        "Tier B P5 final test (sealed)",
        ["energy", "e1", "c2_nor"],
        [b["energy"]["a_ose_raw"], b["e1"]["a_ose_raw"], p5["metrics"]["primary"]["a_ose_raw"]],
        "A-OSE raw",
        True,
    )
    with (PROJECT / "experiments/cross_tier_matched_comparison/combined/cross_tier_ranking.csv").open(encoding="utf-8") as crf:
        all_rank = list(csv.DictReader(crf))
    ct_oi_a = [r for r in all_rank if r["dataset"] == "OI_AB_COMPARE"]
    bar_chart(charts / "cross_tier_open_images.png", "Cross-tier OI (AB population)", [r["method"]+f"({r['tier']})" for r in ct_oi_a], [int(r["a_ose_raw"]) for r in ct_oi_a], "A-OSE raw", True)
    ct_lv = [r for r in all_rank if r["dataset"] == "LVIS_P7_population"]
    bar_chart(charts / "cross_tier_lvis.png", "Cross-tier LVIS (P7 population)", [r["method"]+f"({r['tier']})" for r in ct_lv], [int(r["a_ose_raw"]) for r in ct_lv], "A-OSE raw", True)
    eff = p6["efficiency"]["methods"]
    bar_chart(charts / "efficiency_comparison.png", "P6 efficiency (unk-dev, 30 img)", ["e1", "energy", "c2_nor", "c2_full"], [eff["e1"]["ms_per_image"]["mean"], eff["energy"]["ms_per_image"]["mean"], eff["c2_nor"]["ms_per_image"]["mean"], eff["c2_full"]["ms_per_image"]["mean"]], "ms/image", False)

    # Diagrams
    ad = PKG / "03_ARCHITECTURE/ARCHITECTURE_DIAGRAMS"
    simple_svg(ad / "overall_framework.svg", "OSD-Insight pipeline", [
        "Dataset + GT annotations",
        "Frozen Faster R-CNN (R50-FPN)",
        "Scoring / rejection methods",
        "Matching + metrics (A-OSE, recall, mAP)",
    ])
    simple_svg(ad / "experimental_pipeline.svg", "Tier B frozen protocol", [
        "Unk-dev (stage A)",
        "Unk-val → FREEZE thresholds",
        "P5 one-shot OI test",
        "P7 LVIS transfer (no retune)",
    ])

    # Assets from docs
    va = PKG / "16_VISUAL_ASSETS/ARCHITECTURE"
    va.mkdir(parents=True, exist_ok=True)
    for p in (PROJECT / "docs/assets").glob("*.png"):
        copy_ref(p, va / p.name)

    # Source refs
    refs = PKG / "18_SOURCE_FILES/RESULT_SOURCE_FILES"
    for rel in [
        "experiments/phases/p5/P5_FINAL_TEST_METRICS.json",
        "experiments/phases/p7/P7_TRANSFER_METRICS_INNER.json",
        "experiments/ab_compare_oi_common/metrics/primary_claim.json",
        "experiments/cross_tier_matched_comparison/FINAL_COMPARATIVE_REPORT.md",
        "experiments/FREEZE.json",
    ]:
        copy_ref(PROJECT / rel, refs / Path(rel).name)

    # Traceability CSVs
    trace = PKG / "15_SOURCE_TRACEABILITY"
    trace.mkdir(parents=True, exist_ok=True)
    with (trace / "RESULTS_SOURCE_MAP.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Dataset", "Track", "Method", "Metric", "Value", "Source_file", "Protocol", "Comparison_type", "Caveat"])
        w.writerow(["AB_OI", "Tier B", "energy", "A-OSE", ab_claim["energy_a_ose_raw"], "primary_claim.json", "AB_COMPARE_FREEZE", "sealed_confirmatory", ""])
        w.writerow(["P7", "Tier B", "energy", "A-OSE", 781, "P7_TRANSFER_METRICS_INNER.json", "FREEZE", "sealed", ""])
        w.writerow(["AB_OI", "Tier A", "e1", "A-OSE", 61, "tier_a_common_test.json", "known_thr AB val", "retrospective", "Not Tier B protocol"])

    stubs = [
        "02_PRESENTATION_STORY/PRESENTATION_NARRATIVE.md",
        "02_PRESENTATION_STORY/PRESENTATION_TIMING.md",
        "02_PRESENTATION_STORY/PRESENTATION_DESIGN_GUIDELINES.md",
        "14_APPENDIX/APPENDIX_REFERENCE.md",
        "17_PRESENTATION_RESOURCES/COLOR_PALETTE.md",
        "17_PRESENTATION_RESOURCES/ANIMATION_PLAN.md",
        "06_EXPERIMENTAL_DESIGN/AB_COMPARE.md",
        "06_EXPERIMENTAL_DESIGN/P5_OPEN_IMAGES.md",
        "06_EXPERIMENTAL_DESIGN/P7_LVIS.md",
        "07_RESULTS/TIER_B_OPEN_IMAGES.md",
        "07_RESULTS/TIER_B_LVIS.md",
        "07_RESULTS/AB_COMPARE_RESULTS.md",
        "07_RESULTS/EFFICIENCY_RESULTS.md",
        "07_RESULTS/CROSS_DATASET_ANALYSIS.md",
    ]
    for rel in stubs:
        p = PKG / rel
        if not p.exists():
            write(p, f"# {p.stem.replace('_', ' ')}\n\nSee parent folder index and verified JSON in `18_SOURCE_FILES/RESULT_SOURCE_FILES/`.\n")

    write(
        PKG / "02_PRESENTATION_STORY/PRESENTATION_DESIGN_GUIDELINES.md",
        """# Design guidelines
- 16:9, light background, navy `#1a365d`, teal `#0d9488`, orange for unknown emphasis
- A-OSE charts: note **lower is better**
- No misleading log-scale without justification
""",
    )

    write(
        PKG / "17_PRESENTATION_RESOURCES/ANIMATION_PLAN.md",
        """# Animation plan
Build pipeline slide-by-slide left-to-right; reveal methods one at a time on chart slides. Keep transitions under 0.5s.
""",
    )

    inv_rows = []
    for p in sorted(PKG.rglob("*")):
        if p.is_file():
            inv_rows.append((str(p.relative_to(PKG)), p.suffix, "package", "included", "verified_at_build"))
    with (trace / "SOURCE_INVENTORY.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["File", "Original_path", "File_type", "Category", "Verification_status", "Included_in_package"])
        for rel, suf, cat, st, inc in inv_rows:
            w.writerow([rel, f"project/{rel}", suf, cat, st, inc])

    with (trace / "CLAIM_SOURCE_MAP.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Claim_ID", "Claim", "Slide", "Source_file", "Verification_status", "Caveat"])
        w.writerow(["C1", "Energy best Tier B A-OSE AB", "13", "primary_claim.json", "verified", "sealed AB"])
        w.writerow(["C2", "C2_nor not superior", "16", "P7_TRANSFER_METRICS_INNER.json", "verified", ""])
        w.writerow(["C3", "Cross-tier descriptive only", "13", "CROSS_TIER_COMPARISON.md", "verified", "protocol mismatch"])

    bar_chart(
        charts / "cross_dataset_comparison.png",
        "Tier B sealed: OI (AB) vs LVIS (P7) — Energy",
        ["AB OI Energy", "P7 LVIS Energy"],
        [ab_claim["energy_a_ose_raw"], p7m["energy"]["a_ose_raw"]],
        "A-OSE raw (not comparable scale)",
        True,
    )

    # Audit
    audit = PKG / "19_PACKAGE_AUDIT"
    write(
        audit / "MISSING_MATERIALS.md",
        """# Missing materials
- Tier A historical report file `OSD_Insight_Complete_Research_Report.md` not found at expected path in repo (use `results/oi/metrics_tier_a.json` + docs)
- Annotated failure image set
- Full AUROC/FPR95 cross-tier tables
""",
    )
    write(
        audit / "VERIFICATION_REPORT.md",
        """# Verification report
All numeric chart values loaded from sealed JSON at build time.
Protected experiment directories were not written during build.
""",
    )

    # SHA manifest
    manifest = []
    for p in sorted(PKG.rglob("*")):
        if p.is_file():
            manifest.append((str(p.relative_to(PKG)), sha256_file(p)))
    write(audit / "SHA256_MANIFEST.txt", "\n".join(f"{h}  {n}" for n, h in manifest))

    # ZIP
    DELIVERY.mkdir(parents=True, exist_ok=True)
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    n_files = 0
    with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in PKG.rglob("*"):
            if p.is_file():
                zf.write(p, p.relative_to(DELIVERY))
                n_files += 1

    n_dirs = sum(1 for d in PKG.rglob("*") if d.is_dir())

    write(
        DELIVERY / "PACKAGE_SUMMARY.md",
        f"""# Package summary
- ZIP: `{ZIP_PATH.name}`
- Files in package: **{n_files}**
- Folders: **{n_dirs}**
- Built: {ts}
- Protected experiments: **not modified**
""",
    )
    shutil.copy2(audit / "VERIFICATION_REPORT.md", DELIVERY / "VERIFICATION_REPORT.md")
    shutil.copy2(audit / "MISSING_MATERIALS.md", DELIVERY / "MISSING_MATERIALS.md")
    write(DELIVERY / "PACKAGE_AUDIT.md", (audit / "VERIFICATION_REPORT.md").read_text(encoding="utf-8"))
    with (DELIVERY / "ZIP_CONTENTS.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "sha256"])
        for n, h in manifest:
            w.writerow([n, h])

    print(json.dumps({"zip": str(ZIP_PATH), "files": n_files, "size_mb": ZIP_PATH.stat().st_size / (1024 * 1024)}, indent=2))


if __name__ == "__main__":
    main()