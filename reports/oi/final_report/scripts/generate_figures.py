#!/home/sda/Users/temp_user/.conda/envs/ridoy/bin/python
"""Generate publication figures from locked + Phase-3 verified artifacts only."""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
V1 = ROOT / "research_improvements/v1"
OUT = Path(__file__).resolve().parents[1]
FIG = OUT / "figures"
TAB = OUT / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

METHODS = ["E1", "E2", "E4 legacy", "E4_sc", "E5 legacy", "Energy"]
ORIG = [86, 175, 108, 115, 195, 87]
EXCL = [84, 172, 105, 112, 192, 86]
COLORS = ["#1f4e79", "#2e75b6", "#5b9bd5", "#9dc3e6", "#c00000", "#548235"]


def save(fig, name):
    for ext in ("png", "pdf", "svg"):
        fig.savefig(FIG / f"{name}.{ext}")
    plt.close(fig)


def fig5_aose_bar():
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(len(METHODS))
    bars = ax.bar(x, ORIG, color=COLORS, edgecolor="black", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(METHODS, rotation=15, ha="right")
    ax.set_ylabel("Raw A-OSE (count)")
    ax.set_xlabel("Method (validation-selected thresholds, original matching)")
    ax.set_title("Figure 5. Locked unk-test raw A-OSE by method")
    ax.axhline(86, color="gray", ls="--", lw=0.8, label="E1 = 86")
    for b, v in zip(bars, ORIG):
        ax.text(b.get_x() + b.get_width() / 2, v + 3, str(v), ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, 230)
    ax.legend(frameon=False)
    save(fig, "fig05_aose_original")
    with (TAB / "fig05_aose_original.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "raw_a_ose", "source"])
        for m, v in zip(METHODS, ORIG):
            w.writerow([m, v, "audit_corrections/results/matched_compare_test.json (+ energy_baseline_corrected.json)"])


def fig6_matching():
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(len(METHODS))
    w = 0.38
    ax.bar(x - w / 2, ORIG, w, label="Original argmax", color="#1f4e79")
    ax.bar(x + w / 2, EXCL, w, label="Exclusive greedy IoU", color="#70ad47")
    ax.set_xticks(x)
    ax.set_xticklabels(METHODS, rotation=15, ha="right")
    ax.set_ylabel("Raw A-OSE")
    ax.set_title("Figure 6. Original vs exclusive matching (unk-test)")
    ax.legend(frameon=False)
    save(fig, "fig06_matching_compare")
    with (TAB / "fig06_matching_compare.csv").open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["method", "original_a_ose", "exclusive_a_ose", "delta"])
        for m, a, b in zip(METHODS, ORIG, EXCL):
            wr.writerow([m, a, b, b - a])


def fig7_e1_outcomes():
    labels = ["Known-class\nmisassignment (FK)", "Missed\nlocalization", "Correctly treated\nas unknown"]
    vals = [84, 183, 112]
    colors = ["#c00000", "#7f7f7f", "#548235"]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    wedges, *_ = ax.pie(vals, labels=None, colors=colors, startangle=90,
                        autopct=lambda p: f"{p:.1f}%", pctdistance=0.7)
    ax.legend([f"{l}: {v}" for l, v in zip(["FK", "Miss", "Correct-unk"], vals)],
              loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False)
    ax.set_title("Figure 7. E1 exclusive object-level outcomes (n=379 GT)")
    save(fig, "fig07_e1_outcomes")
    with (TAB / "fig07_e1_outcomes.csv").open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["outcome", "count", "pct"])
        for l, v in zip(["false_known", "missed", "correct_unknown"], vals):
            wr.writerow([l, v, 100 * v / 379])


def fig8_confusion():
    path = V1 / "category_analysis/known_unknown_confusion_matrix.csv"
    rows = list(csv.DictReader(path.open()))
    # top 10
    rows = sorted(rows, key=lambda r: -int(r["count"]))[:10]
    labels = [f"{r['gt_unknown']}→{r['predicted_known']}" for r in rows]
    vals = [int(r["count"]) for r in rows]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    y = np.arange(len(vals))
    ax.barh(y[::-1], vals[::-1], color="#c00000")
    ax.set_yticks(y[::-1])
    ax.set_yticklabels(labels[::-1], fontsize=9)
    ax.set_xlabel("False-known count (E1 exclusive)")
    ax.set_title("Figure 8. Top known-class confusions for unknown GT (E1)")
    for yi, v in zip(y[::-1], vals[::-1]):
        ax.text(v + 0.3, yi, str(v), va="center", fontsize=9)
    save(fig, "fig08_confusion")
    shutil.copy(path, TAB / "fig08_confusion_full.csv")


def fig9_scale():
    path = V1 / "scale_difficulty/scale_method_exclusive.csv"
    rows = [r for r in csv.DictReader(path.open()) if r["method"] == "e1"]
    scales = ["small", "medium", "large"]
    sems = ["near", "far"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    for ax, sem in zip(axes, sems):
        sub = {r["scale"]: r for r in rows if r["semantic"] == sem}
        fk = [int(sub[s]["false_known"]) for s in scales]
        miss = [int(sub[s]["missed"]) for s in scales]
        cu = [int(sub[s]["correct_unknown"]) for s in scales]
        x = np.arange(3)
        ax.bar(x, fk, label="FK", color="#c00000")
        ax.bar(x, miss, bottom=fk, label="Miss", color="#7f7f7f")
        ax.bar(x, cu, bottom=np.array(fk) + np.array(miss), label="Correct-unk", color="#548235")
        ax.set_xticks(x)
        ax.set_xticklabels(scales)
        ax.set_title(f"{sem.capitalize()} unknown GT")
        ax.set_xlabel("Scale bin (area fraction)")
    axes[0].set_ylabel("Object count")
    axes[1].legend(frameon=False, loc="upper right")
    fig.suptitle("Figure 9. E1 exclusive outcomes by scale × near/far")
    save(fig, "fig09_scale_outcomes")
    shutil.copy(path, TAB / "fig09_scale_method_exclusive.csv")


def fig10_near_far():
    # from exclusive e1 category rollup
    near_fk, near_miss, near_cu = 70, 129, 57
    far_fk, far_miss, far_cu = 14, 54, 55
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    x = np.arange(2)
    w = 0.25
    ax.bar(x - w, [near_fk, far_fk], w, label="FK", color="#c00000")
    ax.bar(x, [near_miss, far_miss], w, label="Miss", color="#7f7f7f")
    ax.bar(x + w, [near_cu, far_cu], w, label="Correct-unk", color="#548235")
    ax.set_xticks(x)
    ax.set_xticklabels(["Near (Desk+Shelf)", "Far (Bench+Printer+Headphones)"])
    ax.set_ylabel("Object count (E1 exclusive)")
    ax.set_title("Figure 10. Near vs far outcomes (observational; confounded)")
    ax.legend(frameon=False)
    save(fig, "fig10_near_far")
    with (TAB / "fig10_near_far.csv").open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["group", "fk", "miss", "correct_unknown", "n"])
        wr.writerow(["near", near_fk, near_miss, near_cu, near_fk + near_miss + near_cu])
        wr.writerow(["far", far_fk, far_miss, far_cu, far_fk + far_miss + far_cu])


def fig11_12_auroc():
    rows = list(csv.DictReader((V1 / "auroc/auroc_from_dump.csv").open()))
    # order by auroc desc
    rows = sorted(rows, key=lambda r: -float(r["auroc"]))
    names = [r["method"] for r in rows]
    auroc = [float(r["auroc"]) for r in rows]
    lo = [float(r["auroc_lo"]) for r in rows]
    hi = [float(r["auroc_hi"]) for r in rows]
    fpr = [float(r["fpr95"]) for r in rows]
    err = np.vstack([np.array(auroc) - np.array(lo), np.array(hi) - np.array(auroc)])

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = np.arange(len(names))
    ax.bar(x, auroc, color="#2e75b6", edgecolor="black", linewidth=0.3)
    ax.errorbar(x, auroc, yerr=err, fmt="none", ecolor="black", capsize=3)
    ax.axhline(0.5, color="gray", ls="--", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylabel("AUROC")
    ax.set_ylim(0.3, 0.85)
    ax.set_title("Figure 11–12. Matched-detection AUROC on unk-test images (95% CI)")
    save(fig, "fig11_12_auroc")

    fig2, ax2 = plt.subplots(figsize=(7.5, 4.0))
    ax2.bar(x, fpr, color="#ed7d31")
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=15, ha="right")
    ax2.set_ylabel("FPR at ~95% TPR")
    ax2.set_title("Figure 12b. FPR@TPR≈95% (same matched-detection pool)")
    save(fig2, "fig12b_fpr95")
    shutil.copy(V1 / "auroc/auroc_from_dump.csv", TAB / "fig11_12_auroc.csv")


def fig13_energy_boot():
    eb = json.loads((V1 / "bootstrap/energy_bootstrap_from_dump.json").read_text())
    # also e1 from bootstrap_results
    boot = json.loads((V1 / "bootstrap/bootstrap_results.json").read_text())
    e1 = next(m for m in boot["methods"] if m["method"] == "e1")
    methods = ["E1", "Energy"]
    pts = [e1["point_a_ose_raw"], eb["point_a_ose_raw"]]
    los = [e1["a_ose_raw_lo"], eb["a_ose_raw_lo"]]
    his = [e1["a_ose_raw_hi"], eb["a_ose_raw_hi"]]
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    x = np.arange(2)
    ax.bar(x, pts, color=["#1f4e79", "#548235"], edgecolor="black", linewidth=0.4)
    ax.errorbar(x, pts, yerr=[np.array(pts) - np.array(los), np.array(his) - np.array(pts)],
                fmt="none", ecolor="black", capsize=4)
    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.set_ylabel("Raw A-OSE (image bootstrap 95% CI)")
    ax.set_title("Figure 13. Energy vs E1 A-OSE with bootstrap CIs")
    # paired note
    p = eb["paired_energy_minus_e1"]
    ax.text(0.5, max(his) + 5, f"energy−E1 = {p['point']}  CI [{p['lo']:.0f}, {p['hi']:.0f}]",
            ha="center", fontsize=9)
    ax.set_ylim(0, max(his) + 25)
    save(fig, "fig13_energy_bootstrap")
    with (TAB / "fig13_energy_bootstrap.csv").open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["method", "point", "lo", "hi"])
        wr.writerow(["e1", pts[0], los[0], his[0]])
        wr.writerow(["energy", pts[1], los[1], his[1]])
        wr.writerow(["energy_minus_e1", p["point"], p["lo"], p["hi"]])


def fig14_qualitative():
    overlays = sorted((V1 / "qualitative/overlays").glob("*_e1.png"))
    fig, axes = plt.subplots(2, 3, figsize=(11, 7))
    axes = axes.ravel()
    for ax, p in zip(axes, overlays):
        img = plt.imread(p)
        ax.imshow(img)
        ax.set_title(p.stem.replace("_e1", ""), fontsize=9)
        ax.axis("off")
        # also copy individual
        shutil.copy(p, FIG / f"fig14_{p.name}")
    for ax in axes[len(overlays):]:
        ax.axis("off")
    fig.suptitle("Figure 14. Qualitative E1 overlays (green=GT unk; red=known; blue=relabeled unk)")
    save(fig, "fig14_qualitative_panel")


def architecture_diagrams():
    # Fig1 system
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")
    boxes = [
        (0.3, 4.2, 2.2, 1.2, "Input image\n(OI V7 RGB)", "#d6eaf8"),
        (3.0, 4.2, 2.6, 1.2, "Faster R-CNN\nR50-FPN\n(torchvision)", "#fad7a0"),
        (6.2, 4.2, 3.2, 1.2, "Candidate detections\nboxes, scores, labels", "#d5f5e3"),
        (0.3, 2.2, 2.8, 1.4, "RoI features\n+ prototypes\n+ scale/consistency", "#f5b7b1"),
        (3.5, 2.2, 3.0, 1.4, "Method scores\nE1/E2/E4/E5/Energy", "#d7bde2"),
        (6.8, 2.2, 2.6, 1.4, "Known-thr gate\n→ keep known\nor relabel unk", "#f9e79f"),
        (2.5, 0.3, 5.0, 1.2, "Eval: match to unk GT → A-OSE / miss / recall\n(+ exclusive / AUROC / bootstrap)", "#aed6f1"),
    ]
    for x, y, w, h, t, c in boxes:
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02",
                                             facecolor=c, edgecolor="black", linewidth=1))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=9)
    ax.annotate("", xy=(3.0, 4.8), xytext=(2.5, 4.8), arrowprops=dict(arrowstyle="->"))
    ax.annotate("", xy=(6.2, 4.8), xytext=(5.6, 4.8), arrowprops=dict(arrowstyle="->"))
    ax.annotate("", xy=(1.7, 3.6), xytext=(1.7, 4.2), arrowprops=dict(arrowstyle="->"))
    ax.annotate("", xy=(5.0, 2.9), xytext=(3.1, 2.9), arrowprops=dict(arrowstyle="->"))
    ax.annotate("", xy=(6.8, 2.9), xytext=(6.5, 2.9), arrowprops=dict(arrowstyle="->"))
    ax.annotate("", xy=(5.0, 1.5), xytext=(8.1, 2.2), arrowprops=dict(arrowstyle="->"))
    ax.set_title("Figure 1. Implemented VSC-OSOD experimental pipeline (vis≡1; not occlusion-aware)")
    save(fig, "fig01_system_architecture")

    # Fig2 detector
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 3)
    ax.axis("off")
    steps = ["Image", "ResNet-50", "FPN", "RPN", "RoIAlign\n+ heads", "Boxes+\nscores+\nlabels"]
    for i, t in enumerate(steps):
        x = 0.3 + i * 2.0
        ax.add_patch(mpatches.FancyBboxPatch((x, 1.0), 1.7, 1.2, boxstyle="round,pad=0.02",
                                            facecolor="#fad7a0", edgecolor="black"))
        ax.text(x + 0.85, 1.6, t, ha="center", va="center", fontsize=9)
        if i < len(steps) - 1:
            ax.annotate("", xy=(x + 1.9, 1.6), xytext=(x + 1.7, 1.6), arrowprops=dict(arrowstyle="->"))
    ax.set_title("Figure 2. Base detector: torchvision Faster R-CNN ResNet-50-FPN")
    save(fig, "fig02_faster_rcnn")

    # Fig3 decision
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.set_xlim(0, 9)
    ax.set_ylim(0, 5)
    ax.axis("off")
    nodes = [
        (3.2, 4.0, 2.6, 0.7, "Detection with det_score ≥ 0.3"),
        (3.2, 2.9, 2.6, 0.7, "Compute known-confidence s(m)"),
        (0.5, 1.5, 3.0, 0.9, "s(m) ≥ thr → keep\npredicted known label"),
        (5.5, 1.5, 3.0, 0.9, "s(m) < thr → relabel\nas unknown (label=0)"),
        (2.5, 0.3, 4.0, 0.7, "Match to unknown GT → FK / miss / correct-unk"),
    ]
    for x, y, w, h, t in nodes:
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02",
                                             facecolor="#d5f5e3", edgecolor="black"))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=9)
    ax.annotate("", xy=(4.5, 3.6), xytext=(4.5, 4.0), arrowprops=dict(arrowstyle="->"))
    ax.annotate("", xy=(2.0, 2.4), xytext=(4.0, 2.9), arrowprops=dict(arrowstyle="->"))
    ax.annotate("", xy=(7.0, 2.4), xytext=(5.0, 2.9), arrowprops=dict(arrowstyle="->"))
    ax.annotate("", xy=(4.5, 1.0), xytext=(2.0, 1.5), arrowprops=dict(arrowstyle="->"))
    ax.annotate("", xy=(4.5, 1.0), xytext=(7.0, 1.5), arrowprops=dict(arrowstyle="->"))
    ax.set_title("Figure 3. Open-set scoring and decision pipeline")
    save(fig, "fig03_decision_pipeline")

    # Fig4 thr workflow
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.5)
    ax.axis("off")
    steps = [
        (0.3, 3.0, 2.2, 1.0, "1. E1 known-val\nmAP50@thr=0\n= 0.5047"),
        (2.8, 3.0, 2.2, 1.0, "2. Feasible floor\n≥ 0.4547"),
        (5.3, 3.0, 2.2, 1.0, "3. Sweep thr on\nunk-val; min A-OSE\namong feasible"),
        (7.8, 3.0, 1.9, 1.0, "4. Freeze thr"),
        (2.5, 0.8, 5.0, 1.2, "5. Evaluate unk-test once\n(239 img / 379 GT) — no retuning"),
    ]
    for x, y, w, h, t in steps:
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02",
                                             facecolor="#f9e79f", edgecolor="black"))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=8.5)
    for i in range(3):
        x0 = 2.5 + i * 2.5
        ax.annotate("", xy=(x0 + 0.3, 3.5), xytext=(x0, 3.5), arrowprops=dict(arrowstyle="->"))
    ax.annotate("", xy=(5.0, 2.0), xytext=(8.7, 3.0), arrowprops=dict(arrowstyle="->"))
    ax.set_title("Figure 4. Threshold selection and frozen unk-test evaluation")
    save(fig, "fig04_threshold_workflow")

    # Fig15 evidence structure
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")
    layers = [
        (1, 4.8, 8, 0.9, "Locked Tier A correction results\n(matched_compare_test, energy_baseline_corrected, thr_sweep)", "#f5b7b1"),
        (1, 3.5, 8, 0.9, "Dump-only inference (research_improvements/v1/dumps)\n— frozen thr; locked JSON untouched", "#d7bde2"),
        (1, 2.2, 8, 0.9, "Supplementary analyses: exclusive matching, object-level,\ncategory/scale, AUROC, bootstrap, qualitative", "#aed6f1"),
        (1, 0.8, 8, 0.9, "This report (v3): inspection → verification → figures → narrative", "#d5f5e3"),
    ]
    for x, y, w, h, t, c in layers:
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02",
                                             facecolor=c, edgecolor="black"))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=9)
        if y > 1:
            ax.annotate("", xy=(5, y), xytext=(5, y + 0.1), arrowprops=dict(arrowstyle="->"))
    ax.set_title("Figure 15. Research workflow and evidence layers")
    save(fig, "fig15_evidence_workflow")


def main():
    architecture_diagrams()
    fig5_aose_bar()
    fig6_matching()
    fig7_e1_outcomes()
    fig8_confusion()
    fig9_scale()
    fig10_near_far()
    fig11_12_auroc()
    fig13_energy_boot()
    fig14_qualitative()
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
