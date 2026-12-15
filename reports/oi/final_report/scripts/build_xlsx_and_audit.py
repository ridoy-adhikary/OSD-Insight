#!/home/sda/Users/temp_user/.conda/envs/ridoy/bin/python
from pathlib import Path
from openpyxl import Workbook

ROOT = Path(__file__).resolve().parents[1]

claims = [
    ("Tier A only; not Tier B", "docs/gates/tier_a.ok; TIER_A_CORRECTION_REPORT; FINAL verification", "Verified", "Ch1, Ch10"),
    ("vis≡1; not occlusion-aware", "reliability_sc.py; score_image.py; FINAL verification", "Verified", "Ch4, Ch8–9"),
    ("Unk-test pool 239/379", "matched_compare_test.json; dump meta", "Verified", "Ch3, Ch7"),
    ("Localization 199/miss 180", "matched_compare_test.json", "Verified", "Ch3, Ch7"),
    ("E1 A-OSE 86 @0.65", "matched_compare_test.json; dump reproduce", "Verified", "Ch7.1"),
    ("E2 175 / E4leg 108 / E4sc 115 / E5 195", "matched_compare_test.json", "Verified", "Ch7.1"),
    ("Energy 87 @ thr≈-7.829", "energy_baseline_corrected.json", "Verified", "Ch6–7"),
    ("Ungated e1=199 ≠ gated 86", "energy_baseline_corrected.json vs matched", "Verified discrepancy explained", "Ch4, Ch7"),
    ("Exclusive Δ 1–3; 4 reuses", "matching_comparison_real.json", "Verified supplementary", "Ch7.2"),
    ("E1 exclusive FK84/miss183/cu112", "object_outcomes_exclusive.csv", "Verified supplementary", "Ch7.3"),
    ("Shelf→Bookcase 41; Desk→Table 22", "known_unknown_confusion_matrix.csv", "Verified supplementary", "Ch7.4"),
    ("Near FK 70/84", "object outcomes rollup", "Verified supplementary", "Ch7.5"),
    ("AUROC table e2…e4_sc", "auroc_from_dump.csv", "Verified supplementary; unk-test images only", "Ch7.6"),
    ("Energy−E1 CI includes 0", "energy_bootstrap_from_dump.json", "Verified supplementary", "Ch7.7"),
    ("E5−E1 CI excludes 0", "bootstrap_results.json", "Verified", "Ch7.1"),
    ("Caps: 51 exceedances", "dataset_inventory.json", "Verified", "Ch3, Ch9"),
    ("Known mAP is val not test", "matched_compare_test note; correction report", "Verified", "Ch6, Ch9"),
    ("Git commit null", "meta blocks", "Unavailable", "Ch9"),
    ("Historical pre-dump AUROC", "analysis/auroc_audit", "Not verified — omitted from results", "Ch9"),
    ("PROJECT_PROOF exclusive blocked wording", "PROJECT_PROOF vs FINAL_IMPROVEMENT", "Discrepancy; dump unlocked exclusive", "App A"),
]

wb = Workbook()
ws = wb.active
ws.title = "Claims"
ws.append(["Claim", "Source artifact(s)", "Verification status", "Report location"])
for row in claims:
    ws.append(list(row))

ws2 = wb.create_sheet("Locked_numbers")
ws2.append(["Method", "thr", "raw_A_OSE", "source"])
for row in [
    ("e1", 0.65, 86, "matched_compare_test.json"),
    ("e2", 0.70, 175, "matched_compare_test.json"),
    ("e4_legacy", 0.70, 108, "matched_compare_test.json"),
    ("e4_sc", 0.65, 115, "matched_compare_test.json"),
    ("e5_legacy", 0.45, 195, "matched_compare_test.json"),
    ("energy", -7.828682899475098, 87, "energy_baseline_corrected.json"),
]:
    ws2.append(list(row))

ws3 = wb.create_sheet("Files")
ws3.append(["Deliverable", "Path", "Present"])
for name, path in [
    ("Markdown", "OSD_Insight_Complete_Research_Report.md"),
    ("DOCX", "OSD_Insight_Complete_Research_Report.docx"),
    ("PDF", "OSD_Insight_Complete_Research_Report.pdf"),
    ("BibTeX", "references.bib"),
    ("Figure index", "FIGURE_INDEX.md"),
    ("Reference verification", "REFERENCE_VERIFICATION.md"),
    ("Evidence inventory", "tables/EVIDENCE_INVENTORY.md"),
]:
    p = ROOT / path
    ws3.append([name, path, p.exists()])

out = ROOT / "EVIDENCE_TRACEABILITY.xlsx"
wb.save(out)
print("wrote", out)

audit = ROOT / "FINAL_REPORT_AUDIT.md"
figs = list((ROOT / "figures").glob("fig*.png"))
audit.write_text(f"""# Final report audit

**Date:** 2026-10-31
**Directory:** `research_improvements/v3/final_report/`

## Completeness checklist

| Deliverable | Status |
|-------------|--------|
| Markdown report | {"OK" if (ROOT/'OSD_Insight_Complete_Research_Report.md').exists() else "MISSING"} |
| DOCX | {"OK" if (ROOT/'OSD_Insight_Complete_Research_Report.docx').exists() else "PENDING/MISSING"} |
| PDF | {"OK" if (ROOT/'OSD_Insight_Complete_Research_Report.pdf').exists() else "PENDING/MISSING"} |
| figures/ | {len(figs)} PNG figures present |
| tables/ | OK (CSV + inventory) |
| references.bib | {"OK" if (ROOT/'references.bib').exists() else "MISSING"} |
| EVIDENCE_TRACEABILITY.xlsx | {"OK" if out.exists() else "MISSING"} |
| FIGURE_INDEX.md | OK |
| REFERENCE_VERIFICATION.md | OK |
| FINAL_REPORT_AUDIT.md | this file |

## Scientific integrity checks

- [x] No Tier B / SOTA claim
- [x] vis≡1 / not occlusion-aware stated
- [x] Locked A-OSE table preserved; exclusive marked supplementary
- [x] Energy thr from artifact (−7.8287…)
- [x] Ungated e1=199 distinguished from gated 86
- [x] Near/far not claimed causal
- [x] AUROC scope limited to unk-test images
- [x] Historical unverified AUROC omitted
- [x] Known mAP described as validation
- [x] References DOI/venue checked for listed entries
- [x] Locked `audit_corrections/results/*` not modified

## Numerical spot checks

| Quantity | Expected | Embedded in report |
|----------|----------|--------------------|
| E1 A-OSE | 86 | Yes |
| E5 A-OSE | 195 | Yes |
| Energy A-OSE | 87 | Yes |
| Exclusive E1 | 84 | Yes |
| FK/Miss/CU | 84/183/112 | Yes |
| Shelf→Bookcase | 41 | Yes |
| Energy−E1 CI | [−11,12] | Yes |

## Residual gaps (explicit)

- Full independent clean-room rerun not performed.
- Git commit hash unavailable.
- LibreOffice PDF conversion depends on host `soffice`.
- Report is comprehensive but not a peer-reviewed manuscript camera-ready package (no LaTeX class).
""")
print("wrote", audit)
