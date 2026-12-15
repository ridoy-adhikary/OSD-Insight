"""Authorized P3a full experiment (R2.2.1 Stage A + Stage B thr; no FREEZE; no final-test)."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import torch

from implementation.data.splits import load_protocol_constants
from implementation.eval.firewall import assert_final_test_blocked, assert_no_final_test_class_names
from implementation.p3a.cache import (
    DEFAULT_CACHE_DIR,
    build_known_val_cache,
    build_unk_cache,
    measure_rpc_timing,
)
from implementation.p3a.dev_data import assert_dev_pool_safe, unk_dev_class_names
from implementation.p3a.gates import gates_all_pass
from implementation.p3a.offline_eval import (
    compute_m0,
    energy_grid_from_cache,
    evaluate_gates,
    load_cache,
    rpc_keep_drop_decision,
    sweep_c2,
    sweep_e1,
    sweep_energy,
)
PROJECT_ROOT = Path(__file__).resolve().parents[3]
OUT_ROOT = PROJECT_ROOT / "experiments" / "phases" / "p3a"
REPORTS = PROJECT_ROOT / "reports" / "phases"

E1_GRID = [i / 20.0 for i in range(0, 20)]  # 0.0 .. 0.95
PROTOCOL_PATH = PROJECT_ROOT / "docs" / "protocol" / "PROTOCOL_R2.2.1.md"
DESIGN_PATH = PROJECT_ROOT / "docs" / "protocol" / "research_plan" / "GATED_AUTO_MODE_CONTROLLER_DESIGN.md"
EXPECTED_PROTOCOL = "65b0366f83b1d32b89d16e95125a167c4aa452c077e400543c9eddc47ce4e9a2"
EXPECTED_DESIGN = "cd0a43f17f387ef59a43cbae576e79182e4eb5a45be54720e0ca455421d9eaba"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def verify_protocol_digests() -> dict[str, Any]:
    p = sha256_file(PROTOCOL_PATH)
    d = sha256_file(DESIGN_PATH)
    ok = p == EXPECTED_PROTOCOL and d == EXPECTED_DESIGN
    return {
        "ok": ok,
        "protocol_sha256": p,
        "protocol_expected": EXPECTED_PROTOCOL,
        "design_sha256": d,
        "design_expected": EXPECTED_DESIGN,
    }


def _strip_tensors(sel: dict) -> dict:
    return {k: v for k, v in sel.items() if not isinstance(v, torch.Tensor)}


def run_p3a_full(
    *,
    device: str | None = None,
    auth_token: str,
    cache_dir: Path | None = None,
    rebuild_cache: bool = False,
    timing_images: int = 30,
) -> dict[str, Any]:
    if not str(auth_token).startswith("P3A_AUTHORIZED:"):
        raise PermissionError("missing P3A_AUTHORIZED token")

    dig = verify_protocol_digests()
    if not dig["ok"]:
        raise RuntimeError(f"protocol digest mismatch: {dig}")

    assert_no_final_test_class_names(unk_dev_class_names(), context="p3a.experiment")
    from implementation.eval.firewall import FinalTestBlockedError

    try:
        assert_final_test_blocked(freeze_exists=False, p5_unlocked=False, context="p3a.experiment")
        raise RuntimeError("final-test firewall failed to block")
    except FinalTestBlockedError:
        pass  # expected: final-test remains blocked during P3a
    from implementation.data.splits import load_class_roles

    roles = load_class_roles()
    assert_no_final_test_class_names(roles["unknown_val"], context="unknown_val")
    pool_info = assert_dev_pool_safe()

    if device is None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("P3a full requires CUDA (ridoy host GPU)")

    consts = load_protocol_constants()
    det_thr = float(consts["det_thr"])
    eps = float(consts["ap_epsilon"])
    cache_dir = Path(cache_dir or DEFAULT_CACHE_DIR)
    cache_dir.mkdir(parents=True, exist_ok=True)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    paths = {
        "unk_dev": cache_dir / "unk_dev_rpc.pt",
        "unk_val": cache_dir / "unk_val_rpc.pt",
        "known_val": cache_dir / "known_val_rpc.pt",
    }

    t_run0 = time.perf_counter()
    cache_meta: dict[str, Any] = {}

    # --- GPU caches ---
    if rebuild_cache or not paths["unk_dev"].exists():
        cache_meta["unk_dev"] = build_unk_cache("unk-dev", paths["unk_dev"], device=dev, compute_rpc=True)
    else:
        cache_meta["unk_dev"] = json.loads(paths["unk_dev"].with_suffix(".meta.json").read_text())
    if rebuild_cache or not paths["unk_val"].exists():
        cache_meta["unk_val"] = build_unk_cache("unk-val", paths["unk_val"], device=dev, compute_rpc=True)
    else:
        cache_meta["unk_val"] = json.loads(paths["unk_val"].with_suffix(".meta.json").read_text())
    if rebuild_cache or not paths["known_val"].exists():
        cache_meta["known_val"] = build_known_val_cache(paths["known_val"], device=dev, compute_rpc=True)
    else:
        cache_meta["known_val"] = json.loads(paths["known_val"].with_suffix(".meta.json").read_text())

    timing = measure_rpc_timing(device=dev, n_images=timing_images)

    unk_dev = load_cache(paths["unk_dev"])["rows"]
    unk_val = load_cache(paths["unk_val"])["rows"]
    known = load_cache(paths["known_val"])["rows"]

    m0 = compute_m0(known, det_thr)
    e_grid = energy_grid_from_cache(unk_dev, n=25)

    # ========== STAGE A (unk-dev) ==========
    stage_a: dict[str, Any] = {"split": "unk-dev", "m0": m0, "eps": eps, "det_thr": det_thr}

    e1_a = sweep_e1(unk_dev, known, m0=m0, eps=eps, grid=E1_GRID, det_thr=det_thr)
    energy_a = sweep_energy(unk_dev, known, m0=m0, eps=eps, grid=e_grid, det_thr=det_thr)
    stage_a["e1_provisional"] = _strip_tensors(e1_a)
    stage_a["energy_provisional"] = _strip_tensors(energy_a)

    # Margin vs entropy for C2-full
    c2_margin = sweep_c2(
        unk_dev, known, method="c2_full", u_sem_mode="margin", m0=m0, eps=eps, det_thr=det_thr
    )
    c2_entropy = sweep_c2(
        unk_dev, known, method="c2_full", u_sem_mode="entropy", m0=m0, eps=eps, det_thr=det_thr
    )
    # Prefer lower A-OSE among feasible; tie → margin (M1 default)
    def _better(a, b):
        af, bf = a.get("feasible"), b.get("feasible")
        if af and not bf:
            return a
        if bf and not af:
            return b
        if a["a_ose_raw"] != b["a_ose_raw"]:
            return a if a["a_ose_raw"] < b["a_ose_raw"] else b
        return a  # margin first arg wins ties

    # ensure margin is first for tie
    chosen_u = "margin" if _better(c2_margin, c2_entropy) is c2_margin else "entropy"
    stage_a["u_sem_compare"] = {
        "margin": _strip_tensors(c2_margin),
        "entropy": _strip_tensors(c2_entropy),
        "selected": chosen_u,
        "rule": "min_feasible_a_ose_then_margin_default_M1",
    }
    u_sem_mode = chosen_u
    c2_full_a = c2_margin if u_sem_mode == "margin" else c2_entropy
    print(f"[p3a] selected u_sem={u_sem_mode}; sweeping c2_nor + ablations", flush=True)
    c2_nor_a = sweep_c2(
        unk_dev, known, method="c2_nor", u_sem_mode=u_sem_mode, m0=m0, eps=eps, det_thr=det_thr
    )
    stage_a["c2_full_provisional"] = _strip_tensors(c2_full_a)
    stage_a["c2_nor_provisional"] = _strip_tensors(c2_nor_a)

    rpc_dec = rpc_keep_drop_decision(
        a_full=c2_full_a, a_nor=c2_nor_a, a_e1=e1_a, a_energy=energy_a, timing=timing
    )
    stage_a["rpc_r24"] = rpc_dec
    use_rpc = bool(rpc_dec["retain"])

    # Ablations at Stage A (unk-dev)
    abl = {}
    for name in ("abl_d", "abl_u", "abl_r", "abl_du", "abl_dr", "abl_ur"):
        abl[name] = _strip_tensors(
            sweep_c2(unk_dev, known, method=name, u_sem_mode=u_sem_mode, m0=m0, eps=eps, det_thr=det_thr)
        )
    abl["c2_full"] = _strip_tensors(c2_full_a)
    abl["c2_nor"] = _strip_tensors(c2_nor_a)
    stage_a["ablations"] = abl

    # Primary C2 after R2.4
    c2_primary_method = "c2_full" if use_rpc else "c2_nor"
    c2_primary_a = c2_full_a if use_rpc else c2_nor_a
    stage_a["c2_primary_method"] = c2_primary_method
    stage_a["c2_primary_provisional"] = _strip_tensors(c2_primary_a)

    gates = evaluate_gates(
        c2_sel=c2_primary_a,
        a_e1=e1_a,
        a_energy=energy_a,
        abl_d=abl["abl_d"],
        abl_du=abl["abl_du"],
        unk_dev_rows=unk_dev,
        u_sem_mode=u_sem_mode,
        det_thr=det_thr,
        eps=eps,
        m0=m0,
    )
    stage_a["gates"] = gates
    stage_a["signal_freeze"] = {
        "u_sem": u_sem_mode,
        "rpc_decision": rpc_dec["decision"],
        "use_rpc": use_rpc,
        "c2_primary_method": c2_primary_method,
        "note": "Provisional tau discarded after Stage A; not FREEZE thr",
    }
    stage_a["provisional_tau_discarded"] = True

    # ========== STAGE B (unk-val) — final thr only; no signal re-selection ==========
    e_grid_b = energy_grid_from_cache(unk_val, n=25)
    stage_b: dict[str, Any] = {
        "split": "unk-val",
        "m0": m0,
        "eps": eps,
        "det_thr": det_thr,
        "frozen_u_sem": u_sem_mode,
        "frozen_use_rpc": use_rpc,
        "note": "Independent re-selection; do not copy Stage A tau; FREEZE deferred to P4",
    }
    e1_b = sweep_e1(unk_val, known, m0=m0, eps=eps, grid=E1_GRID, det_thr=det_thr)
    energy_b = sweep_energy(unk_val, known, m0=m0, eps=eps, grid=e_grid_b, det_thr=det_thr)
    c2_b = sweep_c2(
        unk_val,
        known,
        method=c2_primary_method,
        u_sem_mode=u_sem_mode,
        m0=m0,
        eps=eps,
        det_thr=det_thr,
    )
    stage_b["e1_final"] = _strip_tensors(e1_b)
    stage_b["energy_final"] = _strip_tensors(energy_b)
    stage_b["c2_final"] = _strip_tensors(c2_b)

    elapsed = time.perf_counter() - t_run0
    artifact_paths = {
        "unk_dev_cache": str(paths["unk_dev"].relative_to(PROJECT_ROOT)),
        "unk_val_cache": str(paths["unk_val"].relative_to(PROJECT_ROOT)),
        "known_val_cache": str(paths["known_val"].relative_to(PROJECT_ROOT)),
    }
    hashes = {k: sha256_file(PROJECT_ROOT / v) for k, v in artifact_paths.items()}

    result = {
        "protocol": "R2.2.1",
        "phase": "P3a",
        "status": "COMPLETE",
        "seed": 0,
        "device": str(dev),
        "protocol_digests": dig,
        "dev_pool": pool_info,
        "cache_meta": cache_meta,
        "rpc_timing": timing,
        "stage_a": stage_a,
        "stage_b": stage_b,
        "g1_g4": {k: gates[k] for k in ("G1", "G2", "G3", "G4")},
        "g1_g4_all_pass": gates_all_pass(gates),
        "p3b_eligible": bool(gates_all_pass(gates)),
        "freeze_written": False,
        "final_test_accessed": False,
        "elapsed_s": elapsed,
        "artifact_paths": artifact_paths,
        "artifact_sha256": hashes,
        "checkpoints": {
            "e1": sha256_file(PROJECT_ROOT / "checkpoints" / "e1_baseline.pt"),
            "prototypes_roi": sha256_file(
                PROJECT_ROOT / "experiments" / "oi" / "e2_semantic" / "known_prototypes_roi.pt"
            ),
        },
    }

    out_json = OUT_ROOT / "P3A_RESULTS.json"
    report_path = REPORTS / "PHASE_P3A_EXPERIMENT_REPORT.md"
    hash_path = REPORTS / "P3A_ARTIFACT_HASHES.txt"
    result["results_path"] = str(out_json.relative_to(PROJECT_ROOT))
    result["report_path"] = str(report_path.relative_to(PROJECT_ROOT))
    result["hash_manifest"] = str(hash_path.relative_to(PROJECT_ROOT))

    # Write results first (without report/result self-hashes), then report + hash manifest.
    write_json(out_json, result)
    result["results_sha256"] = sha256_file(out_json)

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(_format_report(result), encoding="utf-8")
    result["report_sha256"] = sha256_file(report_path)

    hash_lines = [
        f"{sha256_file(out_json)}  {out_json.relative_to(PROJECT_ROOT)}",
        f"{sha256_file(report_path)}  {report_path.relative_to(PROJECT_ROOT)}",
        f"{sha256_file(paths['unk_dev'])}  {paths['unk_dev'].relative_to(PROJECT_ROOT)}",
        f"{sha256_file(paths['unk_val'])}  {paths['unk_val'].relative_to(PROJECT_ROOT)}",
        f"{sha256_file(paths['known_val'])}  {paths['known_val'].relative_to(PROJECT_ROOT)}",
    ]
    hash_path.write_text("\n".join(hash_lines) + "\n", encoding="utf-8")
    # Refresh JSON with sha fields (paths already set)
    write_json(out_json, result)
    result["results_sha256"] = sha256_file(out_json)
    return result


def _format_report(r: dict) -> str:
    sa = r["stage_a"]
    sb = r["stage_b"]
    g = sa["gates"]
    rpc = sa["rpc_r24"]
    lines = [
        "# P3a Core Experiments Report (R2.2.1 / MODE B)",
        "",
        f"**Status:** {r['status']}  ",
        f"**Device:** `{r['device']}`  ",
        f"**Seed:** {r['seed']}  ",
        f"**Elapsed:** {r['elapsed_s']:.1f}s  ",
        f"**FREEZE written:** {r['freeze_written']}  ",
        f"**Final-test accessed:** {r['final_test_accessed']}  ",
        "",
        "## Digests / integrity",
        f"- Protocol sha256: `{r['protocol_digests']['protocol_sha256']}` (ok={r['protocol_digests']['ok']})",
        f"- Design sha256: `{r['protocol_digests']['design_sha256']}`",
        f"- E1 ckpt: `{r['checkpoints']['e1']}`",
        f"- Prototypes ROI: `{r['checkpoints']['prototypes_roi']}`",
        "",
        "## Stage A (unk-dev) — provisional",
        f"- m0 (E1 τ=0 known-val mAP50): **{sa['m0']:.4f}**  ε={sa['eps']}",
        f"- E1 provisional: τd={sa['e1_provisional'].get('tau_d')} A-OSE={sa['e1_provisional']['a_ose_raw']} "
        f"AP={sa['e1_provisional']['known_mAP50']:.4f} feasible={sa['e1_provisional']['feasible']}",
        f"- Energy provisional: τE={sa['energy_provisional'].get('tau_e')} A-OSE={sa['energy_provisional']['a_ose_raw']} "
        f"AP={sa['energy_provisional']['known_mAP50']:.4f} feasible={sa['energy_provisional']['feasible']}",
        f"- u_sem selected: **{sa['u_sem_compare']['selected']}** "
        f"(margin A-OSE={sa['u_sem_compare']['margin']['a_ose_raw']}, "
        f"entropy A-OSE={sa['u_sem_compare']['entropy']['a_ose_raw']})",
        f"- C2 primary ({sa['c2_primary_method']}): {sa['c2_primary_provisional']}",
        "",
        "## R2.4 r_pc keep/drop",
        f"- **Decision: {rpc['decision']}** (retain={rpc['retain']})",
        f"- A_full={rpc['A_full']} A_nor={rpc['A_nor']} A0={rpc['A0']} Δ={rpc['delta']}",
        f"- T_full/T_nor={rpc['T_full_over_T_nor']:.3f} time_ok={rpc['time_ok']}",
        f"- Timing detail: {json.dumps(rpc['timing'])}",
        "",
        "## Ablations (Stage A best under AP floor)",
    ]
    for k, v in sa["ablations"].items():
        lines.append(
            f"- `{k}`: A-OSE={v['a_ose_raw']} AP={v['known_mAP50']:.4f} feasible={v['feasible']} "
            f"τ=({v.get('tau_d')},{v.get('tau_s')},{v.get('tau_r')})"
        )
    lines += [
        "",
        "## G1–G4 (R1.6)",
        f"- G1={g['G1']} G2={g['G2']} G3={g['G3']} G4={g['G4']} all_pass={g['all_pass']}",
        f"- Details: {json.dumps(g['details'])}",
        f"- P3b eligible: **{r['p3b_eligible']}** (not entered / not granted)",
        "",
        "## Stage B (unk-val) — final thr records (FREEZE deferred)",
        f"- E1 final: {sb['e1_final']}",
        f"- Energy final: {sb['energy_final']}",
        f"- C2 final: {sb['c2_final']}",
        "",
        "## Artifacts",
        f"- Results: `{r.get('results_path')}` sha256=`{r.get('results_sha256')}`",
        f"- Hash manifest: `{r.get('hash_manifest')}`",
        "",
        "## Boundary",
        "- P3a complete; stop. Do not enter P3b–P7 without new explicit authorization.",
        "- Provisional Stage A τ discarded; Stage B τ recorded but FREEZE.json not written.",
        "",
    ]
    return "\n".join(lines) + "\n"
