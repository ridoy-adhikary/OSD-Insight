"""Phase research task entrypoints — invoked only after consume + allow_research_tasks."""
from __future__ import annotations

from typing import Any


def run_phase_task(phase: str) -> dict[str, Any]:
    """Dispatch authorized research work by phase id."""
    if phase == "P3a":
        return _run_p3a()
    if phase == "P4":
        return _run_p4()
    if phase == "P5":
        return _run_p5()
    if phase == "P6":
        return _run_p6()
    if phase == "P7":
        return _run_p7()
    raise RuntimeError(
        f"Research task for {phase} is disabled until separate Auto Mode / phase authorization"
    )


def _ensure_paths() -> None:
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[3]
    tb = root / "research_tier_b"
    if str(tb) not in sys.path:
        sys.path.insert(0, str(tb))
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


def _run_p3a() -> dict[str, Any]:
    _ensure_paths()
    from implementation.p3a.runner import P3aRunner

    token = "P3A_AUTHORIZED:MODE_B_CONTROLLER"
    runner = P3aRunner(require_auth_token=token)
    out = runner.run(mode="full", device="cuda:0", rebuild_cache=False, timing_images=30)
    if out.get("status") != "FULL_OK":
        raise RuntimeError(f"P3a full experiment failed: {out.get('status')}")
    return out


def _run_p4() -> dict[str, Any]:
    """Full P4 — only when controller has consumed a real P4 grant."""
    _ensure_paths()
    from implementation.p4.runner import P4Runner

    return P4Runner(require_auth_token="P4_AUTHORIZED:MODE_B_CONTROLLER").run(
        mode="full", require_gpu=False, write_freeze=True
    )


def _run_p5() -> dict[str, Any]:
    _ensure_paths()
    from gated_auto.lib.auth import load_auth
    from implementation.p5.runner import P5Runner

    rec = load_auth("P5")
    allow = bool(rec.get("allow_final_test_eval") is True)
    oneshot = bool(rec.get("oneshot_final_test") is True)
    if not allow or not oneshot:
        raise PermissionError("P5 auth missing allow_final_test_eval/oneshot_final_test")
    # Explicit root from grant only — never invent a default final-test path.
    root = rec.get("final_test_data_root")
    if not root:
        raise PermissionError(
            "P5 auth missing final_test_data_root (explicit validated dataset root required)"
        )
    return P5Runner(require_auth_token="P5_AUTHORIZED:MODE_B_CONTROLLER").run(
        mode="full",
        freeze_exists=True,
        p5_unlocked=True,
        allow_final_test_eval=allow,
        oneshot_final_test=oneshot,
        require_gpu=True,
        device="cuda:0",
        final_test_root=root,
        auth_final_test_root=root,
        allow_live_inference=True,
    )


def _run_p6() -> dict[str, Any]:
    """P6 efficiency (R2.2.1) — no LVIS."""
    _ensure_paths()
    from implementation.p6.runner import P6Runner

    return P6Runner(require_auth_token="P6_AUTHORIZED:MODE_B_CONTROLLER").run(
        mode="full", require_gpu=True, device="cuda:0"
    )


def _run_p7() -> dict[str, Any]:
    """P7 LVIS — read allow/root from consumed P7 auth (fail-closed if missing)."""
    _ensure_paths()
    from gated_auto.lib.auth import load_auth
    from implementation.p7.runner import P7Runner

    rec = load_auth("P7")
    return P7Runner(require_auth_token="P7_AUTHORIZED:MODE_B_CONTROLLER").run(
        mode="full",
        allow_lvis=bool(rec.get("allow_lvis_dataset_access") is True),
        lvis_root=rec.get("lvis_access_root"),
        require_gpu=True,
        device="cuda:0",
    )
