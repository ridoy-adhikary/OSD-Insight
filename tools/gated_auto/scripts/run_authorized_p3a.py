#!/home/sda/Users/temp_user/.conda/envs/ridoy/bin/python
"""Grant-consume-run-close P3a under MODE B. Does not grant/consume later phases."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
PROJECT = ROOT.parent
sys.path.insert(0, str(PROJECT))

from gated_auto.lib.auth import grant_phase, load_auth, verify_manifest_digest  # noqa: E402
from gated_auto.lib.controller_core import (  # noqa: E402
    ControllerLock,
    complete_phase_for_test,
    handle_p3b_gates,
    preflight_or_stop,
    try_enter_phase,
)
from gated_auto.lib.boundary import evaluate_boundary  # noqa: E402
from gated_auto.lib.state import load_state, save_state, set_mode  # noqa: E402
from gated_auto.lib.tier_a import verify_hashes  # noqa: E402
from gated_auto.lib.audit import audit  # noqa: E402


PHRASE = (
    "I authorize P3a — Core Experiments under the approved R2.2.1 protocol "
    "and MODE B controller. P3a execution is now authorized."
)


def main() -> int:
    with ControllerLock():
        ok, reason = preflight_or_stop()
        if not ok:
            print(json.dumps({"ok": False, "preflight": reason}))
            return 2
        hok, hn, _ = verify_hashes()
        if hok != hn:
            print(json.dumps({"ok": False, "tier_a": f"{hok}/{hn}"}))
            return 2
        if not verify_manifest_digest():
            print(json.dumps({"ok": False, "reason": "MANIFEST_DIGEST_BAD"}))
            return 2

        # Grant P3a only
        rec = load_auth("P3a")
        if rec.get("status") == "UNAUTHORIZED":
            grant_phase(
                "P3a",
                PHRASE,
                authorized_by="human:user",
                extra={
                    "scope_notes": (
                        "Stage A unk-dev + known-val AP; Stage B final thr on unk-val; "
                        "no FREEZE; no final-test; no P3b–P7; exclude ImageIDs "
                        "9be86e627afe9f7b, a52964795b0e2475; eps=0.05."
                    ),
                    "runtime_ceiling_hours": 20,
                    "forbid": [
                        "unk-final-test",
                        "FREEZE.json write",
                        "P3b",
                        "P4",
                        "P5",
                        "P6",
                        "P7",
                        "Tier A edits",
                    ],
                },
            )
        elif rec.get("status") not in {"AUTHORIZED"}:
            print(json.dumps({"ok": False, "reason": f"P3a status {rec.get('status')}"}))
            return 2

        audit("P3A_EXECUTION_START", phase="P3a")
        entered = try_enter_phase("P3a", allow_research_tasks=True)
        if not entered.get("ok"):
            print(json.dumps(entered, indent=2))
            return 3

        task = entered.get("task") or {}
        exp = (task.get("result") or task).get("experiment") if isinstance(task, dict) else {}
        # run_audited_task may nest differently
        if not exp and isinstance(task, dict):
            exp = task.get("experiment") or {}
            if not exp and task.get("result"):
                exp = task["result"].get("experiment") or task["result"]

        # Load gates from results file if needed
        results_path = PROJECT / "research_tier_b" / "experiments" / "p3a" / "P3A_RESULTS.json"
        g1_g4 = {"G1": False, "G2": False, "G3": False, "G4": False}
        if results_path.exists():
            payload = json.loads(results_path.read_text(encoding="utf-8"))
            g1_g4 = payload.get("g1_g4") or g1_g4

        closed = complete_phase_for_test("P3a", g1_g4=g1_g4)
        # Explicit P3b gate handling; never grant later phases
        p3b_out = handle_p3b_gates(g1_g4)
        st = load_state()
        boundary = evaluate_boundary(st)
        # Force pause at boundary without entering anything
        set_mode(
            st,
            "PAUSED_BLOCKED",
            last_outcome="P3A_COMPLETE_BOUNDARY_STOP",
            stop_reason="Awaiting explicit next-phase authorization; P3a closed",
        )
        st["active_phase"] = None
        st["grant_instance_id"] = None
        st["active_task_id"] = None
        save_state(st)
        audit(
            "P3A_BOUNDARY_STOP",
            phase="P3a",
            next=boundary.get("next"),
            p3b=p3b_out.get("outcome"),
            g1_g4=g1_g4,
        )

        # Confirm later auths untouched
        later = {p: load_auth(p).get("status") for p in ("P3b", "P4", "P5", "P6", "P7")}
        summary = {
            "ok": True,
            "entered": entered.get("outcome"),
            "closed_boundary": closed.get("outcome") if isinstance(closed, dict) else closed,
            "p3b_gate_outcome": p3b_out.get("outcome"),
            "g1_g4": g1_g4,
            "boundary_next": boundary.get("next"),
            "later_auth_status": later,
            "results": str(results_path.relative_to(PROJECT)) if results_path.exists() else None,
        }
        print(json.dumps(summary, indent=2))
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
