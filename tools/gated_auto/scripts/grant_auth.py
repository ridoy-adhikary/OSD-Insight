#!/home/sda/Users/temp_user/.conda/envs/ridoy/bin/python
"""Human-only phase grant. Controller overnight loop must never import-call this for auto-grant."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from gated_auto.lib.auth import grant_phase  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True)
    ap.add_argument("--phrase", required=True)
    ap.add_argument("--by", default="human")
    ap.add_argument(
        "--lvis-root",
        default=None,
        help="Required when granting P7 (LVIS frozen transfer)",
    )
    ap.add_argument(
        "--final-test-root",
        default=None,
        help="Required when granting P5 (explicit local unk-final-test dataset root)",
    )
    args = ap.parse_args()
    extra: dict = {}
    if args.phase == "P5":
        if not args.final_test_root:
            print("P5 requires --final-test-root", file=sys.stderr)
            return 2
        extra = {
            "allow_final_test_eval": True,
            "oneshot_final_test": True,
            "final_test_data_root": args.final_test_root,
        }
    if args.phase == "P6":
        # Efficiency — explicitly no LVIS access on this grant
        extra = {
            "allow_lvis_dataset_access": False,
            "allow_p6_without_p5": False,
            "scope_notes": "Efficiency evaluation (ms/image + peak VRAM); no LVIS.",
        }
    if args.phase == "P7":
        if not args.lvis_root:
            print("P7 requires --lvis-root", file=sys.stderr)
            return 2
        extra = {
            "allow_lvis_dataset_access": True,
            "lvis_access_root": args.lvis_root,
            "require_lvis_access_evidence": True,
            "lvis_network_probe_sufficient": False,
            "scope_notes": "LVIS frozen transfer; Door excluded; no recalibration.",
        }
    rec = grant_phase(args.phase, args.phrase, authorized_by=args.by, extra=extra or None)
    print(
        json.dumps(
            {
                "phase": rec["phase"],
                "status": rec["status"],
                "grant_instance_id": rec["grant_instance_id"],
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
