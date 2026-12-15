#!/home/sda/Users/temp_user/.conda/envs/ridoy/bin/python
"""Authorized P3a full experiment entrypoint (requires P3A_AUTHORIZED token)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--auth-token", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--rebuild-cache", action="store_true")
    ap.add_argument("--timing-images", type=int, default=30)
    args = ap.parse_args()

    from implementation.p3a.experiment import run_p3a_full

    out = run_p3a_full(
        device=args.device,
        auth_token=args.auth_token,
        rebuild_cache=args.rebuild_cache,
        timing_images=args.timing_images,
    )
    print(json.dumps({
        "status": out["status"],
        "g1_g4": out["g1_g4"],
        "p3b_eligible": out["p3b_eligible"],
        "rpc": out["stage_a"]["rpc_r24"]["decision"],
        "u_sem": out["stage_a"]["signal_freeze"]["u_sem"],
        "results_path": out.get("results_path"),
        "report_path": out.get("report_path"),
        "elapsed_s": out["elapsed_s"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
