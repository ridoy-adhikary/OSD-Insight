#!/home/sda/Users/temp_user/.conda/envs/ridoy/bin/python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from gated_auto.lib.auth import validate_authorized_for_entry  # noqa: E402
from gated_auto.lib.paths import PHASES, SPECIAL_GRANTS  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default=None)
    args = ap.parse_args()
    phases = [args.phase] if args.phase else PHASES + SPECIAL_GRANTS
    overall = True
    for p in phases:
        ok, reason, rec = validate_authorized_for_entry(p)
        print(json.dumps({"phase": p, "ok": ok, "reason": reason, "status": (rec or {}).get("status")}))
        # UNAUTHORIZED is expected default; only fail if phase was requested and should be valid
        if args.phase and not ok:
            overall = False
    return 0 if overall else 2


if __name__ == "__main__":
    raise SystemExit(main())
