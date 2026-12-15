#!/home/sda/Users/temp_user/.conda/envs/ridoy/bin/python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from gated_auto.lib.auth import revoke_phase  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True)
    args = ap.parse_args()
    rec = revoke_phase(args.phase)
    print(json.dumps({"phase": rec["phase"], "status": rec["status"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
