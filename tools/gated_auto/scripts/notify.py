#!/home/sda/Users/temp_user/.conda/envs/ridoy/bin/python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from gated_auto.lib.audit import notify  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--event", required=True)
    ap.add_argument("--message", default="")
    args = ap.parse_args()
    notify(args.event, message=args.message)
    print("ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
