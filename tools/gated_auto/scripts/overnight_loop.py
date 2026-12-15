#!/home/sda/Users/temp_user/.conda/envs/ridoy/bin/python
"""MODE B overnight controller loop entrypoint.

Default: research tasks DISABLED. Does not grant auth. Stays PAUSED_BLOCKED
when next-phase authorization is absent.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # research_tier_b
sys.path.insert(0, str(ROOT))

from gated_auto.lib.overnight import (  # noqa: E402
    DEFAULT_POLL_SECONDS,
    overnight_status,
    overnight_tick,
    run_overnight_loop,
)
from gated_auto.lib.paths import SESSION_MAX_H, SESSION_RESERVE_H  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="MODE B persistent overnight controller")
    ap.add_argument(
        "--poll-seconds",
        type=float,
        default=DEFAULT_POLL_SECONDS,
        help="Seconds between controller ticks (default 60)",
    )
    ap.add_argument(
        "--allow-research",
        action="store_true",
        help="Permit research tasks when auth+prereqs pass (default: OFF)",
    )
    ap.add_argument(
        "--max-hours",
        type=float,
        default=float(SESSION_MAX_H),
        help="Hard session wall-clock max (default 72)",
    )
    ap.add_argument(
        "--reserve-hours",
        type=float,
        default=float(SESSION_RESERVE_H),
        help="Trailing reserve with no research (default 4)",
    )
    ap.add_argument(
        "--max-ticks",
        type=int,
        default=None,
        help="Optional tick cap (validation only)",
    )
    ap.add_argument(
        "--once",
        action="store_true",
        help="Run a single tick and exit (no daemon loop)",
    )
    ap.add_argument(
        "--status",
        action="store_true",
        help="Print overnight process/controller status JSON and exit",
    )
    args = ap.parse_args()

    if args.status:
        print(json.dumps(overnight_status(), indent=2))
        return 0

    if args.once:
        out = overnight_tick(
            allow_research_tasks=bool(args.allow_research),
            max_hours=float(args.max_hours),
            reserve_hours=float(args.reserve_hours),
        )
        print(json.dumps(out, indent=2, default=str))
        return 0

    out = run_overnight_loop(
        poll_seconds=float(args.poll_seconds),
        allow_research_tasks=bool(args.allow_research),
        max_hours=float(args.max_hours),
        reserve_hours=float(args.reserve_hours),
        max_ticks=args.max_ticks,
    )
    print(json.dumps(out, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
