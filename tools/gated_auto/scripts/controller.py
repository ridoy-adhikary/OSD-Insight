#!/home/sda/Users/temp_user/.conda/envs/ridoy/bin/python
"""MODE B Gated Auto controller CLI. Does not auto-grant. Research tasks off by default."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # research_tier_b
sys.path.insert(0, str(ROOT))

from gated_auto.lib.bootstrap import bootstrap_unauthorized  # noqa: E402
from gated_auto.lib.controller_core import (  # noqa: E402
    ControllerLock,
    ensure_idle_unauthorized_state,
    evaluate_and_transition,
    preflight_or_stop,
    recover,
)
from gated_auto.lib.state import load_state  # noqa: E402
from gated_auto.lib.tier_a import apply_os_readonly, verify_hashes, verify_os_readonly  # noqa: E402
from gated_auto.lib.auth import load_auth  # noqa: E402
from gated_auto.lib.paths import PHASES, SPECIAL_GRANTS  # noqa: E402
from gated_auto.lib.gpu_monitor import append_sample  # noqa: E402
from gated_auto.lib.overnight import overnight_status, overnight_tick  # noqa: E402


def cmd_init(_: argparse.Namespace) -> int:
    bootstrap_unauthorized()
    ensure_idle_unauthorized_state()
    print("initialized: all phases UNAUTHORIZED; mode IDLE")
    return 0


def cmd_status(_: argparse.Namespace) -> int:
    st = load_state()
    print(json.dumps(st, indent=2))
    for p in PHASES + SPECIAL_GRANTS:
        try:
            rec = load_auth(p)
            print(f"auth {p}: {rec.get('status')}")
        except FileNotFoundError:
            print(f"auth {p}: MISSING")
    return 0


def cmd_protect(_: argparse.Namespace) -> int:
    ok, err = apply_os_readonly()
    print("os_protect_ok", ok)
    if err:
        print("errors_sample", err[:10])
    vok, vn, vbad = verify_os_readonly()
    print(f"verify_readonly {vok}/{vn}")
    return 0 if ok and vok == vn else 2


def cmd_verify_tier_a(_: argparse.Namespace) -> int:
    ok, n, bad = verify_hashes()
    print(f"hashes {ok}/{n}")
    if bad:
        print(bad[:5])
    vok, vn, _ = verify_os_readonly()
    print(f"readonly {vok}/{vn}")
    return 0 if ok == n else 2


def cmd_preflight(_: argparse.Namespace) -> int:
    ok, reason = preflight_or_stop()
    print(reason)
    return 0 if ok else 2


def cmd_recover(_: argparse.Namespace) -> int:
    with ControllerLock():
        print(json.dumps(recover(), indent=2))
    return 0


def cmd_eval_boundary(_: argparse.Namespace) -> int:
    """Evaluate next boundary without entering research or mutating grants.

    Does not auto-enter phases. Leaves mode IDLE unless already RUNNING.
    """
    from gated_auto.lib.boundary import evaluate_boundary
    from gated_auto.lib.state import load_state

    with ControllerLock():
        st = load_state()
        out = evaluate_boundary(st)
        # Never auto-enter from this CLI; report only.
        print(json.dumps(out, indent=2))
    return 0


def cmd_idle(_: argparse.Namespace) -> int:
    ensure_idle_unauthorized_state()
    # Do not revoke CLOSED grants in tests; for fresh install use init.
    print("mode IDLE")
    return 0


def cmd_gpu_sample(_: argparse.Namespace) -> int:
    print(json.dumps(append_sample(), indent=2))
    return 0


def cmd_overnight_status(_: argparse.Namespace) -> int:
    print(json.dumps(overnight_status(), indent=2))
    return 0


def cmd_overnight_tick(args: argparse.Namespace) -> int:
    """Single overnight tick. Research still off unless --allow-research."""
    out = overnight_tick(allow_research_tasks=bool(args.allow_research))
    print(json.dumps(out, indent=2, default=str))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="MODE B Gated Auto Controller")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init").set_defaults(func=cmd_init)
    sub.add_parser("status").set_defaults(func=cmd_status)
    sub.add_parser("protect-tier-a").set_defaults(func=cmd_protect)
    sub.add_parser("verify-tier-a").set_defaults(func=cmd_verify_tier_a)
    sub.add_parser("preflight").set_defaults(func=cmd_preflight)
    sub.add_parser("recover").set_defaults(func=cmd_recover)
    sub.add_parser("eval-boundary").set_defaults(func=cmd_eval_boundary)
    sub.add_parser("idle").set_defaults(func=cmd_idle)
    sub.add_parser("gpu-sample").set_defaults(func=cmd_gpu_sample)
    sub.add_parser("overnight-status").set_defaults(func=cmd_overnight_status)
    p_tick = sub.add_parser("overnight-tick")
    p_tick.add_argument(
        "--allow-research",
        action="store_true",
        help="Permit research on this tick if auth present (default off)",
    )
    p_tick.set_defaults(func=cmd_overnight_tick)
    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
