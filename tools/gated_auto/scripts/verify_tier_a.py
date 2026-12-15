#!/home/sda/Users/temp_user/.conda/envs/ridoy/bin/python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from gated_auto.lib.tier_a import apply_os_readonly, verify_hashes, verify_os_readonly  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply-os-protect", action="store_true")
    args = ap.parse_args()
    if args.apply_os_protect:
        ok, err = apply_os_readonly()
        print(json.dumps({"apply_ok": ok, "n_errors": len(err), "errors_sample": err[:5]}))
        if not ok:
            return 2
    hok, hn, hbad = verify_hashes()
    rok, rn, rbad = verify_os_readonly()
    out = {
        "hashes_ok": hok,
        "hashes_n": hn,
        "hashes_bad_sample": hbad[:5],
        "readonly_ok": rok,
        "readonly_n": rn,
        "readonly_bad_sample": rbad[:5],
        "pass": hok == hn == 87 and rok == rn == 87,
    }
    print(json.dumps(out, indent=2))
    return 0 if out["pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
