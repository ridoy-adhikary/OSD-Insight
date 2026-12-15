#!/home/sda/Users/temp_user/.conda/envs/ridoy/bin/python
"""CLI: materialize isolated P7 eval root (no grant, no detector inference)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # research_tier_b
sys.path.insert(0, str(ROOT))

from implementation.p7.materialize_eval import (  # noqa: E402
    MaterializeError,
    validate_materialized_root_schema_only,
    write_materialized_eval_root,
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--lvis-root",
        type=Path,
        default=ROOT / "datasets" / "lvis_p7",
        help="Raw LVIS dataset root (read-only inputs)",
    )
    ap.add_argument(
        "--eval-root",
        type=Path,
        default=None,
        help="Isolated output root (default: <lvis-root>/eval_materialized)",
    )
    ap.add_argument(
        "--skip-file-check",
        action="store_true",
        help="Skip local image existence checks (tests only)",
    )
    ap.add_argument(
        "--validate-only",
        action="store_true",
        help="Only validate an existing materialized root",
    )
    args = ap.parse_args()
    lvis_root = args.lvis_root.resolve()
    eval_root = (args.eval_root or (lvis_root / "eval_materialized")).resolve()

    try:
        if args.validate_only:
            out = validate_materialized_root_schema_only(eval_root)
        else:
            out = write_materialized_eval_root(
                lvis_root=lvis_root,
                eval_root=eval_root,
                require_files=not args.skip_file_check,
            )
            # Post-write harness schema validation (no detector)
            out["post_validate"] = validate_materialized_root_schema_only(eval_root)
    except (MaterializeError, OSError, ValueError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
        return 2

    print(json.dumps(out, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
