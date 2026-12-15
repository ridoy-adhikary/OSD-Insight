#!/home/sda/Users/temp_user/.conda/envs/ridoy/bin/python
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from gated_auto.lib.boundary import evaluate_boundary  # noqa: E402
from gated_auto.lib.state import load_state  # noqa: E402


def main() -> int:
    st = load_state()
    print(json.dumps(evaluate_boundary(st), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
