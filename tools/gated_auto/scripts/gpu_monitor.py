#!/home/sda/Users/temp_user/.conda/envs/ridoy/bin/python
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from gated_auto.lib.gpu_monitor import append_sample  # noqa: E402


def main() -> int:
    print(json.dumps(append_sample(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
