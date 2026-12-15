#!/home/sda/Users/temp_user/.conda/envs/ridoy/bin/python
"""Run Tier A correction pipeline (writes only under audit_corrections/)."""

from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AC = ROOT / "audit_corrections"
PY = "/home/sda/Users/temp_user/.conda/envs/ridoy/bin/python"
LOG = AC / "logs" / "run_all.log"


STEPS = [
    ("tests", [PY, str(AC / "tests" / "test_metrics.py")]),
    ("dataset_inventory", [PY, str(AC / "eval" / "dataset_inventory.py")]),
    ("score_distributions", [PY, str(AC / "eval" / "score_distributions.py")]),
    ("thr_sweep", [PY, str(AC / "eval" / "thr_sweep.py")]),
    ("energy_baseline", [PY, str(AC / "eval" / "energy_baseline.py")]),
]


def run_step(name: str, cmd: list[str]) -> int:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).isoformat()
    line = f"\n=== {stamp} STEP={name} CMD={' '.join(cmd)} ===\n"
    print(line, flush=True)
    env = dict(**{k: v for k, v in __import__("os").environ.items()})
    env["PYTHONPATH"] = str(ROOT) + ((":" + env["PYTHONPATH"]) if env.get("PYTHONPATH") else "")
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line)
        f.flush()
        proc = subprocess.run(cmd, cwd=str(ROOT), stdout=f, stderr=subprocess.STDOUT, env=env)
    print(f"STEP {name} exit={proc.returncode}", flush=True)
    return proc.returncode


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--step", default="all", choices=["all"] + [s[0] for s in STEPS])
    args = p.parse_args()
    # ensure ridoy
    if "ridoy" not in Path(sys.executable).as_posix():
        # re-exec under ridoy
        cmd = [PY, str(Path(__file__).resolve()), "--step", args.step]
        raise SystemExit(subprocess.call(cmd))

    selected = STEPS if args.step == "all" else [s for s in STEPS if s[0] == args.step]
    for name, cmd in selected:
        rc = run_step(name, cmd)
        if rc != 0:
            raise SystemExit(rc)
    print("ALL CORRECTION STEPS OK", flush=True)


if __name__ == "__main__":
    main()
