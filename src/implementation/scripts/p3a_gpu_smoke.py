#!/home/sda/Users/temp_user/.conda/envs/ridoy/bin/python
"""Unsandboxed GPU smoke for P3a runner (dev-data, tiny N). Not a full Stage-A experiment."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PROJECT))


def nvidia_smi_snapshot() -> dict:
    try:
        r = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.free,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        gpus = []
        if r.returncode == 0:
            for line in r.stdout.strip().splitlines():
                p = [x.strip() for x in line.split(",")]
                if len(p) >= 6:
                    gpus.append(
                        {
                            "index": p[0],
                            "name": p[1],
                            "mem_total_mb": float(p[2]),
                            "mem_free_mb": float(p[3]),
                            "mem_used_mb": float(p[4]),
                            "util": float(p[5]),
                        }
                    )
        return {"ok": r.returncode == 0, "gpus": gpus, "stderr": (r.stderr or "")[:300]}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "gpus": [], "error": str(exc)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-images", type=int, default=2)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument(
        "--out",
        default=str(ROOT / "implementation" / "docs" / "P3A_GPU_SMOKE_RESULT.json"),
    )
    args = ap.parse_args()

    import torch

    host = nvidia_smi_snapshot()
    if not host["ok"]:
        print(json.dumps({"ok": False, "reason": "nvidia_smi_failed", "host": host}, indent=2))
        return 2
    if not torch.cuda.is_available():
        print(json.dumps({"ok": False, "reason": "torch_cuda_unavailable", "host": host}, indent=2))
        return 2

    from implementation.p3a.runner import P3aRunner

    runner = P3aRunner()
    out = runner.run(mode="smoke", n_images=args.n_images, device=args.device)
    out["host_nvidia_smi"] = host
    out["torch_cuda"] = torch.cuda.is_available()
    out["torch_device_count"] = torch.cuda.device_count()
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"ok": out.get("status") == "SMOKE_OK", "out": str(path), "smoke": out.get("smoke")}, indent=2))
    return 0 if out.get("status") == "SMOKE_OK" else 1


if __name__ == "__main__":
    raise SystemExit(main())
