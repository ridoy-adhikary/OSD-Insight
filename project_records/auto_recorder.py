#!/home/sda/Users/temp_user/.conda/envs/ridoy/bin/python
"""Append-only project recorder for ACTIVITY_LOG.md and CODE_CHANGES_LOG.md.

Environment lock: intended to run under conda env `ridoy` only on this shared server.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECORDS = Path(__file__).resolve().parent
ACTIVITY = RECORDS / "ACTIVITY_LOG.md"
CODE = RECORDS / "CODE_CHANGES_LOG.md"

IGNORE_SUBSTR = (
    "project_records/ACTIVITY_LOG.md",
    "project_records/CODE_CHANGES_LOG.md",
    "/.git/",
    "outputs/checkpoints/",
    "outputs/predictions/",
    "ref_paper/_text/",
)


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def rel(path: str | Path) -> str:
    p = Path(path)
    try:
        return str(p.resolve().relative_to(ROOT))
    except Exception:
        return str(path)


def should_ignore(path: str) -> bool:
    s = str(path).replace("\\", "/")
    return any(x in s for x in IGNORE_SUBSTR)


def append(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text(f"# {path.name}\n\n", encoding="utf-8")
    with path.open("a", encoding="utf-8") as f:
        f.write(text)
        if not text.endswith("\n"):
            f.write("\n")


def log_activity(title: str, body: str = "", source: str = "manual") -> None:
    block = f"\n### [{now()}] {title}\n- source: `{source}`\n"
    if body.strip():
        for line in body.strip().splitlines():
            block += f"- {line}\n"
    append(ACTIVITY, block)


def log_code_change(action: str, path: str, note: str = "", source: str = "hook") -> None:
    if should_ignore(path):
        return
    row = f"| {now()} | {action} | `{rel(path)}` | {note or source} |\n"
    append(CODE, row)


def snapshot_tree() -> None:
    """Record a lightweight inventory of tracked project files."""
    keep_ext = {".py", ".md", ".yml", ".yaml", ".json", ".toml", ".txt", ".sh", ".cfg"}
    lines = [f"\n### [{now()}] File snapshot\n"]
    count = 0
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file():
            continue
        s = str(p)
        if should_ignore(s):
            continue
        if any(part in {".git", "__pycache__", "outputs", "node_modules"} for part in p.parts):
            continue
        if p.suffix.lower() not in keep_ext and p.name not in {"Dockerfile", "Makefile"}:
            continue
        try:
            size = p.stat().st_size
        except OSError:
            continue
        lines.append(f"- `{rel(p)}` ({size} bytes)")
        count += 1
        if count >= 500:
            lines.append("- ... truncated ...")
            break
    append(ACTIVITY, "\n".join(lines) + "\n")
    log_activity("snapshot completed", f"files_listed={count}", source="snapshot")


def handle_hook(event: str, payload: dict) -> dict:
    """Process Cursor hook JSON; always fail-open with empty/allow response."""
    try:
        if event in {"sessionStart", "session_start"}:
            log_activity("Session start", json.dumps({k: payload.get(k) for k in list(payload)[:8]})[:500], source="hook:sessionStart")
        elif event in {"stop", "sessionEnd", "session_end"}:
            log_activity("Session/agent stop", str(payload.get("status") or payload.get("reason") or "")[:300], source=f"hook:{event}")
        elif event in {"afterFileEdit", "after_file_edit"}:
            path = (
                payload.get("file")
                or payload.get("path")
                or payload.get("filePath")
                or (payload.get("edits") or [{}])[0].get("path")
                or ""
            )
            if path:
                log_code_change("edit", path, note="afterFileEdit", source="hook:afterFileEdit")
                log_activity("File edited", f"path=`{rel(path)}`", source="hook:afterFileEdit")
        elif event in {"afterShellExecution", "after_shell_execution"}:
            cmd = payload.get("command") or payload.get("cmd") or ""
            exit_code = payload.get("exitCode", payload.get("exit_code", ""))
            # Avoid logging huge outputs; keep command summary only.
            log_activity(
                "Shell command",
                f"exit={exit_code}\ncmd=`{str(cmd)[:400]}`",
                source="hook:afterShellExecution",
            )
        elif event in {"afterAgentResponse", "after_agent_response"}:
            text = str(payload.get("text") or payload.get("response") or "")[:240]
            if text:
                log_activity("Agent response (truncated)", text.replace("\n", " "), source="hook:afterAgentResponse")
        else:
            log_activity(f"Hook event `{event}`", json.dumps(payload)[:400], source="hook")
    except Exception as exc:  # never break the agent
        try:
            append(ACTIVITY, f"\n### [{now()}] recorder error\n- `{exc}`\n")
        except Exception:
            pass

    # Safe default responses for different hook types
    if event.startswith("before") and "Shell" in event:
        return {"permission": "allow"}
    return {}


def main() -> int:
    parser = argparse.ArgumentParser(description="VSC-OSOD project auto recorder")
    sub = parser.add_subparsers(dest="cmd")

    p_note = sub.add_parser("note", help="Append a manual activity note")
    p_note.add_argument("message")
    p_note.add_argument("--title", default="Manual note")

    p_code = sub.add_parser("code", help="Append a manual code-change row")
    p_code.add_argument("path")
    p_code.add_argument("--action", default="edit")
    p_code.add_argument("--note", default="manual")

    sub.add_parser("snapshot", help="Append a file inventory snapshot")

    p_hook = sub.add_parser("hook", help="Read Cursor hook JSON from stdin")
    p_hook.add_argument("event")

    args = parser.parse_args()

    if args.cmd == "note":
        log_activity(args.title, args.message, source="manual")
        print(f"Logged activity -> {ACTIVITY}")
        return 0
    if args.cmd == "code":
        log_code_change(args.action, args.path, note=args.note, source="manual")
        print(f"Logged code change -> {CODE}")
        return 0
    if args.cmd == "snapshot":
        snapshot_tree()
        print(f"Snapshot written -> {ACTIVITY}")
        return 0
    if args.cmd == "hook":
        raw = sys.stdin.read()
        try:
            payload = json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError:
            payload = {"raw": raw[:1000]}
        out = handle_hook(args.event, payload if isinstance(payload, dict) else {"data": payload})
        sys.stdout.write(json.dumps(out))
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    os.chdir(ROOT)
    raise SystemExit(main())
