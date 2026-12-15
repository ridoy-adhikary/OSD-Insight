from __future__ import annotations

from pathlib import Path

GATED_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = GATED_ROOT.parents[1]
AUTH_DIR = GATED_ROOT / "auth"
CONFIG_DIR = GATED_ROOT / "config"
STATE_DIR = GATED_ROOT / "state"
LOCKS_DIR = GATED_ROOT / "locks"
LOGS_DIR = GATED_ROOT / "logs"
REPORTS_DIR = GATED_ROOT / "reports"
CHECKPOINTS_DIR = STATE_DIR / "checkpoints"
TIER_A_CSV = PROJECT_ROOT / "research_tier_b" / "TIER_A_FILE_HASHES.csv"
MANIFEST_PATH = AUTH_DIR / "AUTHORIZATION_MANIFEST.json"
MANIFEST_SHA_PATH = AUTH_DIR / "AUTHORIZATION_MANIFEST.sha256"
STATE_PATH = STATE_DIR / "controller_state.json"
AUDIT_PATH = LOGS_DIR / "audit.jsonl"
NOTIFY_PATH = LOGS_DIR / "notifications.jsonl"
LOCK_PATH = LOCKS_DIR / "controller.lock"
OVERNIGHT_PID_PATH = STATE_DIR / "overnight.pid"
OVERNIGHT_META_PATH = STATE_DIR / "overnight_process.json"
OVERNIGHT_STDOUT_PATH = LOGS_DIR / "overnight_stdout.log"

PHASES = ["P2", "P3a", "P3b", "P4", "P5", "P6", "P7"]
SPECIAL_GRANTS = ["P5_E4_BUGFIX"]

PHASE_CEILINGS_H = {
    "P2": 5,
    "P3a": 20,
    "P3b": 10,
    "P4": 3,
    "P5": 6,
    "P6": 12,
    "P7": 12,
}
SESSION_MAX_H = 72
SESSION_RESERVE_H = 4
