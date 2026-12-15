"""Final-test / thr firewalls (R2.2.1 §8). Active during P2 — final-test blocked."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

FINAL_TEST_CLASSES = (
    "Door",
    "Bicycle",
    "Cabinetry",
    "Bed",
    "Guitar",
)


class FinalTestBlockedError(RuntimeError):
    pass


def assert_final_test_blocked(
    *,
    freeze_exists: bool = False,
    p5_unlocked: bool = False,
    context: str = "",
) -> None:
    """Raise unless FREEZE exists AND P5 unlock granted (not during P2)."""
    if freeze_exists and p5_unlocked:
        return
    msg = "final-test evaluation is blocked until FREEZE.json + P5 authorization"
    if context:
        msg = f"{msg} ({context})"
    raise FinalTestBlockedError(msg)


def assert_no_final_test_class_names(names: Iterable[str], *, context: str = "") -> None:
    banned = {c.lower() for c in FINAL_TEST_CLASSES}
    hit = [n for n in names if str(n).lower() in banned]
    if hit:
        raise FinalTestBlockedError(
            f"final-test class names forbidden before unlock: {hit}" + (f" [{context}]" if context else "")
        )


def filter_forbidden_log_tokens(text: str) -> bool:
    """Return True if text appears to mention a final-test class (case-insensitive)."""
    low = text.lower()
    return any(c.lower() in low for c in FINAL_TEST_CLASSES)
