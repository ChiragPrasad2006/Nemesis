"""Read the mixed-encoding Phase 2 full training log.

The log started as UTF-16LE (PowerShell redirection) and later appends are
UTF-8. Split on b"\\n" and decode each line by its own encoding.

Usage:
  python -m ai_training.tools.tail_log [path] [n]
  python -m ai_training.tools.tail_log --events [path]
"""

from __future__ import annotations

import sys
from pathlib import Path

DEFAULT = Path("ai_training/results/phase2_full_train.log")
EVENT_MARKERS = ("resum", "eval", "ckpt", "Traceback", "Error", "error", "training for", "peak")


def decode_line(raw: bytes) -> str:
    if raw.endswith(b"\x00"):
        return raw.decode("utf-16-le", errors="ignore")
    return raw.decode("utf-8", errors="ignore")


def read_lines(path: Path) -> list[str]:
    raw = path.read_bytes()
    out: list[str] = []
    for chunk in raw.split(b"\n"):
        text = decode_line(chunk).rstrip("\x00\r")
        out.append(text)
    return out


def main() -> int:
    args = [a for a in sys.argv[1:]]
    show_events = "--events" in args
    args = [a for a in args if not a.startswith("--")]
    path = Path(args[0]) if args else DEFAULT
    n = int(args[1]) if len(args) > 1 else 60

    lines = read_lines(path)
    if show_events:
        for line in lines:
            if any(m in line for m in EVENT_MARKERS):
                print(line)
        return 0

    for line in lines[-n:]:
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
