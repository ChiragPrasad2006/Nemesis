"""Re-encode ``ai_training/results/phase2_full_train.log`` as clean UTF-16LE.

The first run wrote the log as UTF-16LE (PowerShell ``Tee-Object``). The
resumed run appended plain UTF-8, so the file is now a mix of the two. This
splits the byte stream at the UTF-16/UTF-8 boundary and rewrites the whole
file as UTF-16LE (the encoding the original used).

Run with::

    D:\\MLops\\.venv\\Scripts\\python.exe -m ai_training.tools.fix_train_log
"""
from __future__ import annotations

from pathlib import Path

LOG = Path(__file__).resolve().parents[1] / "results" / "phase2_full_train.log"


def split_point(data: bytes) -> int:
    """First byte offset where the UTF-16LE (ASCII) pattern stops holding."""
    index = 0
    while index + 1 < len(data):
        low, high = data[index], data[index + 1]
        if high != 0x00 or low >= 0x80:
            return index
        index += 2
    return index


def main() -> None:
    data = LOG.read_bytes()
    if data[:2] == b"\xff\xfe":
        data = data[2:]

    cut = split_point(data)
    head_bytes, tail_bytes = data[:cut], data[cut:]

    head = head_bytes.decode("utf-16-le", errors="replace")
    tail = tail_bytes.decode("utf-8", errors="replace")
    text = (head + tail).replace("\r\n", "\n").replace("\r", "\n")

    LOG.write_text(text, encoding="utf-16-le", newline="")
    print(f"rewrote {LOG} as UTF-16LE ({len(text.splitlines())} lines, "
          f"split at byte {cut})")


if __name__ == "__main__":
    main()
