"""Regenerate ``phase5_report.md`` from ``phase5_metrics.json``.

The report is a pure function of the metrics, so it can be rebuilt without
re-running the measurements. The pipeline timings come from
``phase5_adapt_log.json``, which the last pipeline run wrote.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai_training.adaptive.eval_adaptation import write_report
from ai_training.paths import RESULTS_DIR

METRICS = RESULTS_DIR / "phase5_metrics.json"
REPORT = RESULTS_DIR / "phase5_report.md"
ADAPT_LOG = RESULTS_DIR / "phase5_adapt_log.json"


def main() -> None:
    metrics = json.loads(METRICS.read_text(encoding="utf-8"))
    # The measurements were taken with ``--skip-pipeline``; the pipeline
    # timings live in the adapt log the pipeline run wrote.
    if ADAPT_LOG.exists():
        log = json.loads(ADAPT_LOG.read_text(encoding="utf-8"))
        metrics["pipeline"] = {
            key: log.get(key)
            for key in (
                "relabel_s", "train_s", "merge_s", "fix_tokenizer_s",
                "quantize_s", "merge_quant_s", "total_s", "peak_vram_gb",
                "out_adapter", "out_gguf", "device",
            )
        }
        METRICS.write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")
    write_report(metrics, REPORT)
    print(f"wrote {REPORT}")
    print(f"wrote {METRICS}")


if __name__ == "__main__":
    main()
