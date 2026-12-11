"""Collect every Phase 1 measurement into ``ai_training/results/phase1_metrics.json``.

Run after both Part B and Part C have finished::

    D:\\MLops\\.venv\\Scripts\\python.exe -m ai_training.collect_results
"""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

from .paths import (
    AI_ROOT,
    BOXING_SIM_ROOT,
    MODEL_PATH,
    REPO_ROOT,
    RESULTS_DIR,
    cache_dir,
    merge_results,
)

RESULTS_PATH = RESULTS_DIR / "phase1_metrics.json"


def git_status() -> Dict[str, object]:
    try:
        out = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=False,
        )
        files = [line for line in out.stdout.splitlines() if line.strip()]
        return {"dirty_files": files, "count": len(files)}
    except Exception as exc:  # pragma: no cover
        return {"error": str(exc)}


def main() -> None:
    from .paths import select_training_gpu

    device = select_training_gpu()
    import torch

    metrics: Dict[str, object] = {}
    if RESULTS_PATH.exists():
        metrics = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))

    metrics["meta"] = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "repo_root": str(REPO_ROOT),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(0),
        "device_total_vram_gb": round(
            torch.cuda.get_device_properties(0).total_memory / 1024**3, 2
        ),
        "gemma_model": str(MODEL_PATH),
        "cache_dir": str(cache_dir()),
        "git": git_status(),
    }

    # Part A - Unity MCP artefacts live in the repo, not in this file.
    unity = {
        "unity_version": "6000.6.10f1",
        "render_pipeline": "builtin",
        "fbx_source": str(REPO_ROOT / "Adonis+Creed+Head.fbx"),
        "fbx_imported_as": "Assets/Models/Boxers/AdonisCreedHead.fbx",
        "preview_scene": "Assets/Scenes/Phase1_BoxerPreview.unity",
        "mesh": {
            "vertex_count": 4061,
            "submesh_count": 2,
            "blendshape_count": 76,
            "bones": 0,
            "bindposes": 0,
            "bone_weights": 0,
            "rig_present": False,
            "renderer": "SkinnedMeshRenderer (no skeleton bound)",
        },
        "materials": ["M_MED_InspireSpell_Head", "M_MED_InspireSpell_Eyes"],
        "notes": [
            "The source FBX is a head-only asset: there is no Body mesh, so the "
            "expected Body/Head/Eyes material set is actually Head+Eyes only.",
            "The FBX carried a 100x file scale (20 m wide head); the import "
            "globalScale was set to 0.01 so the head is 0.21 x 0.22 x 0.30 m.",
            "76 ARKit-style facial blendshapes are present and verified.",
            "Face direction verified with the 'jawFwd' blendshape: the jaw moves "
            "toward -Z, so the face points -Z and the camera sits on that side.",
            "Triangle winding is outward (signed volume positive, cross(b-a,c-a) "
            "inward = Unity's clockwise front faces).",
            "The renderer is a SkinnedMeshRenderer with 0 bones and no root bone, "
            "so no Humanoid/Generic rig is bound yet - mesh + blendshapes only.",
        ],
    }
    metrics["part_a_unity"] = unity

    path = merge_results("__meta__", {})  # ensure the file exists
    RESULTS_PATH.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    print(f"wrote {RESULTS_PATH}")

    # Print a compact summary.
    b = metrics.get("part_b_gemma3_qlora", {})
    c_train = metrics.get("part_c_training", {})
    c_eval = metrics.get("part_c_evaluation", {})

    print("\n=== Part B: Gemma 3 1B QLoRA ===")
    if b:
        print(f"  loss {b['training']['loss_first']:.4f} -> {b['training']['loss_last']:.4f}")
        print(f"  peak VRAM {b['training']['peak_vram_gb']:.2f} GB")
        print(f"  moved rows {b['gradient_isolation']['target_rows_moved']}/63")
        print(
            f"  control delta all zero: "
            f"{b['gradient_isolation']['control_delta_all_exactly_zero']}"
        )
    print("\n=== Part C: Mini-Transformer ===")
    if c_train:
        print(f"  params {c_train['params']:,}, epochs {c_train['epochs_run']}")
        print(f"  best val loss {c_train['best_val_loss']:.4f}")
    if c_eval:
        off = c_eval.get("offline", {})
        for split in ("val", "test"):
            if split in off:
                m = off[split]
                print(
                    f"  {split}: ce={m['cross_entropy']:.4f} "
                    f"top1={m['top1_accuracy']:.4f} top3={m['top3_accuracy']:.4f}"
                )
        cl = c_eval.get("closed_loop", {})
        if cl:
            print(
                f"  closed-loop red win rate {cl['red_win_rate']:.3f} "
                f"(teacher {cl['teacher_win_rate']})"
            )
        lat = c_eval.get("latency", {})
        if "cuda" in lat:
            print(
                f"  CUDA latency mean {lat['cuda']['mean_ms']:.3f} ms "
                f"p95 {lat['cuda']['p95_ms']:.3f} ms"
            )


if __name__ == "__main__":
    main()
