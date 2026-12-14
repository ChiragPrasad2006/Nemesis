"""Part B - GGUF conversion and quantisation (``Q4_K_M`` and ``Q8_0``).

Run with::

    D:\\MLops\\.venv\\Scripts\\python.exe -m ai_training.export.quantize_gguf

Steps
-----
1. Convert the merged BF16 checkpoint to an ``F16`` GGUF with llama.cpp's
   ``convert_hf_to_gguf.py`` (the script is pinned to the llama.cpp commit whose
   ``gguf`` python package version is the one installed in the venv).
2. Quantise the ``F16`` GGUF with ``llama-quantize`` into
   ``D:\\MLops\\nemesis_exports\\gguf\\nemesis_gemma3_1b_q4_k_m.gguf`` and
   ``nemesis_gemma3_1b_q8_0.gguf``.
3. Verify that ``<unused0>..<unused62>`` are single tokens in every GGUF and
   that their ids equal ``boxing_sim/data/vocab_map.json`` 1-to-1.
4. Delete the intermediate ``F16`` GGUF (only after both quants pass).

The GGUF files are **never** committed; they are referenced by path.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from ..gemma3_qlora.config import GEMMA_UNUSED_TOKEN_IDS
from ..paths import DATA_DIR, LEGACY_EXPORTS_ROOT, REPO_ROOT, RESULTS_DIR, models_root, runtime_dir, user_data_root

EXPORT_ROOT = models_root()
MERGED_DIR = EXPORT_ROOT / "gemma3_1b_merged_bf16"
F16_GGUF = EXPORT_ROOT / "nemesis_gemma3_1b_f16.gguf"
GGUF_DIR = EXPORT_ROOT / "gguf"

#: ``quant name -> output file name``
QUANTS: Tuple[Tuple[str, str], ...] = (
    ("Q4_K_M", "nemesis_gemma3_1b_q4_k_m.gguf"),
    ("Q8_0", "nemesis_gemma3_1b_q8_0.gguf"),
)

#: Candidate llama.cpp binary directories (``llama-quantize.exe`` lives there).
LLAMA_DIRS: Tuple[str, ...] = (
    str(runtime_dir() / "llama.cpp"),
    str(REPO_ROOT / "runtime" / "llama.cpp"),
    str(user_data_root() / "runtime" / "llama.cpp"),
    r"D:\llama.cpp",
    r"C:\llama.cpp",
    r"D:\MLops\llama.cpp",
)

#: The conversion script matches the installed ``gguf`` python package version.
CONVERT_DIRS: Tuple[str, ...] = (
    str(runtime_dir() / "llama_cpp_convert"),
    str(REPO_ROOT / "runtime" / "llama_cpp_convert"),
    str(user_data_root() / "runtime" / "llama_cpp_convert"),
    str(EXPORT_ROOT / "llama_cpp_convert"),
    str(LEGACY_EXPORTS_ROOT / "llama_cpp_convert"),
    str(LEGACY_EXPORTS_ROOT / "llama_cpp"),
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--merged", default=str(MERGED_DIR))
    p.add_argument("--f16", default=str(F16_GGUF))
    p.add_argument("--out-dir", default=str(GGUF_DIR))
    p.add_argument("--convert-dir", default=None,
                   help="directory holding convert_hf_to_gguf.py")
    p.add_argument("--llama-dir", default=None, help="directory holding llama-quantize.exe")
    p.add_argument("--keep-f16", action="store_true")
    p.add_argument("--skip-convert", action="store_true",
                   help="reuse an existing F16 GGUF")
    p.add_argument("--skip-quantize", action="store_true")
    p.add_argument("--results", default=str(RESULTS_DIR / "phase3_gguf_build.json"))
    return p.parse_args()


def find_convert_script(explicit: Optional[str] = None) -> Path:
    candidates: List[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    env = os.environ.get("NEMESIS_CONVERT_DIR")
    if env:
        candidates.append(Path(env))
    candidates.extend(Path(p) for p in CONVERT_DIRS)
    for candidate in candidates:
        script = candidate / "convert_hf_to_gguf.py"
        if script.exists():
            return script
    raise FileNotFoundError(
        "convert_hf_to_gguf.py not found. Set NEMESIS_CONVERT_DIR or download "
        "the llama.cpp source archive (convert_hf_to_gguf.py + gguf-py) whose "
        f"gguf version matches the venv. Searched: {[str(c) for c in candidates]}"
    )


def find_quantize_binary(explicit: Optional[str] = None) -> Path:
    candidates: List[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    env = os.environ.get("NEMESIS_LLAMA_DIR")
    if env:
        candidates.append(Path(env))
    candidates.extend(Path(p) for p in LLAMA_DIRS)
    for candidate in candidates:
        for name in ("llama-quantize.exe", "llama-quantize"):
            binary = candidate / name
            if binary.exists():
                return binary
    which_bin = shutil.which("llama-quantize")
    if which_bin:
        return Path(which_bin)
    raise FileNotFoundError(
        "llama-quantize not found. Run NemesisSetup.exe (or scripts/download_model.py --llama) "
        f"or set NEMESIS_LLAMA_DIR. Searched: {[str(c) for c in candidates]}"
    )


def run(cmd: List[str], cwd: Optional[Path] = None) -> float:
    t0 = time.time()
    print("$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)
    return round(time.time() - t0, 1)


# ---------------------------------------------------------------- verification
def load_vocab_map() -> Dict[int, str]:
    """``boxing id -> gemma token`` from the simulator's vocab map."""
    payload = json.loads((DATA_DIR / "vocab_map.json").read_text(encoding="utf-8"))
    mapping = payload.get("id_to_gemma")
    if not mapping:
        raise KeyError("vocab_map.json has no id_to_gemma table")
    return {int(k): v for k, v in mapping.items()}


def verify_token_map(gguf_path: Path, expected: Dict[int, str]) -> Dict[str, object]:
    """Check that every ``<unusedN>`` is one GGUF token with the expected id."""
    from ..inference.engine import Gemma3GGUFEngine

    engine = Gemma3GGUFEngine(gguf_path, verify_token_map=False)
    try:
        ids = {boxing_id: engine._token_ids[boxing_id] for boxing_id in range(63)}
        mismatches = [
            {
                "boxing_id": boxing_id,
                "expected_token": expected[boxing_id],
                "gguf_id": gguf_id,
            }
            for boxing_id, gguf_id in ids.items()
            if gguf_id != GEMMA_UNUSED_TOKEN_IDS[boxing_id]
        ]
        payload = {
            "gguf": str(gguf_path),
            "size_mb": round(gguf_path.stat().st_size / (1024 * 1024), 1),
            "quantization": engine.quantization,
            "model_desc": engine.model_desc,
            "tokens_checked": len(ids),
            "token_ids": ids,
            "mismatches": mismatches,
            "matches_hf_offset": not mismatches,
            "matches_vocab_map": not mismatches and all(
                expected[boxing_id] == f"<unused{boxing_id}>" for boxing_id in ids
            ),
        }
        if mismatches:
            raise RuntimeError(f"token map mismatch in {gguf_path.name}: {mismatches[:3]}")
        return payload
    finally:
        engine.close()


def main() -> None:
    args = parse_args()
    merged = Path(args.merged)
    f16 = Path(args.f16)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report: Dict[str, object] = {"merged_dir": str(merged), "f16_gguf": str(f16)}

    if not merged.exists():
        raise SystemExit(f"merged model not found: {merged}\\nRun merge_gemma3 first.")
    if not args.skip_convert:
        script = find_convert_script(args.convert_dir)
        print(f"converter: {script}", flush=True)
        report["convert_seconds"] = run(
            [
                sys.executable, str(script), str(merged),
                "--outfile", str(f16), "--outtype", "f16",
            ],
            cwd=script.parent,
        )
        report["f16_size_mb"] = round(f16.stat().st_size / (1024 * 1024), 1)

    if not f16.exists():
        raise SystemExit(f"F16 GGUF missing: {f16}")

    if not args.skip_quantize:
        binary = find_quantize_binary(args.llama_dir)
        print(f"quantizer: {binary}", flush=True)
        quants: Dict[str, Dict[str, object]] = {}
        for quant, filename in QUANTS:
            target = out_dir / filename
            seconds = run([str(binary), str(f16), str(target), quant])
            quants[quant] = {
                "path": str(target),
                "size_mb": round(target.stat().st_size / (1024 * 1024), 1),
                "seconds": seconds,
            }
        report["quants"] = quants

    # Verification + cleanup.
    expected = load_vocab_map()
    verified: Dict[str, object] = {}
    for quant, filename in QUANTS:
        target = out_dir / filename
        if not target.exists():
            raise SystemExit(f"quantised model missing: {target}")
        verified[quant] = verify_token_map(target, expected)
        print(
            f"{quant}: {verified[quant]['size_mb']:.1f} MB | "
            f"{verified[quant]['tokens_checked']} single-token <unusedN> ids match "
            f"vocab_map.json | desc {verified[quant]['model_desc']}",
            flush=True,
        )
    report["verified"] = verified

    if all(v["matches_vocab_map"] for v in verified.values()):
        if f16.exists() and not args.keep_f16:
            f16.unlink()
            report["f16_deleted"] = True
            print(f"deleted intermediate F16 GGUF: {f16}", flush=True)
        else:
            report["f16_deleted"] = False
    else:  # pragma: no cover - verify_token_map already raises
        report["f16_deleted"] = False

    report["gguf_dir"] = str(out_dir)
    anchor = out_dir.resolve().anchor or str(out_dir.resolve())
    report["disk_free_gb"] = {
        anchor: round(shutil.disk_usage(out_dir).free / (1024 ** 3), 1),
    }
    out = Path(args.results)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
