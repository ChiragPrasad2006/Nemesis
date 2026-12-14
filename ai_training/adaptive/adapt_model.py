"""Phase 5 - fast between-match QLoRA update + Q4_K_M export.

What it does
------------
1. Starts from the latest active adapter (``ai_training/checkpoints/
   gemma3_qlora/best`` for the first bout, ``D:\\MLops\\nemesis_exports\\
   adapted\\latest_adapter`` for every bout after that).
2. Trains on ``replay_mix.jsonl`` with a bounded budget (120 steps,
   lr 5e-5, cosine decay, micro-batch 2, grad-accum 4 -> effective batch 8)
   using the exact ``RED_ACT``-only causal-shifted loss mask.
3. Freezes the ``<unused0>..<unused62>`` embedding rows: only the
   attention/MLP LoRA projections are updated, so the embedding table cannot
   drift between bouts.
4. Saves the adapter to ``D:\\MLops\\nemesis_exports\\adapted\\latest_adapter``
   with versioned backups (``v1``, ``v2`` - the last two are kept).
5. Merges the adapter into FP32, converts it to GGUF and quantises it to
   ``Q4_K_M`` at ``D:\\MLops\\nemesis_exports\\adapted\\
   nemesis_gemma3_1b_adapted_q4_k_m.gguf``.
6. Deletes the temporary merged FP32 folder and the intermediate ``F16`` GGUF
   as soon as the adapted ``Q4_K_M`` is verified.
7. Logs the wall-clock breakdown to
   ``ai_training/results/phase5_adapt_log.json``.

Everything large stays on the ``D:`` drive - the ``C:`` drive has no room for
a merged 4 GB checkpoint.

Run with::

    D:\\MLops\\.venv\\Scripts\\python.exe -m ai_training.adaptive.adapt_model
    D:\\MLops\\.venv\\Scripts\\python.exe -m ai_training.adaptive.adapt_model --steps 120
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..gemma3_qlora.config import (
    EMBED_MODULE_NAME,
    GEMMA_RED_ACT_TOKEN_IDS,
    LORA_TARGET_MODULES,
    ModelConfig,
)
from ..paths import RESULTS_DIR, resolve_adapter_dir, resolve_base_model_path, select_training_gpu

from . import (
    ADAPTED_GGUF_PATH,
    ADAPTED_ROOT,
    LATEST_ADAPTER_DIR,
    REPLAY_MIX_PATH,
    RELAYOUT_SUMMARY_PATH,
    TEMP_F16_GGUF,
    TEMP_MERGED_DIR,
)

#: The base adapter the very first between-match update starts from.
BASE_ADAPTER_DIR = resolve_adapter_dir()

#: Where the adaptation log is written.
ADAPT_LOG_PATH = RESULTS_DIR / "phase5_adapt_log.json"

#: The hand-off between the training stage and the export stage. The two run
#: as separate processes because this box runs close to its commit limit: the
#: CPU merge of a 4 GB FP32 checkpoint cannot coexist with the torch training
#: process (the mmap fails with "the paging file is too small").
TRAIN_STAGE_PATH = RESULTS_DIR / "phase5_train_stage.json"

#: The base HF model (local folder or Hugging Face Hub id).
BASE_MODEL_PATH = resolve_base_model_path()

#: The ``<unused0>..<unused62>`` rows that must not move between bouts.
FROZEN_TOKEN_INDICES: Tuple[int, ...] = tuple(range(6, 69))


# --------------------------------------------------------------------- helpers
def cosine_lr(step: int, total: int, warmup: int, base_lr: float, min_ratio: float) -> float:
    """Cosine schedule with a linear warmup (identical to the Phase 2 one)."""
    if step < warmup:
        return base_lr * (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    progress = min(1.0, max(0.0, progress))
    cos = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_ratio + (1.0 - min_ratio) * cos)


@dataclass
class MixWindow:
    """One window of the replay mix."""

    token_ids: np.ndarray  # (380,) uint8 - boxing ids 0..62
    loss_mask: np.ndarray  # (380,) uint8


def load_replay_mix(path: Path) -> List[MixWindow]:
    """Read ``replay_mix.jsonl`` into windows.

    The rows carry the exact ``train_gemma.jsonl`` schema, so the token ids
    are the boxing ids ``0..62`` and the loss mask is ``1`` only at the
    ``RED_ACT`` slots.
    """
    from ..gemma3_qlora.dataset import canonical_loss_mask

    windows: List[MixWindow] = []
    canonical = canonical_loss_mask()
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            ids = np.asarray(row["token_ids"], dtype=np.uint8)
            if ids.size != canonical.size:
                raise ValueError(f"{path} line {line_no}: {ids.size} tokens")
            mask = np.asarray(row["loss_mask"], dtype=np.uint8)
            if not np.array_equal(mask, canonical):
                raise ValueError(f"{path} line {line_no}: loss_mask is not canonical")
            windows.append(MixWindow(token_ids=ids, loss_mask=mask))
    return windows


def _make_mix_dataset(torch, canonical_loss_mask):
    """Build the torch dataset class over the replay-mix windows.

    It is a factory rather than a module-level class so that importing this
    module does not pull torch in: the export stage has to run next to the
    CPU merge of a 4 GB FP32 checkpoint, and torch's runtime would eat
    ~1.2 GB of the box's commit limit.
    """

    class MixDataset(torch.utils.data.Dataset):
        """A torch dataset over the replay-mix windows."""

        def __init__(self, windows: Sequence[MixWindow]):
            self.windows = list(windows)
            self.loss_mask = canonical_loss_mask()

        def __len__(self) -> int:
            return len(self.windows)

        def __getitem__(self, index: int) -> Dict[str, "torch.Tensor"]:
            ids = torch.from_numpy(self.windows[index].token_ids.astype(np.int64) + 6)
            return {
                "input_ids": ids,
                "labels": ids.clone(),
                "loss_mask": torch.from_numpy(self.loss_mask.astype(np.int64)),
            }

    return MixDataset


def _make_collate(torch):
    """The batch collator (also a factory, for the same reason)."""

    def collate(batch: List[Dict[str, "torch.Tensor"]]) -> Dict[str, "torch.Tensor"]:
        return {
            "input_ids": torch.stack([b["input_ids"] for b in batch]),
            "labels": torch.stack([b["labels"] for b in batch]),
            "loss_mask": torch.stack([b["loss_mask"] for b in batch]),
        }

    return collate


# ----------------------------------------------------------------------- model
def check_free_vram(minimum_gb: float = 4.0) -> float:
    """Fail early (and clearly) when the GPU cannot hold the QLoRA update.

    On an 8 GB card the quantised GGUF and the QLoRA update cannot both
    live on the GPU, so the inference model has to be unloaded first.
    When it is not, the allocator dies with a bare "memory allocation failed
    with OOM" deep inside the training loop - this turns that into a clear
    message before the first step.
    """
    import torch

    if not torch.cuda.is_available():
        return 0.0
    free, _total = torch.cuda.mem_get_info()
    free_gb = free / (1024 ** 3)
    if free_gb < minimum_gb:
        raise SystemExit(
            f"only {free_gb:.2f} GB of VRAM free, the QLoRA update needs "
            f"{minimum_gb:.2f} GB - unload the inference model first "
            "(\"unload\" command, or the server's adapt command)."
        )
    return free_gb


def build_model(adapter_dir: Path, device: str = "cuda:0", gradient_checkpointing: bool = True):
    """Load the 4-bit base model with the adapter attached, ready to train.

    The adapter's ``trainable_token_indices`` are **frozen** here: the 63
    ``<unusedN>`` embedding rows keep the values they were trained with and
    only the attention/MLP LoRA projections receive gradients. That is what
    keeps a 120-step between-match update from drifting the embedding table.
    """
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    cfg = ModelConfig()
    bnb = BitsAndBytesConfig(
        load_in_4bit=cfg.load_in_4bit,
        bnb_4bit_quant_type=cfg.bnb_4bit_quant_type,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=cfg.bnb_4bit_use_double_quant,
    )
    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_PATH,
        quantization_config=bnb,
        device_map={"": 0},
        dtype=torch.bfloat16,
        attn_implementation="eager",
    )
    base.config.use_cache = False

    model = PeftModel.from_pretrained(base, str(adapter_dir), is_trainable=True)
    freeze_embedding_rows(model)
    model.train()
    if gradient_checkpointing:
        # The 380-token window keeps every layer's activations alive, which
        # is what pushes the peak past the 8 GB card. Recomputing them in
        # the backward pass costs ~30 % more compute and buys ~1 GB of VRAM.
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    return model


def freeze_embedding_rows(model) -> int:
    """Freeze the ``<unused0>..<unused62>`` embedding rows.

    The PEFT trainable-token layer keeps its delta in a parameter named
    ``...trainable_tokens_delta``. Setting ``requires_grad = False`` on it
    leaves the learned values in place but stops them from being updated.
    """
    frozen = 0
    for name, param in model.named_parameters():
        if "trainable_tokens" in name or "embed_tokens" in name:
            param.requires_grad_(False)
            frozen += 1
    return frozen


def trainable_parameters(model) -> List["torch.nn.Parameter"]:
    """Only the LoRA projections - the embedding rows stay frozen."""
    return [p for p in model.parameters() if p.requires_grad]


def resolve_start_adapter(explicit: str = "") -> Path:
    """The adapter the update starts from.

    The first between-match update starts from the Phase 2 checkpoint; every
    later one continues from the adapter the previous bout produced.
    """
    if explicit:
        path = Path(explicit)
        if not path.exists():
            raise FileNotFoundError(f"adapter not found: {path}")
        return path
    if LATEST_ADAPTER_DIR.exists() and (LATEST_ADAPTER_DIR / "adapter_config.json").exists():
        return LATEST_ADAPTER_DIR
    if (BASE_ADAPTER_DIR / "adapter_config.json").exists():
        return BASE_ADAPTER_DIR
    resolved = resolve_adapter_dir()
    if (resolved / "adapter_config.json").exists():
        return resolved
    raise FileNotFoundError(
        f"no adapter to start from - neither {LATEST_ADAPTER_DIR} nor "
        f"{BASE_ADAPTER_DIR} holds an adapter_config.json. Run NemesisSetup.exe "
        "or scripts/download_model.py --adapter first."
    )


# ------------------------------------------------------------------- training
def train(
    model,
    windows: Sequence[MixWindow],
    device,
    steps: int = 120,
    lr: float = 5e-5,
    micro_batch_size: int = 2,
    grad_accum: int = 4,
    seed: int = 1234,
    log_every: int = 10,
) -> Dict[str, object]:
    """The bounded between-match training run.

    The loss is exactly the Phase 2 loss: the logits that predict the 42
    ``RED_ACT`` tokens are gathered, restricted to the 21 legal action
    columns and compared against the shifted labels.
    """
    import torch
    from ..gemma3_qlora.dataset import canonical_loss_mask, supervised_logit_positions

    torch.manual_seed(seed)
    np.random.seed(seed)

    MixDataset = _make_mix_dataset(torch, canonical_loss_mask)
    collate = _make_collate(torch)

    dataset = MixDataset(windows)
    generator = torch.Generator()
    generator.manual_seed(seed)
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=micro_batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate,
        drop_last=True,
        generator=generator,
    )
    if len(loader) == 0:
        raise ValueError("the replay mix is too small for a single micro-batch")

    trainable = trainable_parameters(model)
    if not trainable:
        raise RuntimeError("no trainable parameters - the LoRA layers were frozen")
    import bitsandbytes as bnb

    optimizer = bnb.optim.PagedAdamW8bit(trainable, lr=lr, betas=(0.9, 0.95), weight_decay=0.0)

    keep = torch.as_tensor(supervised_logit_positions(), dtype=torch.long, device=device)
    red_cols = torch.as_tensor(list(GEMMA_RED_ACT_TOKEN_IDS), dtype=torch.long, device=device)
    warmup = max(1, int(steps * 0.05))

    peak_vram = 0.0
    t0 = time.time()
    step = 0
    running_loss = 0.0
    running = 0
    history: List[Dict[str, object]] = []
    stop = False

    while step < steps and not stop:
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            out = model(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                logits_to_keep=keep,
            )
            shift_logits = out.logits[:, :, red_cols].float()
            shift_labels = labels[:, 1:].index_select(1, keep) - 6
            loss = torch.nn.functional.cross_entropy(
                shift_logits.reshape(-1, shift_logits.size(-1)),
                shift_labels.reshape(-1),
            )
            (loss / grad_accum).backward()
            running_loss += float(loss.detach())
            running += 1

            if running % grad_accum != 0:
                continue

            current_lr = cosine_lr(step, steps, warmup, lr, 0.05)
            for group in optimizer.param_groups:
                group["lr"] = current_lr
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1

            peak_vram = max(peak_vram, torch.cuda.max_memory_allocated() / 1024 ** 3)
            if step % log_every == 0 or step == steps:
                elapsed = time.time() - t0
                entry = {
                    "step": step,
                    "loss": running_loss / max(1, running),
                    "lr": current_lr,
                    "peak_vram_gb": peak_vram,
                    "seconds_per_step": elapsed / step,
                }
                history.append(entry)
                print(
                    f"  step {step}/{steps} loss={entry['loss']:.4f} "
                    f"lr={current_lr:.2e} vram={peak_vram:.2f} GB "
                    f"{entry['seconds_per_step']:.2f} s/step",
                    flush=True,
                )
                running_loss = 0.0
                running = 0

            if step >= steps:
                break

    return {
        "steps_completed": step,
        "max_steps": steps,
        "learning_rate": lr,
        "micro_batch_size": micro_batch_size,
        "grad_accum": grad_accum,
        "effective_batch_size": micro_batch_size * grad_accum,
        "warmup_steps": warmup,
        "trainable_parameters": sum(p.numel() for p in trainable),
        "peak_vram_gb": peak_vram,
        "wall_seconds": round(time.time() - t0, 1),
        "history": history,
    }


# --------------------------------------------------------------------- export
def save_adapter(model, path: Path) -> None:
    """Save the PEFT adapter (LoRA + the frozen token rows)."""
    path = Path(path)
    if path.exists():
        shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(path), safe_serialization=True)
    (path / "phase5_meta.json").write_text(
        json.dumps({"saved_at": time.time()}, indent=2), encoding="utf-8"
    )
    print(f"  saved adapter -> {path}", flush=True)


def rotate_backups(adapter_dir: Path, keep: int = 2) -> List[Path]:
    """Keep the last ``keep`` versioned backups (``v1``, ``v2``, ...).

    ``latest_adapter`` always holds the newest adapter; the numbered folders
    hold the previous ones, newest first.
    """
    adapter_dir = Path(adapter_dir)
    root = adapter_dir.parent
    root.mkdir(parents=True, exist_ok=True)

    versions = sorted(
        [p for p in root.glob("v*") if p.is_dir() and (p / "adapter_config.json").exists()],
        key=lambda p: int(p.name[1:]) if p.name[1:].isdigit() else 0,
        reverse=True,
    )
    next_version = 1
    for path in versions:
        if path.name[1:].isdigit():
            next_version = max(next_version, int(path.name[1:]) + 1)

    # Shift the existing versions up by one and drop the oldest.
    for path in versions:
        number = int(path.name[1:])
        if number >= keep:
            shutil.rmtree(path, ignore_errors=True)
    for path in sorted(versions, key=lambda p: int(p.name[1:])):
        number = int(path.name[1:])
        if number >= keep:
            continue
        target = root / f"v{number + 1}"
        if target.exists():
            shutil.rmtree(target, ignore_errors=True)
        path.rename(target)

    backup = root / f"v1"
    if backup.exists():
        shutil.rmtree(backup, ignore_errors=True)
    shutil.copytree(adapter_dir, backup)
    print(f"  adapter backup -> {backup}", flush=True)
    return [backup]


def run_merge(adapter_dir: Path, out_dir: Path, parity_out: Path) -> float:
    """Merge the adapter into an FP32 checkpoint via the Phase 3 exporter.

    The merge runs on the **CPU**: the safetensors writer materialises the
    whole 4 GB state dict in RAM on top of the resident model, which exhausts
    a 16 GB box that is already running Unity. The training step has
    released the GPU by then, so the merge costs no VRAM at all.
    """
    cmd = [
        sys.executable,
        "-m",
        "ai_training.export.merge_gemma3",
        "--base",
        BASE_MODEL_PATH,
        "--adapter",
        str(adapter_dir),
        "--out",
        str(out_dir),
        "--windows",
        "4",
        # BF16 rounding can change close action rankings after adaptation.
        # Merge and compare in FP32 before the GGUF converter casts to F16.
        "--precision",
        "float32",
        "--device",
        "cpu",
        "--parity-out",
        str(parity_out),
    ]
    t0 = time.time()
    print("  $ " + " ".join(cmd), flush=True)
    # ``PYTHONFAULTHANDLER`` turns a native access violation into a Python
    # traceback instead of a bare exit code, which is the difference between
    # "it crashed" and knowing where.
    env = dict(os.environ)
    env["PYTHONFAULTHANDLER"] = "1"

    # The CPU merge of a 4 GB FP32 checkpoint sits close to the box's
    # commit limit, and the native allocator occasionally dies with an
    # access violation (0xC0000005) instead of raising. One retry, after a
    # short pause for the pagefile to settle, clears it.
    attempts = 2
    for attempt in range(1, attempts + 1):
        try:
            subprocess.run(
                cmd,
                check=True,
                cwd=str(Path(__file__).resolve().parents[2]),
                env=env,
            )
            break
        except subprocess.CalledProcessError as exc:
            native_crash = exc.returncode in (0xC0000005, -1073741819)
            if attempt >= attempts or not native_crash:
                raise
            print(
                f"  the merge crashed natively (exit {exc.returncode}); "
                f"retrying in 10s",
                flush=True,
            )
            time.sleep(10)
    return round(time.time() - t0, 1)


def run_fix_tokenizer(merged_dir: Path) -> float:
    """Restore the original gemma3 tokenizer files into the merged export.

    ``tokenizer.save_pretrained()`` under transformers 5.x re-serialises
    ``tokenizer.json``; llama.cpp then refuses to pick a BPE pre-tokenizer
    (``NotImplementedError: BPE pre-tokenizer was not recognized``). The
    vocab and the merges are identical, so the base checkpoint's files are
    restored verbatim.
    """
    cmd = [
        sys.executable,
        "-m",
        "ai_training.export.fix_tokenizer",
        "--base",
        BASE_MODEL_PATH,
        "--merged",
        str(merged_dir),
    ]
    t0 = time.time()
    print("  $ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=str(Path(__file__).resolve().parents[2]))
    return round(time.time() - t0, 1)


def run_quantize(merged_dir: Path, f16: Path, out_dir: Path, results: Path) -> float:
    """Convert + quantise the merged checkpoint to ``Q4_K_M``."""
    cmd = [
        sys.executable,
        "-m",
        "ai_training.export.quantize_gguf",
        "--merged",
        str(merged_dir),
        "--f16",
        str(f16),
        "--out-dir",
        str(out_dir),
        "--results",
        str(results),
        "--keep-f16",
    ]
    t0 = time.time()
    print("  $ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=str(Path(__file__).resolve().parents[2]))
    return round(time.time() - t0, 1)


def verify_gguf(path: Path) -> Dict[str, object]:
    """Load the adapted GGUF and check its token map.

    This runs in a **subprocess**: llama.cpp links ``libomp.dll`` and torch
    links ``libiomp5md.dll``, so loading both OpenMP runtimes in one process
    aborts it with ``OMP: Error #15``. The subprocess keeps the torch side of
    the pipeline and the llama.cpp side apart.
    """
    script = (
        "import json,sys;"
        "from ai_training.inference.engine import Gemma3GGUFEngine;"
        "p=sys.argv[1];"
        "e=Gemma3GGUFEngine(p, verify_token_map=True);"
        "h=e.health();"
        "e.close();"
        "print(json.dumps(h))"
    )
    result = subprocess.run(
        [sys.executable, "-c", script, str(path)],
        cwd=str(Path(__file__).resolve().parents[2]),
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"the adapted GGUF failed to load cleanly: {result.stderr.strip()}"
        )
    health = json.loads(result.stdout.strip().splitlines()[-1])
    return {
        "path": str(path),
        "size_mb": round(Path(path).stat().st_size / (1024 * 1024), 1),
        "quantization": health.get("quantization"),
        "model_desc": health.get("model_desc"),
        "token_map_ok": True,
    }


def cleanup(merged_dir: Path, f16: Path) -> Dict[str, bool]:
    """Delete the temporary merged FP32 folder and the intermediate F16 GGUF."""
    report = {"merged_deleted": False, "f16_deleted": False}
    if merged_dir.exists():
        shutil.rmtree(merged_dir, ignore_errors=True)
        report["merged_deleted"] = not merged_dir.exists()
    if f16.exists():
        f16.unlink()
        report["f16_deleted"] = not f16.exists()
    return report


# ----------------------------------------------------------------------- main
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replay", default=str(REPLAY_MIX_PATH),
                   help="the mixed replay dataset")
    p.add_argument("--init-adapter", default="",
                   help="adapter to start from (default: the latest active one)")
    p.add_argument("--out-adapter", default=str(LATEST_ADAPTER_DIR))
    p.add_argument("--out-gguf", default=str(ADAPTED_GGUF_PATH))
    p.add_argument("--steps", type=int, default=120)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--micro-batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--skip-train", action="store_true",
                   help="only re-export the current adapter")
    p.add_argument("--stage", choices=("all", "train", "export"), default="all",
                   help="'all' trains and then exports in a fresh process; "
                        "'train' only updates the adapter; 'export' only "
                        "merges, quantises and verifies")
    p.add_argument("--no-gradient-checkpointing", action="store_true",
                   help="skip gradient checkpointing (faster, needs more VRAM)")
    p.add_argument("--skip-export", action="store_true",
                   help="only train and save the adapter")
    p.add_argument("--keep-backups", type=int, default=2)
    p.add_argument("--results", default=str(ADAPT_LOG_PATH))
    return p.parse_args()


def relabel_seconds(replay_path: Path) -> float:
    """The wall time of the relabeling stage that produced the replay mix.

    ``relabel_bout.py`` runs as its own stage (the server and the evaluation
    harness both drive it), so the time is read back from the summary it
    wrote - but only when that summary describes *this* replay mix.
    """
    summary_path = RELAYOUT_SUMMARY_PATH
    if not summary_path.exists():
        return 0.0
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return 0.0
    produced = str(summary.get("output", ""))
    if produced and Path(produced).name != replay_path.name:
        return 0.0
    try:
        return float(summary.get("wall_seconds", 0.0))
    except (TypeError, ValueError):
        return 0.0


def stage_train(args: argparse.Namespace) -> Dict[str, object]:
    """The bounded QLoRA update. Leaves the adapter on disk and returns."""
    import torch

    device_str = select_training_gpu()
    device = torch.device(device_str)
    device_name = (
        torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    )
    print(f"device: {device_name}", flush=True)

    ADAPTED_ROOT.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    replay_path = Path(args.replay)
    if not replay_path.exists():
        raise SystemExit(
            f"replay mix not found: {replay_path}\n"
            f"Run: {sys.executable} -m ai_training.adaptive.relabel_bout"
        )

    windows = load_replay_mix(replay_path)
    print(f"replay mix: {len(windows)} windows from {replay_path}", flush=True)

    relabel_s = relabel_seconds(replay_path)
    if relabel_s:
        print(f"relabel stage took {relabel_s:.1f}s", flush=True)

    start_adapter = resolve_start_adapter(args.init_adapter)
    print(f"starting from adapter: {start_adapter}", flush=True)

    out_adapter = Path(args.out_adapter)
    train_report: Dict[str, object] = {"skipped": True}
    train_seconds = 0.0
    peak_vram = 0.0

    if not args.skip_train:
        free_gb = check_free_vram()
        print(f"free VRAM before the update: {free_gb:.2f} GB", flush=True)
        model = build_model(
            start_adapter,
            device=device_str,
            gradient_checkpointing=not args.no_gradient_checkpointing,
        )
        frozen = sum(
            1 for name, _ in model.named_parameters()
            if "trainable_tokens" in name or "embed_tokens" in name
        )
        trainable = trainable_parameters(model)
        print(
            f"frozen embedding tensors: {frozen} | trainable tensors: {len(trainable)}",
            flush=True,
        )
        train_report = train(
            model,
            windows,
            device,
            steps=args.steps,
            lr=args.lr,
            micro_batch_size=args.micro_batch_size,
            grad_accum=args.grad_accum,
            seed=args.seed,
        )
        train_seconds = float(train_report.get("wall_seconds", 0.0))
        peak_vram = float(train_report.get("peak_vram_gb", 0.0))
        save_adapter(model, out_adapter)
        del model
        gc_collect()

    return {
        "train_report": train_report,
        "train_s": train_seconds,
        "peak_vram_gb": peak_vram,
        "relabel_s": relabel_s,
        "device": device_name,
        "start_adapter": str(start_adapter),
        "out_adapter": str(out_adapter),
        "replay_mix": str(replay_path),
        "replay_windows": len(windows),
    }


def stage_export(args: argparse.Namespace) -> Dict[str, object]:
    """Merge, quantise, verify and clean up. Returns the log payload."""
    out_adapter = Path(args.out_adapter)
    merged_dir = TEMP_MERGED_DIR
    f16 = TEMP_F16_GGUF
    out_gguf = Path(args.out_gguf)
    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    quant_dir = out_gguf.parent / "_quant_tmp"

    merge_seconds = run_merge(
        out_adapter,
        merged_dir,
        RESULTS_DIR / "phase5_merge_parity.json",
    )
    # The merge re-serialises the tokenizer; restore it before the conversion.
    fix_tokenizer_seconds = run_fix_tokenizer(merged_dir)
    quantize_seconds = run_quantize(
        merged_dir,
        f16,
        quant_dir,
        RESULTS_DIR / "phase5_gguf_build.json",
    )

    # The quantiser writes the canonical names; move the Q4_K_M to the
    # adapted name and drop the Q8_0 (the server only serves Q4_K_M).
    produced = quant_dir / "nemesis_gemma3_1b_q4_k_m.gguf"
    if not produced.exists():
        raise SystemExit(f"the quantiser did not produce {produced}")
    verification = verify_gguf(produced)
    produced.replace(out_gguf)
    verification["path"] = str(out_gguf)
    shutil.rmtree(quant_dir, ignore_errors=True)

    print(f"  verified {out_gguf.name}: {verification['model_desc']}", flush=True)

    cleanup_report = cleanup(merged_dir, f16)
    print(
        f"  cleanup: merged deleted={cleanup_report['merged_deleted']} "
        f"f16 deleted={cleanup_report['f16_deleted']}",
        flush=True,
    )

    # ---- versioned backups ------------------------------------------------
    backups = rotate_backups(out_adapter, keep=args.keep_backups)
    return {
        "out_gguf": str(out_gguf),
        "backups": [str(p) for p in backups],
        "merge_s": merge_seconds,
        "fix_tokenizer_s": fix_tokenizer_seconds,
        "quantize_s": quantize_seconds,
        "merge_quant_s": round(
            merge_seconds + fix_tokenizer_seconds + quantize_seconds, 1
        ),
        "verification": verification,
        "cleanup": cleanup_report,
    }


def main() -> None:
    args = parse_args()
    t_start = time.time()

    if args.stage == "train":
        payload = stage_train(args)
        TRAIN_STAGE_PATH.parent.mkdir(parents=True, exist_ok=True)
        TRAIN_STAGE_PATH.write_text(
            json.dumps(payload, indent=2, default=str), encoding="utf-8"
        )
        print(f"wrote {TRAIN_STAGE_PATH}", flush=True)
        return

    if args.stage == "export":
        payload = stage_export(args)
        write_final_log(args, payload, t_start)
        return

    # ---- all: train here, then export in a *fresh* process ---------------
    # The export stage has to merge a 4 GB FP32 checkpoint on the CPU, and
    # this box runs close to its commit limit: keeping the torch training
    # process alive next to the merge makes the mmap fail with
    # "The paging file is too small for this operation to complete".
    # Spawning the export as its own process releases the training process
    # completely first.
    payload = stage_train(args)
    TRAIN_STAGE_PATH.parent.mkdir(parents=True, exist_ok=True)
    TRAIN_STAGE_PATH.write_text(
        json.dumps(payload, indent=2, default=str), encoding="utf-8"
    )
    print(f"wrote {TRAIN_STAGE_PATH}", flush=True)

    gc_collect()
    cmd = [
        sys.executable,
        "-m",
        "ai_training.adaptive.adapt_model",
        "--stage", "export",
        "--out-adapter", str(args.out_adapter),
        "--out-gguf", str(args.out_gguf),
        "--results", str(args.results),
        "--keep-backups", str(args.keep_backups),
    ]
    print("  $ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=str(Path(__file__).resolve().parents[2]))


def write_final_log(
    args: argparse.Namespace, payload: Dict[str, object], t_start: float
) -> None:
    """Write ``phase5_adapt_log.json`` from the train and export stages."""
    train_payload: Dict[str, object] = {}
    if TRAIN_STAGE_PATH.exists():
        try:
            train_payload = json.loads(TRAIN_STAGE_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            train_payload = {}

    train_seconds = float(train_payload.get("train_s", 0.0))
    peak_vram = float(train_payload.get("peak_vram_gb", 0.0))
    relabel_s = float(train_payload.get("relabel_s", 0.0))
    merge_quant_s = float(payload.get("merge_quant_s", 0.0))

    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "device": train_payload.get("device", "cpu"),
        "start_adapter": train_payload.get("start_adapter", ""),
        "out_adapter": train_payload.get("out_adapter", str(args.out_adapter)),
        "out_gguf": payload.get("out_gguf", str(args.out_gguf)),
        "backups": payload.get("backups", []),
        "replay_mix": train_payload.get("replay_mix", str(args.replay)),
        "replay_windows": train_payload.get("replay_windows", 0),
        "relabel_s": relabel_s,
        "train_s": train_seconds,
        "merge_s": payload.get("merge_s", 0.0),
        "fix_tokenizer_s": payload.get("fix_tokenizer_s", 0.0),
        "quantize_s": payload.get("quantize_s", 0.0),
        "merge_quant_s": merge_quant_s,
        "total_s": (
            round(relabel_s + train_seconds + merge_quant_s, 1)
            if train_seconds > 0
            else round(time.time() - t_start, 1)
        ),
        "peak_vram_gb": peak_vram,
        "training": train_payload.get("train_report", {}),
        "verification": payload.get("verification", {}),
        "cleanup": payload.get("cleanup", {}),
    }
    out_path = Path(args.results)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"wrote {out_path}", flush=True)
    print(
        f"done: train {train_seconds:.0f}s | merge+quant "
        f"{merge_quant_s:.0f}s | total {report['total_s']:.0f}s",
        flush=True,
    )


def gc_collect() -> None:
    """Release the CUDA memory the training model held."""
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:  # pragma: no cover - torch is optional here
        pass


if __name__ == "__main__":
    main()
