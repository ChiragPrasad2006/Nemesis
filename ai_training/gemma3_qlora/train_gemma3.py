"""Phase 2 trainer: Gemma 3 1B QLoRA on the boxing windows.

Run with::

    D:\\MLops\\.venv\\Scripts\\python.exe -m ai_training.gemma3_qlora.train_gemma3

Defaults: stratified 80 000-window budget, 2 500 optimiser steps,
micro-batch 2 x gradient-accumulation 16 (effective batch 32).

Design notes
------------
* **Memory.** The full sequence produces a ``(B, 380, 262 144)`` logit
  tensor. Instead of materialising it, the forward pass is restricted to the
  42 logit positions that actually predict a RED_ACT token via
  ``logits_to_keep`` (an index tensor). This is *bit-identical* to the
  unrestricted forward (verified: max abs diff 0.0) and cuts the peak VRAM
  from 6.4 GB to 5.7 GB, which keeps the run inside the 8 GB card without
  gradient checkpointing.
* **Loss.** Only the RED_ACT positions contribute, using the verified causal
  shift ``logits[:, :-1]`` vs ``input_ids[:, 1:]`` masked by
  ``loss_mask[:, 1:]``. The index restriction is exactly the set of logit
  positions that the shift selects.
* **Checkpointing.** Only the PEFT adapter (LoRA + the 63 trainable token
  rows) is written - roughly 55 MB - never a merged 2 GB checkpoint.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from ..paths import (
    AI_ROOT,
    DATA_DIR,
    RESULTS_DIR,
    select_training_gpu,
)
from .config import (
    EMBED_MODULE_NAME,
    GEMMA_RED_ACT_TOKEN_IDS,
    LORA_TARGET_MODULES,
    ModelConfig,
    TrainConfig,
)
from .dataset import (
    NUM_CELLS,
    StratifiedSplit,
    load_stratified_split,
    make_dataloader,
    stratified_indices,
    supervised_logit_positions,
)

#: Where the adapters live (git-ignored).
CHECKPOINT_ROOT = AI_ROOT / "checkpoints" / "gemma3_qlora"
BEST_DIR = CHECKPOINT_ROOT / "best"
LAST_DIR = CHECKPOINT_ROOT / "last"

#: Fixed logit positions (the logits that predict the 42 RED_ACT tokens).
LOGIT_POSITIONS = torch.tensor(supervised_logit_positions(), dtype=torch.long)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--max-train-samples", type=int, default=80_000)
    p.add_argument("--max-steps", type=int, default=None,
                   help="optimizer steps (default: 2500, or full epoch if --full-epoch)")
    p.add_argument("--full-epoch", action="store_true",
                   help="train on every window of the training split")
    p.add_argument("--resume", type=str, default="",
                   help="checkpoint directory to resume from (restores step & optimizer)")
    p.add_argument("--init-from", type=str, default="",
                   help="adapter directory to initialize weights from with fresh optimizer & LR")
    p.add_argument("--micro-batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--eval-samples", type=int, default=2_000)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--attn-implementation", type=str, default="eager")
    p.add_argument("--gradient-checkpointing", action="store_true")
    p.add_argument("--optimizer", type=str, default="paged_adamw_8bit",
                   choices=["paged_adamw_8bit", "adamw_torch_fused"])
    p.add_argument("--max-minutes", type=float, default=0.0,
                   help="stop after this many minutes (0 = no limit)")
    p.add_argument("--no-eval", action="store_true")
    return p.parse_args()


# --------------------------------------------------------------------- model
def build_base_model(cfg: ModelConfig, attn_implementation: str = "eager"):
    """Load the 4-bit base model *without* the PEFT adapter.

    Used by the resume path: the saved adapter is then attached to this
    model, so the optimiser is built over the final parameters.
    """
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    bnb = BitsAndBytesConfig(
        load_in_4bit=cfg.load_in_4bit,
        bnb_4bit_quant_type=cfg.bnb_4bit_quant_type,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=cfg.bnb_4bit_use_double_quant,
    )
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_path,
        quantization_config=bnb,
        device_map={"": 0},
        dtype=torch.bfloat16,
        attn_implementation=attn_implementation,
    )
    model.config.use_cache = False
    return model


def build_model(cfg: ModelConfig, attn_implementation: str = "eager"):
    """Load the 4-bit base model and attach the LoRA + trainable-token adapter."""
    from peft import LoraConfig, get_peft_model

    model = build_base_model(cfg, attn_implementation=attn_implementation)

    lora = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        bias=cfg.lora_bias,
        task_type="CAUSAL_LM",
        target_modules=list(LORA_TARGET_MODULES),
        trainable_token_indices={EMBED_MODULE_NAME: list(cfg.trainable_token_indices)},
    )
    peft_model = get_peft_model(model, lora)
    return peft_model


def load_model_for_training(
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    resume: str = "",
    init_from: str = "",
    attn_implementation: str = "eager",
):
    """Build or load the PEFT model and return ``(model, start_step, best_metric, resumed_state)``."""
    if resume and init_from:
        raise ValueError("--resume and --init-from are mutually exclusive")

    start_step = 0
    best_metric = float("inf")
    resumed_state: Dict[str, object] = {}

    if resume:
        # The adapter is loaded onto the *base* model, so the optimiser and
        # the trainable-parameter list are built from the final model.
        resume_path = Path(resume)
        print(f"resuming from {resume_path}", flush=True)
        from peft import PeftModel

        base = build_base_model(model_cfg, attn_implementation=attn_implementation)
        model = PeftModel.from_pretrained(base, str(resume_path), is_trainable=True)
        resumed_state = load_trainer_state(resume_path)
        start_step = int(resumed_state.get("step", 0))
        best_metric = float(resumed_state.get("best_metric", float("inf")))
        print(f"resumed at step {start_step} (best_metric={best_metric:.4f})", flush=True)
    elif init_from:
        init_path = Path(init_from)
        print(f"initializing adapter weights from {init_path} (fresh optimizer & LR)", flush=True)
        from peft import PeftModel

        base = build_base_model(model_cfg, attn_implementation=attn_implementation)
        model = PeftModel.from_pretrained(base, str(init_path), is_trainable=True)
    else:
        model = build_model(model_cfg, attn_implementation=attn_implementation)

    model.train()
    if train_cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    return model, start_step, best_metric, resumed_state


def build_optimizer(name: str, params, lr: float, beta1: float, beta2: float,
                    weight_decay: float):
    """``paged_adamw_8bit`` by default; ``adamw_torch_fused`` as a fallback."""
    if name == "paged_adamw_8bit":
        import bitsandbytes as bnb

        return bnb.optim.PagedAdamW8bit(
            params,
            lr=lr,
            betas=(beta1, beta2),
            weight_decay=weight_decay,
        )
    return torch.optim.AdamW(
        params, lr=lr, betas=(beta1, beta2), weight_decay=weight_decay, fused=True
    )


def cosine_lr(step: int, total: int, warmup: int, base_lr: float,
              min_ratio: float) -> float:
    """Cosine schedule with a linear warmup."""
    if step < warmup:
        return base_lr * (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    progress = min(1.0, max(0.0, progress))
    cos = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_ratio + (1.0 - min_ratio) * cos)


# --------------------------------------------------------------------- eval
@torch.no_grad()
def evaluate(
    model,
    loader,
    device: torch.device,
    max_batches: Optional[int] = None,
) -> Dict[str, float]:
    """Masked CE / top-1 / top-3 over the RED_ACT candidates.

    The softmax is restricted to the 21 RED_ACT tokens (``<unused0> ..
    <unused20>``), which is the decision the policy actually makes - the same
    restriction the closed-loop policy applies when it samples an action.
    """
    model.eval()
    keep = LOGIT_POSITIONS.to(device)
    red_cols = torch.tensor(list(GEMMA_RED_ACT_TOKEN_IDS), dtype=torch.long, device=device)

    total_loss = 0.0
    total_tokens = 0
    hits1 = 0
    hits3 = 0
    batches = 0

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        out = model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                    logits_to_keep=keep)
        # out.logits: (B, 42, V) - the logits that predict the RED_ACT tokens.
        shift_logits = out.logits[:, :, red_cols].float()
        shift_labels = labels[:, 1:].index_select(1, keep)
        # The boxing label ids are 0..20 -> the Gemma ids are +6.
        targets = shift_labels - 6

        loss = torch.nn.functional.cross_entropy(
            shift_logits.reshape(-1, shift_logits.size(-1)), targets.reshape(-1),
            reduction="sum",
        )
        total_loss += float(loss)
        total_tokens += int(targets.numel())
        top3 = shift_logits.topk(3, dim=-1).indices
        hits1 += int((top3[:, :, 0] == targets).sum())
        hits3 += int((top3 == targets.unsqueeze(-1)).any(dim=-1).sum())
        batches += 1
        if max_batches is not None and batches >= max_batches:
            break

    model.train()
    return {
        "cross_entropy": total_loss / max(1, total_tokens),
        "top1_accuracy": hits1 / max(1, total_tokens),
        "top3_accuracy": hits3 / max(1, total_tokens),
        "supervised_tokens": total_tokens,
        "batches": batches,
    }


# -------------------------------------------------------------- checkpoints
def save_adapter(model, path: Path) -> None:
    """Save **only** the PEFT adapter (LoRA + trainable token rows)."""
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(path), safe_serialization=True)
    meta = path / "phase2_meta.json"
    meta.write_text(json.dumps({"saved_at": time.time()}, indent=2), encoding="utf-8")


def save_resumable_state(
    model,
    optimizer,
    path: Path,
    step: int,
    best_metric: float,
    train_cfg: TrainConfig,
    model_cfg: ModelConfig,
    extra: Dict[str, object],
) -> None:
    """Save the latest resumable state (adapter + optimizer + scheduler)."""
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(path), safe_serialization=True)
    torch.save(
        {
            "optimizer": optimizer.state_dict(),
            "step": step,
            "best_metric": best_metric,
            "train_config": train_cfg.to_dict(),
            "model_config": model_cfg.to_dict(),
            **extra,
        },
        path / "trainer_state.pt",
    )


def load_trainer_state(path: Path) -> Dict[str, object]:
    """Read the resumable trainer state from a checkpoint directory."""
    state_path = path / "trainer_state.pt"
    if not state_path.exists():
        raise FileNotFoundError(f"no trainer_state.pt in {path}")
    return torch.load(state_path, map_location="cpu", weights_only=False)


def restore_optimizer_state(optimizer, state: Dict[str, object]) -> None:
    """Restore the optimiser state from a resumable checkpoint."""
    if "optimizer" not in state:
        return
    try:
        optimizer.load_state_dict(state["optimizer"])
        print("  restored optimizer state", flush=True)
    except Exception as exc:  # pragma: no cover - defensive
        print(f"  warning: could not restore optimizer state ({exc}); continuing")


def rotate_checkpoints(root: Path, keep: int) -> None:
    """Keep only the ``keep`` most recent checkpoint directories."""
    if not root.exists():
        return
    checkpoints = sorted(
        [p for p in root.iterdir() if p.is_dir() and p.name.startswith("step_")],
        key=lambda p: int(p.name.split("_")[-1]),
    )
    for stale in checkpoints[:-keep] if keep > 0 else checkpoints:
        shutil.rmtree(stale, ignore_errors=True)


# --------------------------------------------------------------------- main
def main() -> None:
    args = parse_args()
    device_str = select_training_gpu()
    device = torch.device(device_str)
    print(f"device: {torch.cuda.get_device_name(0)}", flush=True)

    model_cfg = ModelConfig()
    train_cfg = TrainConfig(
        max_train_samples=args.max_train_samples,
        max_steps=args.max_steps if args.max_steps is not None else 2_500,
        full_epoch=args.full_epoch,
        micro_batch_size=args.micro_batch_size,
        grad_accum=args.grad_accum,
        learning_rate=args.lr,
        warmup_ratio=args.warmup_ratio,
        eval_every=args.eval_every,
        eval_samples=args.eval_samples,
        seed=args.seed,
        log_every=args.log_every,
        optimizer=args.optimizer,
        gradient_checkpointing=args.gradient_checkpointing,
        max_minutes=args.max_minutes,
    )
    if args.full_epoch:
        train_cfg.max_train_samples = 0  # 0 == "use every window"

    torch.manual_seed(train_cfg.seed)
    np.random.seed(train_cfg.seed)

    # ------------------------------------------------------------- data
    print("loading splits ...", flush=True)
    train_split = load_stratified_split("train", verbose=True)
    val_split = load_stratified_split("val", verbose=True)
    print(f"train windows={len(train_split):,} cells={NUM_CELLS}", flush=True)
    print(f"val windows={len(val_split):,}", flush=True)

    if train_cfg.full_epoch:
        train_indices = np.arange(len(train_split), dtype=np.int64)
        print(f"full epoch: {len(train_indices):,} training windows", flush=True)
        if args.max_steps is None:
            train_cfg.max_steps = math.ceil(len(train_indices) / train_cfg.effective_batch_size)
            print(f"full epoch max_steps={train_cfg.max_steps}", flush=True)
    else:
        train_indices = stratified_indices(
            train_split.cells, train_cfg.max_train_samples, seed=train_cfg.seed
        )
        print(f"stratified training subset: {len(train_indices):,} windows", flush=True)

    eval_indices = stratified_indices(
        val_split.cells, train_cfg.eval_samples, seed=train_cfg.seed
    )
    print(f"stratified eval subset: {len(eval_indices):,} windows", flush=True)

    loader = make_dataloader(
        train_split, train_indices, train_cfg.micro_batch_size, shuffle=True,
        seed=train_cfg.seed, num_workers=train_cfg.num_workers,
    )
    eval_loader = make_dataloader(
        val_split, eval_indices, train_cfg.micro_batch_size, shuffle=False,
        seed=train_cfg.seed, num_workers=0,
    )

    # ------------------------------------------------------------- model
    print("building model ...", flush=True)
    model, start_step, best_metric, resumed_state = load_model_for_training(
        model_cfg,
        train_cfg,
        resume=args.resume,
        init_from=args.init_from,
        attn_implementation=args.attn_implementation,
    )

    print(
        "gradient checkpointing: " + ("ON" if train_cfg.gradient_checkpointing else "OFF"),
        flush=True,
    )

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in trainable)
    print(f"trainable parameters: {n_params:,} "
          f"({len(trainable)} tensors)", flush=True)

    optimizer = build_optimizer(
        train_cfg.optimizer, trainable, train_cfg.learning_rate,
        train_cfg.beta1, train_cfg.beta2, train_cfg.weight_decay,
    )
    if resumed_state:
        restore_optimizer_state(optimizer, resumed_state)

    warmup_steps = max(1, int(train_cfg.max_steps * train_cfg.warmup_ratio))
    CHECKPOINT_ROOT.mkdir(parents=True, exist_ok=True)
    BEST_DIR.mkdir(parents=True, exist_ok=True)
    LAST_DIR.mkdir(parents=True, exist_ok=True)

    history: List[Dict[str, object]] = []
    step = start_step
    running_loss = 0.0
    running_steps = 0
    peak_vram = 0.0
    t_start = time.time()
    stop = False

    keep = LOGIT_POSITIONS.to(device)
    red_cols = torch.tensor(list(GEMMA_RED_ACT_TOKEN_IDS), dtype=torch.long, device=device)

    print(f"training for {train_cfg.max_steps} steps "
          f"(effective batch {train_cfg.effective_batch_size}) ...", flush=True)

    while step < train_cfg.max_steps and not stop:
        for batch in loader:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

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
            (loss / train_cfg.grad_accum).backward()
            running_loss += float(loss.detach())
            running_steps += 1

            if running_steps % train_cfg.grad_accum != 0:
                continue

            lr = cosine_lr(
                step, train_cfg.max_steps, warmup_steps,
                train_cfg.learning_rate, train_cfg.min_lr_ratio,
            )
            for group in optimizer.param_groups:
                group["lr"] = lr

            torch.nn.utils.clip_grad_norm_(trainable, train_cfg.max_grad_norm)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1

            peak_vram = max(peak_vram, torch.cuda.max_memory_allocated() / 1024**3)
            if step % train_cfg.log_every == 0:
                elapsed = time.time() - t_start
                print(
                    f"  step {step}/{train_cfg.max_steps} "
                    f"loss={running_loss / max(1, running_steps):.4f} "
                    f"lr={lr:.2e} "
                    f"vram={peak_vram:.2f} GB "
                    f"{(elapsed / step):.2f} s/step "
                    f"elapsed={elapsed / 60:.1f} min",
                    flush=True,
                )
                history.append({
                    "step": step,
                    "loss": running_loss / max(1, running_steps),
                    "lr": lr,
                    "peak_vram_gb": peak_vram,
                    "seconds_per_step": elapsed / step,
                })
                running_loss = 0.0
                running_steps = 0

            # ------------------------------------------------------ eval
            if (
                not args.no_eval
                and train_cfg.eval_every > 0
                and step % train_cfg.eval_every == 0
            ):
                metrics = evaluate(model, eval_loader, device)
                print(
                    f"  [eval] step {step}: ce={metrics['cross_entropy']:.4f} "
                    f"top1={metrics['top1_accuracy']:.4f} "
                    f"top3={metrics['top3_accuracy']:.4f} "
                    f"({metrics['supervised_tokens']:,} tokens)",
                    flush=True,
                )
                history.append({"step": step, "eval": metrics})
                if metrics["cross_entropy"] < best_metric:
                    best_metric = metrics["cross_entropy"]
                    save_adapter(model, BEST_DIR)
                    print(f"  [eval] new best (ce={best_metric:.4f}) -> {BEST_DIR}", flush=True)

            # -------------------------------------------------- checkpoint
            if step % train_cfg.eval_every == 0 or step >= train_cfg.max_steps:
                ckpt_dir = LAST_DIR / f"step_{step:06d}"
                save_resumable_state(
                    model, optimizer, ckpt_dir, step, best_metric,
                    train_cfg, model_cfg, {"history": history},
                )
                rotate_checkpoints(LAST_DIR, train_cfg.save_total_limit)
                print(f"  [ckpt] saved {ckpt_dir}", flush=True)

            if train_cfg.max_minutes > 0 and (time.time() - t_start) / 60 >= train_cfg.max_minutes:
                print(f"  time budget reached ({train_cfg.max_minutes} min)", flush=True)
                stop = True
                break

            # The step budget is checked *inside* the batch loop, otherwise a
            # short run would still complete a whole epoch.
            if step >= train_cfg.max_steps:
                break

    # ------------------------------------------------------------- finalise
    if best_metric == float("inf"):
        # No evaluation ran (e.g. --no-eval): still save the final adapter.
        save_adapter(model, BEST_DIR)
        best_metric = float("nan")

    wall = time.time() - t_start
    results = {
        "steps_completed": step,
        "max_steps": train_cfg.max_steps,
        "train_samples": int(len(train_indices)),
        "full_epoch": train_cfg.full_epoch,
        "effective_batch_size": train_cfg.effective_batch_size,
        "micro_batch_size": train_cfg.micro_batch_size,
        "grad_accum": train_cfg.grad_accum,
        "learning_rate": train_cfg.learning_rate,
        "warmup_steps": warmup_steps,
        "optimizer": train_cfg.optimizer,
        "trainable_parameters": n_params,
        "best_eval_cross_entropy": best_metric,
        "peak_vram_gb": peak_vram,
        "wall_seconds": round(wall, 1),
        "seconds_per_step": wall / max(1, step),
        "device": torch.cuda.get_device_name(0),
        "model_config": model_cfg.to_dict(),
        "train_config": train_cfg.to_dict(),
        "history": history,
        "best_dir": str(BEST_DIR),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "phase2_training.json"
    out_path.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    print(f"\nwrote {out_path}", flush=True)
    print(
        f"done: {step} steps, best eval CE={best_metric:.4f}, "
        f"peak VRAM {peak_vram:.2f} GB, {wall / 60:.1f} min",
        flush=True,
    )


if __name__ == "__main__":
    main()
