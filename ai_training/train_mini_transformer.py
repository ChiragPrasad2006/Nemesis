"""Train the Mini-Transformer baseline on the boxing windows.

Run with::

    D:\\MLops\\.venv\\Scripts\\python.exe -m ai_training.train_mini_transformer

Everything is pinned to the RTX 5060 Ti (cuda:0); the script refuses to run
on any other device. Only the best validation checkpoint is kept, on the
D: drive, so the 17 GB free on C: are not touched by the weights.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from .paths import (
    AI_ROOT,
    BOXING_SIM_ROOT,
    REQUIRED_GPU_NAME,
    cache_dir,
    merge_results,
    select_training_gpu,
)
from .mini_transformer.config import ModelConfig, TrainConfig
from .mini_transformer.data import (
    HEADER_TOKENS,
    RED_ACT_OFFSET,
    STYLE_TOKENS,
    TURN_TOKENS,
    TURNS_PER_WINDOW,
    WINDOW_TOKENS,
    load_split,
)
from .mini_transformer.model import MiniTransformer, masked_lm_loss

CHECKPOINT_DIR = cache_dir() / "mini_transformer"


def build_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup-steps", type=int, default=400)
    p.add_argument("--max-minutes", type=float, default=18.0)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--eval-limit", type=int, default=0, help="0 = full val split")
    p.add_argument("--train-limit", type=int, default=0, help="0 = full train split")
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--n-layers", type=int, default=6)
    p.add_argument("--n-heads", type=int, default=8)
    p.add_argument("--d-ff", type=int, default=640)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--resume", type=str, default="")
    p.add_argument("--no-compile", action="store_true", help="disable torch.compile")
    p.add_argument("--out", type=str, default=str(CHECKPOINT_DIR / "mini_transformer_best.pt"))
    return p.parse_args()


def cosine_lr(step: int, total: int, warmup: int, base_lr: float, min_ratio: float) -> float:
    if step < warmup:
        return base_lr * (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    progress = min(1.0, max(0.0, progress))
    return base_lr * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress)))


@torch.no_grad()
def evaluate(
    model: MiniTransformer,
    tokens: np.ndarray,
    loss_mask: np.ndarray,
    device: torch.device,
    batch_size: int = 128,
    limit: int = 0,
) -> Dict[str, float]:
    """Masked cross-entropy over the RED_ACT positions."""
    model.eval()
    n = tokens.shape[0] if limit <= 0 else min(limit, tokens.shape[0])
    total_loss = 0.0
    total_tokens = 0
    correct = 0
    correct3 = 0
    mask_t = torch.from_numpy(loss_mask.astype(np.int64)).to(device)
    for start in range(0, n, batch_size):
        chunk = tokens[start : start + batch_size]
        ids = torch.from_numpy(chunk.astype(np.int64)).to(device)
        b = ids.shape[0]
        masks = mask_t.unsqueeze(0).expand(b, -1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(ids)
        loss_sum, ntok = masked_lm_loss(logits.float(), ids, masks)
        total_loss += float(loss_sum)
        total_tokens += ntok
        # top-1 / top-3 at the supervised positions
        shift_logits = logits[:, :-1, :].float()
        shift_labels = ids[:, 1:]
        shift_mask = masks[:, 1:].bool()
        if bool(shift_mask.any()):
            sel = shift_logits[shift_mask]
            tgt = shift_labels[shift_mask]
            top3 = sel.topk(3, dim=-1).indices
            correct += int((top3[:, 0] == tgt).sum())
            correct3 += int((top3 == tgt[:, None]).any(dim=-1).sum())
    model.train()
    return {
        "loss": total_loss / max(1, total_tokens),
        "top1": correct / max(1, total_tokens),
        "top3": correct3 / max(1, total_tokens),
        "tokens": total_tokens,
        "windows": n,
    }


def main() -> None:
    args = build_args()
    device_str = select_training_gpu()
    device = torch.device(device_str)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    print(f"device: {torch.cuda.get_device_name(0)} ({device})")
    print(f"torch: {torch.__version__}")

    cfg = ModelConfig(
        vocab_size=63,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        max_seq_len=384,
        dropout=args.dropout,
    )
    tcfg = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        warmup_steps=args.warmup_steps,
        seed=args.seed,
        max_minutes=args.max_minutes,
        device=device_str,
    )

    print("loading datasets (first run builds the uint8 cache on D:)...", flush=True)
    t0 = time.time()
    train_split = load_split("train", verbose=True)
    val_split = load_split("val", verbose=True)
    print(f"data ready in {time.time() - t0:.0f}s", flush=True)

    model = MiniTransformer(cfg).to(device)
    n_params = model.num_parameters()
    print(f"model params: {n_params:,} (d_model={cfg.d_model}, layers={cfg.n_layers})")
    if not (3_000_000 <= n_params <= 5_500_000):
        print(f"WARNING: parameter count {n_params:,} outside the 3M-5M target")

    # torch.compile gives ~2.2x on this card (197ms -> 90ms/step) and also
    # lowers peak VRAM (4.5GB -> 3.1GB), which keeps 4 epochs inside the
    # 15-20 minute budget.
    train_model = model
    if not args.no_compile:
        train_model = torch.compile(model, dynamic=False)
        print("torch.compile enabled")

    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        (no_decay if param.ndim <= 1 else decay).append(param)
    optimizer = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": tcfg.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=tcfg.lr,
        betas=(tcfg.beta1, tcfg.beta2),
        eps=1e-8,
        fused=True,
    )

    start_epoch = 0
    best_val = float("inf")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if args.resume and Path(args.resume).exists():
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt.get("epoch", 0) + 1
        best_val = ckpt.get("best_val", float("inf"))
        print(f"resumed from {args.resume} at epoch {start_epoch}")

    tokens = train_split.tokens
    n_train = tokens.shape[0] if args.train_limit <= 0 else min(args.train_limit, tokens.shape[0])
    mask_np = train_split.loss_mask
    mask_t = torch.from_numpy(mask_np.astype(np.int64)).to(device)

    steps_per_epoch = n_train // tcfg.batch_size
    total_steps = steps_per_epoch * tcfg.epochs
    print(
        f"train windows={n_train:,} steps/epoch={steps_per_epoch:,} total={total_steps:,}",
        flush=True,
    )

    history: List[Dict[str, float]] = []
    global_step = start_epoch * steps_per_epoch
    deadline = time.time() + tcfg.max_minutes * 60
    stopped_early = False
    lr = tcfg.lr

    for epoch in range(start_epoch, tcfg.epochs):
        model.train()
        rng = np.random.default_rng(tcfg.seed + epoch)
        order = rng.permutation(n_train)
        epoch_loss = 0.0
        epoch_tokens = 0
        t_epoch = time.time()
        for step in range(steps_per_epoch):
            idx = order[step * tcfg.batch_size : (step + 1) * tcfg.batch_size]
            chunk = tokens[idx]
            ids = torch.from_numpy(chunk.astype(np.int64)).to(device)
            masks = mask_t.unsqueeze(0).expand(ids.shape[0], -1)

            lr = cosine_lr(global_step, total_steps, tcfg.warmup_steps, tcfg.lr, tcfg.min_lr_ratio)
            for group in optimizer.param_groups:
                group["lr"] = lr

            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = train_model(ids)
            loss_sum, ntok = masked_lm_loss(logits.float(), ids, masks)
            loss = loss_sum / max(1, ntok)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
            optimizer.step()

            epoch_loss += float(loss_sum.detach())
            epoch_tokens += ntok
            global_step += 1

            if (step + 1) % 500 == 0:
                elapsed = time.time() - t_epoch
                print(
                    f"  epoch {epoch + 1} step {step + 1}/{steps_per_epoch} "
                    f"loss={float(loss):.4f} lr={lr:.2e} "
                    f"({elapsed:.0f}s, eta_epoch={elapsed / (step + 1) * (steps_per_epoch - step - 1):.0f}s)",
                    flush=True,
                )
            if time.time() > deadline:
                print("  time budget reached - stopping early", flush=True)
                stopped_early = True
                break

        train_loss = epoch_loss / max(1, epoch_tokens)
        val = evaluate(
            model,
            val_split.tokens,
            val_split.loss_mask,
            device,
            batch_size=tcfg.batch_size,
            limit=args.eval_limit,
        )
        entry = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val["loss"],
            "val_top1": val["top1"],
            "val_top3": val["top3"],
            "lr": lr,
            "epoch_seconds": round(time.time() - t_epoch, 1),
        }
        history.append(entry)
        print(
            f"epoch {epoch + 1}: train_loss={train_loss:.4f} val_loss={val['loss']:.4f} "
            f"val_top1={val['top1']:.4f} val_top3={val['top3']:.4f} "
            f"({entry['epoch_seconds']:.0f}s)",
            flush=True,
        )

        if val["loss"] < best_val:
            best_val = val["loss"]
            payload = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "config": cfg.to_dict(),
                "epoch": epoch,
                "best_val": best_val,
                "history": history,
            }
            torch.save(payload, out_path)
            print(f"  saved best checkpoint -> {out_path}", flush=True)
            # Mirror the best checkpoint into the repo (git-ignored) so the
            # deliverable lives at the documented path.
            repo_copy = AI_ROOT / "checkpoints" / out_path.name
            repo_copy.parent.mkdir(parents=True, exist_ok=True)
            torch.save(payload, repo_copy)
            print(f"  copied to {repo_copy}", flush=True)

        if stopped_early:
            break

    final = {
        "checkpoint": str(out_path),
        "params": n_params,
        "model_config": cfg.to_dict(),
        "train_config": tcfg.to_dict(),
        "epochs_run": len(history),
        "stopped_early": stopped_early,
        "best_val_loss": best_val,
        "history": history,
        "device": torch.cuda.get_device_name(0),
    }
    merge_results("part_c_training", final)
    print(json.dumps(final, indent=2)[:2000])
    print(f"\nbest val loss: {best_val:.4f}")


if __name__ == "__main__":
    main()
