"""Part C evaluation: offline metrics + closed-loop bouts + latency.

Run with::

    D:\\MLops\\.venv\\Scripts\\python.exe -m ai_training.eval_baseline

Sections
--------
1. **Offline** - masked RED_ACT top-1 / top-3 accuracy and cross-entropy on
   the val and test splits, broken down by ``red_style``, plus the illegal
   stamina-gated move rate measured *before* and *after* 21-move legal logit
   masking.
2. **Closed loop** - the trained Mini-Transformer is plugged into
   ``boxing_sim`` as a live Red policy (legal stamina masking, temperature
   0.3, strict 9-token sliding window with chunk eviction) and run over 160
   stratified bouts (10 Blue archetypes x 4 Red styles).
3. **Latency** - single-step CUDA and CPU inference latency at a 380-token
   context, mean + p95 over 200 calls.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from .paths import (
    AI_ROOT,
    BOXING_SIM_ROOT,
    cache_dir,
    ensure_boxing_sim_on_path,
    merge_results,
    select_training_gpu,
)
from .mini_transformer.adapter import MiniTransformerRedPolicy
from .mini_transformer.config import ModelConfig
from .mini_transformer.data import (
    HEADER_TOKENS,
    RED_ACT_OFFSET,
    STYLE_TOKENS,
    TURN_TOKENS,
    TURNS_PER_WINDOW,
    WINDOW_TOKENS,
    load_split,
)
from .mini_transformer.masking import ALL_ACTION_IDS, GATED_ACTION_IDS, mask_logits
from .mini_transformer.model import MiniTransformer

ensure_boxing_sim_on_path()

from boxing_sim.actions import LOW_STAMINA_GATE, STAMINA_GATED  # noqa: E402
from boxing_sim.policies.blue import ARCHETYPES  # noqa: E402
from boxing_sim.policies.red import RED_STYLES  # noqa: E402
from boxing_sim.sim import Bout, TICKS_PER_ROUND  # noqa: E402
from boxing_sim.vocab import (  # noqa: E402
    ID_TO_SYMBOL,
    MOVE_ID,
    MOVE_TOKENS,
    STAM_ID,
    SYMBOL_TO_ID,
)

#: The best checkpoint. The canonical copy lives in the repo (and is
#: git-ignored); a second copy is kept on the D: drive next to the dataset
#: cache so the C: drive only ever holds one 54 MB file.
CHECKPOINT = AI_ROOT / "checkpoints" / "mini_transformer_best.pt"
CHECKPOINT_FALLBACK = cache_dir() / "mini_transformer" / "mini_transformer_best.pt"

#: The rule-based teacher's red win rate on the same 160-bout grid.
TEACHER_WIN_RATE = 0.731


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=str, default=str(CHECKPOINT))
    p.add_argument("--bouts", type=int, default=160)
    p.add_argument("--temperature", type=float, default=0.3)
    p.add_argument("--latency-runs", type=int, default=200)
    p.add_argument("--cpu-latency-runs", type=int, default=200)
    p.add_argument("--skip-closed-loop", action="store_true")
    p.add_argument("--skip-cpu-latency", action="store_true")
    p.add_argument("--seed", type=int, default=20240)
    return p.parse_args()


def load_checkpoint(path: str, device: torch.device) -> Tuple[MiniTransformer, dict]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ModelConfig.from_dict(ckpt["config"])
    model = MiniTransformer(cfg)
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()
    return model, ckpt


# ------------------------------------------------------------------- offline
@torch.no_grad()
def offline_metrics(
    model: MiniTransformer,
    tokens: np.ndarray,
    styles: np.ndarray,
    loss_mask: np.ndarray,
    device: torch.device,
    batch_size: int = 128,
    limit: int = 0,
) -> Dict[str, object]:
    """Masked RED_ACT accuracy / loss, plus the illegal-gated-move rate."""
    model.eval()
    n = tokens.shape[0] if limit <= 0 else min(limit, tokens.shape[0])
    mask_t = torch.from_numpy(loss_mask.astype(np.int64)).to(device)

    total_loss = 0.0
    total_tokens = 0
    top1 = 0
    top3 = 0
    # Illegal gated move rate: how often the argmax over the 21 legal action
    # tokens is a stamina-gated move while stamina is RS_LOW.
    illegal_before = 0
    illegal_after = 0
    rs_low_positions = 0

    per_style: Dict[str, Dict[str, float]] = {
        s: {"tokens": 0, "top1": 0, "top3": 0, "loss": 0.0, "illegal_before": 0,
            "illegal_after": 0, "rs_low": 0}
        for s in STYLE_TOKENS
    }
    style_ids = torch.from_numpy(styles.astype(np.int64)).to(device)

    for start in range(0, n, batch_size):
        chunk = tokens[start : start + batch_size]
        ids = torch.from_numpy(chunk.astype(np.int64)).to(device)
        b = ids.shape[0]
        masks = mask_t.unsqueeze(0).expand(b, -1)
        style_chunk = style_ids[start : start + batch_size]

        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(ids)
        logits = logits.float()

        shift_logits = logits[:, :-1, :]
        shift_labels = ids[:, 1:]
        shift_mask = masks[:, 1:].bool()
        if not bool(shift_mask.any()):
            continue
        ce = torch.nn.functional.cross_entropy(
            shift_logits.reshape(-1, shift_logits.size(-1)),
            shift_labels.reshape(-1),
            reduction="none",
        ).view(shift_labels.shape)
        masked_ce = ce * shift_mask
        total_loss += float(masked_ce.sum().item())
        total_tokens += int(shift_mask.sum())

        sel_logits = shift_logits[shift_mask]  # (M, 63)
        tgt = shift_labels[shift_mask]
        top3_idx = sel_logits.topk(3, dim=-1).indices
        hit1 = top3_idx[:, 0] == tgt
        hit3 = (top3_idx == tgt[:, None]).any(dim=-1)
        top1 += int(hit1.sum())
        top3 += int(hit3.sum())
        sel_ce = masked_ce[shift_mask]  # (M,) - one loss per supervised position

        # Style breakdown: map each supervised position back to its style.
        flat_style = style_chunk[:, None].expand_as(shift_mask)[shift_mask]
        for s_idx, s_name in enumerate(STYLE_TOKENS):
            sel = flat_style == s_idx
            if not bool(sel.any()):
                continue
            bucket = per_style[s_name]
            bucket["tokens"] += int(sel.sum())
            bucket["top1"] += int(hit1[sel].sum())
            bucket["top3"] += int(hit3[sel].sum())
            bucket["loss"] += float(sel_ce[sel].sum().item())

        # ---- illegal stamina-gated move rate -------------------------
        # For each supervised position, find the stamina token of the same
        # turn. Turn t occupies [HEADER + t*9, HEADER + t*9 + 9); the
        # stamina field is slot 3, and RED_ACT is slot 7.
        positions = shift_mask.nonzero(as_tuple=False)  # (M, 2) -> (batch, pos)
        if positions.numel():
            batch_idx = positions[:, 0]
            label_pos = positions[:, 1] + 1  # absolute index of the label
            turn_index = (label_pos - HEADER_TOKENS) // TURN_TOKENS
            turn_start = HEADER_TOKENS + turn_index * TURN_TOKENS
            stamina_pos = turn_start + 3  # slot 3 = stamina
            stamina_tokens = ids[batch_idx, stamina_pos]
            rs_low = stamina_tokens == STAM_ID["RS_LOW"]
            rs_low_positions += int(rs_low.sum())

            action_logits = sel_logits[:, list(ALL_ACTION_IDS)]
            argmax_before = action_logits.argmax(dim=-1)
            before_ids = torch.tensor(list(ALL_ACTION_IDS), device=action_logits.device)
            chosen_before = before_ids[argmax_before]
            gated_set = torch.tensor(list(GATED_ACTION_IDS), device=action_logits.device)
            is_gated = (chosen_before[:, None] == gated_set[None, :]).any(dim=-1)

            illegal_before += int((is_gated & rs_low).sum())

            # After masking: illegal moves are removed from the candidate set.
            # Vectorised: -inf every gated column on the RS_LOW rows only.
            allowed_all = torch.tensor(list(ALL_ACTION_IDS), device=action_logits.device)
            gated_cols = torch.tensor(
                [
                    int((allowed_all == gid).nonzero()[0])
                    for gid in GATED_ACTION_IDS
                ],
                dtype=torch.long,
                device=action_logits.device,
            )
            masked = action_logits.clone()
            # rows that are RS_LOW get -inf in the gated columns
            gated_block = masked.index_select(1, gated_cols)
            gated_block = gated_block.masked_fill(rs_low.unsqueeze(1), float("-inf"))
            masked.scatter_(1, gated_cols.unsqueeze(0).expand(masked.shape[0], -1), gated_block)
            after_ids = allowed_all[masked.argmax(dim=-1)]
            is_gated_after = (after_ids[:, None] == gated_set[None, :]).any(dim=-1)
            illegal_after += int((is_gated_after & rs_low).sum())

            for s_idx, s_name in enumerate(STYLE_TOKENS):
                sel_s = flat_style == s_idx
                if not bool(sel_s.any()):
                    continue
                per_style[s_name]["illegal_before"] += int((is_gated & rs_low & sel_s).sum())
                per_style[s_name]["illegal_after"] += int(
                    (is_gated_after & rs_low & sel_s).sum()
                )
                per_style[s_name]["rs_low"] += int((rs_low & sel_s).sum())

    style_report = {}
    for name, bucket in per_style.items():
        tok = max(1, bucket["tokens"])
        style_report[name] = {
            "tokens": bucket["tokens"],
            "top1_accuracy": bucket["top1"] / tok,
            "top3_accuracy": bucket["top3"] / tok,
            "cross_entropy": bucket["loss"] / tok,
            "rs_low_positions": bucket["rs_low"],
            "illegal_gated_rate_before_mask": (
                bucket["illegal_before"] / bucket["rs_low"] if bucket["rs_low"] else 0.0
            ),
            "illegal_gated_rate_after_mask": (
                bucket["illegal_after"] / bucket["rs_low"] if bucket["rs_low"] else 0.0
            ),
        }

    return {
        "windows": n,
        "supervised_tokens": total_tokens,
        "cross_entropy": total_loss / max(1, total_tokens),
        "top1_accuracy": top1 / max(1, total_tokens),
        "top3_accuracy": top3 / max(1, total_tokens),
        "rs_low_positions": rs_low_positions,
        "illegal_gated_rate_before_mask": illegal_before / max(1, rs_low_positions),
        "illegal_gated_rate_after_mask": illegal_after / max(1, rs_low_positions),
        "illegal_gated_count_before_mask": illegal_before,
        "illegal_gated_count_after_mask": illegal_after,
        "by_style": style_report,
    }


# --------------------------------------------------------------- closed loop
def run_closed_loop(
    model: MiniTransformer,
    device: torch.device,
    bouts: int,
    temperature: float,
    seed: int,
) -> Dict[str, object]:
    """Run the model as a live Red policy over a stratified bout grid."""
    from boxing_sim.policies.observation import Observation  # noqa: F401

    results = []
    for index in range(bouts):
        archetype = ARCHETYPES[index % len(ARCHETYPES)]
        style = RED_STYLES[(index // len(ARCHETYPES)) % len(RED_STYLES)]
        bout_seed = seed + index * 17

        bout = Bout(index, archetype, style, bout_seed)
        policy = MiniTransformerRedPolicy(
            model, style, device=device, temperature=temperature, seed=bout_seed
        )
        bout.red_policy = policy

        # Drive the bout manually so we can commit each resolved turn back
        # into the policy's sliding window.
        ko = False
        winner_red = False
        for round_no in range(1, 4):
            if ko:
                break
            bout.blue.round_reset(-0.8)
            bout.red.round_reset(0.8)
            if round_no > 1:
                policy.new_round()
            for tick in range(TICKS_PER_ROUND):
                ticks_left = TICKS_PER_ROUND - tick
                turn = len(bout.turns)
                obs = bout.observation(round_no, turn, ticks_left)

                b_was_windup = bout.blue.windup is not None
                r_was_windup = bout.red.windup is not None
                red_id, prediction = policy.observe_decision(obs)
                blue_action = bout.blue_policy.decide(obs)
                red_action = ID_TO_SYMBOL[red_id]

                from boxing_sim.resolution import resolve_turn

                bout._face_off()
                events = resolve_turn(bout.blue, bout.red, blue_action, red_action, bout.rng)
                resolved_blue = "N_IDL" if b_was_windup else events.resolved_blue
                resolved_red = "N_IDL" if r_was_windup else events.resolved_red

                from boxing_sim.sim import TurnRecord

                record = TurnRecord(
                    obs_tokens=(
                        obs.dist,
                        obs.ring,
                        obs.angle,
                        obs.red_stamina,
                        obs.status,
                        obs.hp_diff,
                        obs.clock,
                    ),
                    red_action=resolved_red,
                    blue_action=resolved_blue,
                    round_no=round_no,
                    turn=turn,
                    red_stamina_before=bout.red.stamina,
                    blue_stamina_before=bout.blue.stamina,
                    red_prediction=prediction,
                )
                bout.turns.append(record)
                policy.commit(resolved_red, resolved_blue)
                bout.blue_history.append(resolved_blue)
                bout.red_history.append(resolved_red)

                if bout.blue.hp <= 0.0:
                    ko, winner_red = True, True
                    break
                if bout.red.hp <= 0.0:
                    ko, winner_red = True, False
                    break
        if not ko:
            winner_red = bout.red.hp > bout.blue.hp

        results.append(
            {
                "bout_id": index,
                "blue_archetype": archetype,
                "red_style": style,
                "red_win": bool(winner_red),
                "ko": ko,
                "turns": len(bout.turns),
                "red_hp": bout.red.hp,
                "blue_hp": bout.blue.hp,
                "records": bout.turns,
            }
        )

    wins = sum(1 for r in results if r["red_win"])
    win_rate = wins / len(results)

    by_style: Dict[str, Dict[str, float]] = {}
    for style in RED_STYLES:
        subset = [r for r in results if r["red_style"] == style]
        by_style[style] = {
            "bouts": len(subset),
            "red_win_rate": sum(1 for r in subset if r["red_win"]) / max(1, len(subset)),
        }

    # STYLE_ADAPTIVE counter-accuracy lift: how often Red's action was a
    # legal counter to Blue's *actual* action (post-hoc, for measurement).
    def counter_accuracy(records, low: int, high: int) -> Tuple[float, int]:
        from boxing_sim.actions import CLEAN_BEATS

        turns = hits = 0
        for rec in records:
            if not (low <= rec.turn <= high):
                continue
            turns += 1
            answers = CLEAN_BEATS.get(rec.blue_action, set())
            if rec.red_action in answers:
                hits += 1
        return (hits / turns if turns else 0.0), turns

    adaptive_records = []
    for r in results:
        if r["red_style"] == "STYLE_ADAPTIVE":
            adaptive_records.extend(r["records"])
    early_acc, early_turns = counter_accuracy(adaptive_records, 0, 10)
    late_acc, late_turns = counter_accuracy(adaptive_records, 20, 41)

    # Illegal stamina-gated moves actually committed while RS_LOW.
    illegal_committed = 0
    rs_low_turns = 0
    for r in results:
        for rec in r["records"]:
            if rec.obs_tokens[3] == "RS_LOW":
                rs_low_turns += 1
                if rec.red_action in STAMINA_GATED:
                    illegal_committed += 1

    return {
        "bouts": len(results),
        "red_win_rate": win_rate,
        "red_wins": wins,
        "teacher_win_rate": TEACHER_WIN_RATE,
        "win_rate_delta_vs_teacher": win_rate - TEACHER_WIN_RATE,
        "ko_bouts": sum(1 for r in results if r["ko"]),
        "avg_turns": sum(r["turns"] for r in results) / max(1, len(results)),
        "by_style": by_style,
        "adaptive_counter_accuracy_turns_0_10": early_acc,
        "adaptive_counter_accuracy_turns_20_41": late_acc,
        "adaptive_counter_accuracy_lift": late_acc - early_acc,
        "adaptive_turns_0_10": early_turns,
        "adaptive_turns_20_41": late_turns,
        "illegal_gated_committed": illegal_committed,
        "rs_low_turns": rs_low_turns,
        "illegal_gated_committed_rate": illegal_committed / max(1, rs_low_turns),
        "temperature": temperature,
    }


# ------------------------------------------------------------------- latency
@torch.no_grad()
def measure_inference_latency(
    model: MiniTransformer,
    device: torch.device,
    runs: int,
    context: int = WINDOW_TOKENS,
) -> Dict[str, float]:
    """Single-step latency at a fixed context length."""
    model.eval()
    ids = torch.randint(0, 63, (1, context), device=device, dtype=torch.long)

    def one_pass():
        model(ids)

    for _ in range(20):
        one_pass()
    if device.type == "cuda":
        torch.cuda.synchronize()

    timings: List[float] = []
    for _ in range(runs):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        one_pass()
        if device.type == "cuda":
            torch.cuda.synchronize()
        timings.append((time.perf_counter() - t0) * 1000.0)

    ordered = sorted(timings)
    p95 = ordered[max(0, int(round(0.95 * (len(ordered) - 1))))]
    return {
        "runs": runs,
        "context_tokens": context,
        "mean_ms": statistics.fmean(timings),
        "p50_ms": ordered[len(ordered) // 2],
        "p95_ms": p95,
        "min_ms": ordered[0],
        "max_ms": ordered[-1],
    }


def main() -> None:
    args = parse_args()
    device_str = select_training_gpu()
    device = torch.device(device_str)
    print(f"device: {torch.cuda.get_device_name(0)}")

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists() and ckpt_path == CHECKPOINT:
        ckpt_path = CHECKPOINT_FALLBACK
    if not ckpt_path.exists():
        raise SystemExit(
            f"checkpoint not found: {ckpt_path}\n"
            "Run: D:\\MLops\\.venv\\Scripts\\python.exe -m ai_training.train_mini_transformer"
        )
    model, ckpt = load_checkpoint(str(ckpt_path), device)
    print(
        f"loaded checkpoint {ckpt_path.name} (epoch {ckpt.get('epoch')}, "
        f"best_val={ckpt.get('best_val')})"
    )

    results: Dict[str, object] = {
        "checkpoint": str(ckpt_path),
        "checkpoint_epoch": ckpt.get("epoch"),
        "best_val_loss": ckpt.get("best_val"),
        "model_config": ckpt.get("config"),
        "device": torch.cuda.get_device_name(0),
    }

    # ------------------------------------------------------------- offline
    offline: Dict[str, object] = {}
    for split in ("val", "test"):
        arr = load_split(split, verbose=False)
        print(f"evaluating {split} ({len(arr):,} windows)...", flush=True)
        offline[split] = offline_metrics(
            model, arr.tokens, arr.styles, arr.loss_mask, device
        )
        m = offline[split]
        print(
            f"  {split}: ce={m['cross_entropy']:.4f} top1={m['top1_accuracy']:.4f} "
            f"top3={m['top3_accuracy']:.4f} "
            f"illegal before={m['illegal_gated_rate_before_mask']:.4f} "
            f"after={m['illegal_gated_rate_after_mask']:.4f}"
        )
    results["offline"] = offline

    # --------------------------------------------------------- closed loop
    if not args.skip_closed_loop:
        print(f"running {args.bouts} closed-loop bouts...", flush=True)
        t0 = time.time()
        closed = run_closed_loop(model, device, args.bouts, args.temperature, args.seed)
        closed["wall_seconds"] = round(time.time() - t0, 1)
        print(
            f"  red win rate {closed['red_win_rate']:.3f} "
            f"(teacher {TEACHER_WIN_RATE}) | adaptive lift "
            f"{closed['adaptive_counter_accuracy_lift']:+.3f}"
        )
        results["closed_loop"] = closed

    # ------------------------------------------------------------- latency
    latency: Dict[str, object] = {}
    latency["cuda"] = measure_inference_latency(model, device, args.latency_runs)
    print(
        f"  CUDA latency mean={latency['cuda']['mean_ms']:.3f}ms "
        f"p95={latency['cuda']['p95_ms']:.3f}ms"
    )
    if not args.skip_cpu_latency:
        cpu_model = MiniTransformer(ModelConfig.from_dict(ckpt["config"]))
        cpu_model.load_state_dict(ckpt["model"])
        cpu_model.eval()
        latency["cpu"] = measure_inference_latency(
            cpu_model, torch.device("cpu"), args.cpu_latency_runs
        )
        print(
            f"  CPU  latency mean={latency['cpu']['mean_ms']:.3f}ms "
            f"p95={latency['cpu']['p95_ms']:.3f}ms"
        )
    results["latency"] = latency

    path = merge_results("part_c_evaluation", results)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
