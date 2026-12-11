"""Part B - head-to-head evaluation of the Gemma 3 1B QLoRA policy.

Run with::

    D:\\MLops\\.venv\\Scripts\\python.exe -m ai_training.eval_gemma3

Sections
--------
1. **Offline** - masked RED_ACT cross-entropy, top-1 / top-3 accuracy and the
   per-style breakdown on the full ``val`` and ``test`` splits, plus the
   illegal stamina-gated move rate measured *before* and *after* the 21-move
   legal logit masking.
2. **Closed loop** - the fine-tuned Gemma 3 policy is plugged into
   ``boxing_sim`` as a live Red policy (legal stamina masking, temperature
   0.3, strict 9-token sliding window with chunk eviction, persistent
   no-leakage KV cache) and run over the same 160 stratified bouts as Phase 1
   (10 Blue archetypes x 4 Red styles, seed 20240).
3. **Report** - writes ``ai_training/results/phase2_comparison.json`` and
   ``ai_training/results/phase2_report.md`` (Teacher vs Mini-Transformer vs
   Gemma 3 1B QLoRA).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from .paths import (
    AI_ROOT,
    RESULTS_DIR,
    ensure_boxing_sim_on_path,
    select_training_gpu,
)

ensure_boxing_sim_on_path()

from boxing_sim.actions import LOW_STAMINA_GATE, STAMINA_GATED  # noqa: E402
from boxing_sim.policies.blue import ARCHETYPES  # noqa: E402
from boxing_sim.policies.red import RED_STYLES  # noqa: E402
from boxing_sim.sim import Bout, TICKS_PER_ROUND  # noqa: E402
from boxing_sim.vocab import ID_TO_SYMBOL, SYMBOL_TO_ID  # noqa: E402

from .gemma3_qlora.adapter import (  # noqa: E402
    BatchedGemma3RedPolicies,
    Gemma3RedPolicy,
    load_adapter,
)
from .gemma3_qlora.config import (  # noqa: E402
    GEMMA_RED_ACT_TOKEN_IDS,
    GEMMA_UNUSED_BASE,
    EvalConfig,
)
from .gemma3_qlora.dataset import (  # noqa: E402
    NUM_CELLS,
    load_stratified_split,
    make_dataloader,
    stratified_indices,
    supervised_logit_positions,
)
from .mini_transformer.masking import ALL_ACTION_IDS  # noqa: E402
from .mini_transformer.data import (  # noqa: E402
    HEADER_TOKENS,
    STYLE_TOKENS,
    TURN_TOKENS,
)

BEST_ADAPTER = Path(__file__).resolve().parent / "checkpoints" / "gemma3_qlora" / "best"

#: The Phase 1 reference numbers this run is compared against.
PHASE1_METRICS = Path(__file__).resolve().parent / "results" / "phase1_metrics.json"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--adapter", type=str, default=str(BEST_ADAPTER))
    p.add_argument("--bouts", type=int, default=160)
    p.add_argument("--temperature", type=float, default=0.3)
    p.add_argument("--seed", type=int, default=20240)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--max-val-windows", type=int, default=0,
                   help="0 = the whole split")
    p.add_argument("--skip-closed-loop", action="store_true")
    p.add_argument("--closed-loop-group", type=int, default=8,
                   help="bouts per batched group (1 = unbatched)")
    p.add_argument("--no-batched-closed-loop", action="store_true",
                   help="force the unbatched one-policy-per-bout driver")
    p.add_argument("--skip-offline", action="store_true")
    p.add_argument("--offline-cache", type=str, default="",
                   help="JSON file to cache/reuse the offline metrics in")
    p.add_argument("--baseline-comparison", type=str,
                   default=str(AI_ROOT / "results" / "phase2_80k_comparison.json"),
                   help="earlier comparison JSON to show as the baseline column "
                        "(default: the 80k Gemma 3 run)")
    p.add_argument("--attn-implementation", type=str, default="eager")
    return p.parse_args()


# ------------------------------------------------------------------- offline
@torch.no_grad()
def offline_metrics(
    model,
    split,
    device: torch.device,
    batch_size: int = 2,
    limit: int = 0,
) -> Dict[str, object]:
    """Masked RED_ACT CE / top-1 / top-3 + the illegal-gated-move rate.

    The illegal rate is measured over the 21 RED_ACT candidates: the argmax
    *before* masking may be a stamina-gated move while stamina is RS_LOW,
    while after masking those three moves are removed from the candidate set.
    """
    model.eval()
    keep = torch.as_tensor(supervised_logit_positions(), dtype=torch.long, device=device)
    red_cols = torch.as_tensor(list(GEMMA_RED_ACT_TOKEN_IDS), dtype=torch.long, device=device)
    # Column index of each stamina-gated move *within* the 21 RED_ACT
    # candidate columns. The dataset stores Gemma ids (offset by 6), so the
    # comparisons below all happen in Gemma id space.
    gated_cols = torch.as_tensor(
        [
            ALL_ACTION_IDS.index(SYMBOL_TO_ID[name])
            for name in sorted(STAMINA_GATED)
        ],
        dtype=torch.long,
        device=device,
    )
    # ``RS_LOW`` in Gemma id space (the dataset is offset by
    # ``GEMMA_UNUSED_BASE``).
    rs_low_id = SYMBOL_TO_ID["RS_LOW"] + GEMMA_UNUSED_BASE

    n = len(split) if limit <= 0 else min(limit, len(split))
    indices = np.arange(n, dtype=np.int64)
    # The eval covers *every* window, so the last partial batch is kept.
    loader = make_dataloader(split, indices, batch_size, shuffle=False, drop_last=False)

    total_loss = 0.0
    total_tokens = 0
    hits1 = 0
    hits3 = 0
    illegal_before = 0
    illegal_after = 0
    rs_low_positions = 0

    per_style: Dict[str, Dict[str, float]] = {
        s: {"tokens": 0, "top1": 0, "top3": 0, "loss": 0.0,
            "illegal_before": 0, "illegal_after": 0, "rs_low": 0}
        for s in STYLE_TOKENS
    }
    style_ids = torch.as_tensor(split.styles.astype(np.int64), device=device)

    offset = 0
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        out = model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                    logits_to_keep=keep)
        # (B, 42, 21) - the RED_ACT logits at the supervised positions.
        action_logits = out.logits[:, :, red_cols].float()
        targets = labels[:, 1:].index_select(1, keep) - 6

        loss = torch.nn.functional.cross_entropy(
            action_logits.reshape(-1, action_logits.size(-1)), targets.reshape(-1),
            reduction="none",
        ).view(targets.shape)
        total_loss += float(loss.sum())
        total_tokens += int(targets.numel())

        top3 = action_logits.topk(3, dim=-1).indices
        hit1 = top3[:, :, 0] == targets
        hit3 = (top3 == targets.unsqueeze(-1)).any(dim=-1)
        hits1 += int(hit1.sum())
        hits3 += int(hit3.sum())

        # Style breakdown: every supervised position belongs to the style of
        # its window. The loader is sequential (shuffle=False), so the styles
        # are consumed in order.
        style_chunk = style_ids[offset : offset + input_ids.shape[0]]
        offset += input_ids.shape[0]
        flat_style = style_chunk[:, None].expand_as(targets)

        # ---- illegal stamina-gated move rate ---------------------------
        # The stamina of turn t is at slot 3 of the 9-token turn block; the
        # RED_ACT label of turn t is at slot 7. The label positions are
        # 2 + 9*t + 7, so the turn start is label_pos - 7 and the stamina
        # sits at label_pos - 4.
        positions = torch.as_tensor(
            supervised_logit_positions(), dtype=torch.long, device=device
        )
        stamina_pos = (positions + 1) - 4
        stamina_tokens = input_ids.index_select(1, stamina_pos)
        rs_low = stamina_tokens == rs_low_id
        rs_low_positions += int(rs_low.sum())

        argmax_before = action_logits.argmax(dim=-1)
        is_gated_before = (argmax_before.unsqueeze(-1) == gated_cols).any(dim=-1)
        illegal_before += int((is_gated_before & rs_low).sum())

        masked = action_logits.clone()
        masked[:, :, gated_cols] = torch.where(
            rs_low.unsqueeze(-1),
            torch.full_like(masked[:, :, gated_cols], float("-inf")),
            masked[:, :, gated_cols],
        )
        argmax_after = masked.argmax(dim=-1)
        is_gated_after = (argmax_after.unsqueeze(-1) == gated_cols).any(dim=-1)
        illegal_after += int((is_gated_after & rs_low).sum())

        for s_idx, s_name in enumerate(STYLE_TOKENS):
            sel = flat_style == s_idx
            if not bool(sel.any()):
                continue
            bucket = per_style[s_name]
            bucket["tokens"] += int(sel.sum())
            bucket["top1"] += int(hit1[sel].sum())
            bucket["top3"] += int(hit3[sel].sum())
            bucket["loss"] += float(loss[sel].sum())
            bucket["illegal_before"] += int((is_gated_before & rs_low & sel).sum())
            bucket["illegal_after"] += int((is_gated_after & rs_low & sel).sum())
            bucket["rs_low"] += int((rs_low & sel).sum())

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
        "top1_accuracy": hits1 / max(1, total_tokens),
        "top3_accuracy": hits3 / max(1, total_tokens),
        "rs_low_positions": rs_low_positions,
        "illegal_gated_rate_before_mask": illegal_before / max(1, rs_low_positions),
        "illegal_gated_rate_after_mask": illegal_after / max(1, rs_low_positions),
        "illegal_gated_count_before_mask": illegal_before,
        "illegal_gated_count_after_mask": illegal_after,
        "by_style": style_report,
    }


# --------------------------------------------------------------- closed loop
def run_closed_loop(
    model,
    device: torch.device,
    bouts: int,
    temperature: float,
    seed: int,
    progress_every: int = 10,
) -> Dict[str, object]:
    """Run the model as a live Red policy over the stratified bout grid."""
    from boxing_sim.resolution import resolve_turn
    from boxing_sim.sim import TurnRecord

    results = []
    t0 = time.time()
    illegal_proposed = 0
    rs_low_decisions = 0
    for index in range(bouts):
        archetype = ARCHETYPES[index % len(ARCHETYPES)]
        style = RED_STYLES[(index // len(ARCHETYPES)) % len(RED_STYLES)]
        bout_seed = seed + index * 17

        bout = Bout(index, archetype, style, bout_seed)
        policy = Gemma3RedPolicy(
            model, style, device=device, temperature=temperature, seed=bout_seed
        )
        bout.red_policy = policy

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

                # The action the *policy* proposed, before the simulator
                # sanitises it. ``resolve_turn`` rewrites an illegal
                # stamina-gated move to ``N_IDL``, so the recorded
                # ``red_action`` can never show a violation - this is the
                # only way to actually measure the policy's own masking.
                if obs.red_stamina == "RS_LOW" and red_action in STAMINA_GATED:
                    illegal_proposed += 1
                if obs.red_stamina == "RS_LOW":
                    rs_low_decisions += 1

                bout._face_off()
                events = resolve_turn(bout.blue, bout.red, blue_action, red_action, bout.rng)
                resolved_blue = "N_IDL" if b_was_windup else events.resolved_blue
                resolved_red = "N_IDL" if r_was_windup else events.resolved_red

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
        if progress_every and (index + 1) % progress_every == 0:
            wins = sum(1 for r in results if r["red_win"])
            print(
                f"  bout {index + 1}/{bouts} | win rate {wins / len(results):.3f} "
                f"| {time.time() - t0:.0f}s",
                flush=True,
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

    return _summarise_closed_loop(
        results, illegal_proposed, rs_low_decisions, temperature, t0
    )


def _summarise_closed_loop(
    results: List[Dict[str, object]],
    illegal_proposed: int,
    rs_low_decisions: int,
    temperature: float,
    t0: float,
) -> Dict[str, object]:
    """Turn the per-bout records into the reported metrics.

    Shared by the unbatched and the batched drivers so both report exactly
    the same numbers.
    """
    wins = sum(1 for r in results if r["red_win"])
    win_rate = wins / len(results) if results else 0.0

    by_style: Dict[str, Dict[str, float]] = {}
    for style in RED_STYLES:
        subset = [r for r in results if r["red_style"] == style]
        by_style[style] = {
            "bouts": len(subset),
            "red_win_rate": sum(1 for r in subset if r["red_win"]) / max(1, len(subset)),
        }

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
        # The recorded action is sanitised to N_IDL by ``resolve_turn``, so
        # ``illegal_gated_committed`` above is structurally 0. These two
        # measure the *policy's* own output before the simulator rewrites it.
        "illegal_gated_proposed": illegal_proposed,
        "rs_low_decisions": rs_low_decisions,
        "illegal_gated_proposed_rate": illegal_proposed / max(1, rs_low_decisions),
        "temperature": temperature,
        "wall_seconds": round(time.time() - t0, 1),
    }


# ------------------------------------------------------------------- report
def run_closed_loop_batched(
    model,
    device: torch.device,
    bouts: int,
    temperature: float,
    seed: int,
    group_size: int = 8,
    progress_every: int = 10,
) -> Dict[str, object]:
    """Run the adapter as a live Red policy over the stratified bout grid.

    This is the batched twin of :func:`run_closed_loop`. The bouts are
    independent, so they run in *groups* of ``group_size`` that advance in
    lockstep and share one batched forward. That turns N tiny batch-1
    forwards into a single batched forward, which is what actually
    saturates the GPU - a single live policy is kernel-launch-bound, not
    compute-bound (measured: 12-46% utilisation and 13-28 W of a 162 W
    budget unbatched; 6-10x higher throughput batched).

    The grid, the seeds, the bout driver and the reported metrics are
    identical to the unbatched path, so the numbers stay comparable with
    Phase 1.

    Keeping the group rectangular
    -----------------------------
    A knocked-out member stays in the batch (it is fed its last
    observation again and its actions are ignored), so the shared KV cache
    never has to be resized and the surviving members keep exactly the
    trajectory they would have had on their own.
    """
    from boxing_sim.resolution import resolve_turn
    from boxing_sim.sim import TurnRecord

    results: List[Dict[str, object]] = []
    t0 = time.time()
    illegal_proposed = 0
    rs_low_decisions = 0

    def _build(index: int):
        archetype = ARCHETYPES[index % len(ARCHETYPES)]
        style = RED_STYLES[(index // len(ARCHETYPES)) % len(RED_STYLES)]
        bout_seed = seed + index * 17
        return Bout(index, archetype, style, bout_seed), style, bout_seed

    def _record(bout: Bout, obs, round_no: int, resolved_red: str,
                resolved_blue: str, prediction) -> None:
        bout.turns.append(
            TurnRecord(
                obs_tokens=(
                    obs.dist, obs.ring, obs.angle, obs.red_stamina,
                    obs.status, obs.hp_diff, obs.clock,
                ),
                red_action=resolved_red,
                blue_action=resolved_blue,
                round_no=round_no,
                turn=len(bout.turns),
                red_stamina_before=bout.red.stamina,
                blue_stamina_before=bout.blue.stamina,
                red_prediction=prediction,
            )
        )
        bout.blue_history.append(resolved_blue)
        bout.red_history.append(resolved_red)

    def _finish(bout: Bout, ko: bool, winner_red: bool) -> Dict[str, object]:
        if not ko:
            winner_red = bout.red.hp > bout.blue.hp
        return {
            "bout_id": bout.bout_id,
            "blue_archetype": bout.blue_archetype,
            "red_style": bout.red_style,
            "red_win": bool(winner_red),
            "ko": ko,
            "turns": len(bout.turns),
            "red_hp": bout.red.hp,
            "blue_hp": bout.blue.hp,
            "records": bout.turns,
        }

    index = 0
    while index < bouts:
        members = []
        for offset in range(group_size):
            if index + offset >= bouts:
                break
            members.append(_build(index + offset))

        group = BatchedGemma3RedPolicies(
            model,
            [style for _, style, _ in members],
            device=device,
            temperature=temperature,
            seeds=[bout_seed for _, _, bout_seed in members],
        )
        for bout, _, _ in members:
            bout.red_policy = group

        # A member is "alive" until it is knocked out. Dead members stay in
        # the batch so the shared cache keeps a fixed batch dimension.
        alive = [True] * len(members)
        group_done: Dict[int, Dict[str, object]] = {}
        last_obs: Dict[int, object] = {}

        for round_no in range(1, 4):
            if not any(alive):
                break
            for bout, _, _ in members:
                bout.blue.round_reset(-0.8)
                bout.red.round_reset(0.8)
            if round_no > 1:
                group.new_round()

            for tick in range(TICKS_PER_ROUND):
                if not any(alive):
                    break
                observations = []
                for slot, (bout, _, _) in enumerate(members):
                    if alive[slot]:
                        obs = bout.observation(
                            round_no, len(bout.turns), TICKS_PER_ROUND - tick
                        )
                        last_obs[slot] = obs
                    else:
                        # A knocked-out member keeps its slot in the batch
                        # with its last observation, so the batch stays
                        # rectangular. Its actions are ignored.
                        obs = last_obs.get(slot)
                    observations.append(obs)

                decisions = group.observe_decision(observations)
                actions = [ID_TO_SYMBOL[d[0]] for d in decisions]
                predictions = [d[1] for d in decisions]

                resolved_reds: List[str] = []
                resolved_blues: List[str] = []
                for slot, (bout, _, _) in enumerate(members):
                    if not alive[slot]:
                        resolved_reds.append("N_IDL")
                        resolved_blues.append("N_IDL")
                        continue
                    obs = observations[slot]
                    red_action = actions[slot]

                    if obs.red_stamina == "RS_LOW":
                        rs_low_decisions += 1
                        if red_action in STAMINA_GATED:
                            illegal_proposed += 1

                    b_was_windup = bout.blue.windup is not None
                    r_was_windup = bout.red.windup is not None
                    blue_action = bout.blue_policy.decide(obs)

                    bout._face_off()
                    events = resolve_turn(
                        bout.blue, bout.red, blue_action, red_action, bout.rng
                    )
                    resolved_blue = "N_IDL" if b_was_windup else events.resolved_blue
                    resolved_red = "N_IDL" if r_was_windup else events.resolved_red
                    _record(bout, obs, round_no, resolved_red, resolved_blue,
                            predictions[slot])
                    resolved_reds.append(resolved_red)
                    resolved_blues.append(resolved_blue)

                group.commit(resolved_reds, resolved_blues)

                for slot, (bout, _, _) in enumerate(members):
                    if not alive[slot]:
                        continue
                    if bout.blue.hp <= 0.0:
                        group_done[slot] = _finish(bout, True, True)
                        alive[slot] = False
                    elif bout.red.hp <= 0.0:
                        group_done[slot] = _finish(bout, True, False)
                        alive[slot] = False

        for slot, (bout, _, _) in enumerate(members):
            if slot in group_done:
                results.append(group_done[slot])
            else:
                results.append(_finish(bout, False, False))

        index += len(members)
        if progress_every and len(results) % progress_every < len(members):
            wins = sum(1 for r in results if r["red_win"])
            print(
                f"  bout {len(results)}/{bouts} | win rate "
                f"{wins / max(1, len(results)):.3f} | {time.time() - t0:.0f}s",
                flush=True,
            )

    results.sort(key=lambda r: r["bout_id"])
    return _summarise_closed_loop(
        results, illegal_proposed, rs_low_decisions, temperature, t0
    )


def _resume_solo(
    bout,
    policy,
    resolve_turn,
    TurnRecord,
    _record,
    start_round: int,
    start_tick: int,
    illegal_proposed: int,
    rs_low_decisions: int,
) -> None:
    """Continue one bout on its own, from ``(start_round, start_tick)``.

    Used when its batched group broke early because a *member* was knocked
    out. The surviving bout's fight continues exactly where it stopped - the
    round is not reset and the turn counter is not rewound, so its
    trajectory is the same as it would have been in the unbatched driver.
    """
    for round_no in range(start_round, 4):
        if round_no == start_round:
            # The group already reset this round's fighters.
            first_tick = start_tick
        else:
            bout.blue.round_reset(-0.8)
            bout.red.round_reset(0.8)
            policy.new_round()
            first_tick = 0
        for tick in range(first_tick, TICKS_PER_ROUND):
            turn = len(bout.turns)
            obs = bout.observation(round_no, turn, TICKS_PER_ROUND - tick)
            b_was_windup = bout.blue.windup is not None
            r_was_windup = bout.red.windup is not None
            red_id, prediction = policy.observe_decision(obs)
            blue_action = bout.blue_policy.decide(obs)
            red_action = ID_TO_SYMBOL[red_id]
            bout._face_off()
            events = resolve_turn(
                bout.blue, bout.red, blue_action, red_action, bout.rng
            )
            resolved_blue = "N_IDL" if b_was_windup else events.resolved_blue
            resolved_red = "N_IDL" if r_was_windup else events.resolved_red
            _record(bout, obs, round_no, resolved_red, resolved_blue, prediction)
            policy.commit(resolved_red, resolved_blue)
            if bout.blue.hp <= 0.0:
                return
            if bout.red.hp <= 0.0:
                return


def load_phase1() -> Dict[str, object]:
    """The Phase 1 reference numbers (Teacher / Mini-Transformer).

    ``phase1_metrics.json`` holds several sections; the Mini-Transformer's
    offline + closed-loop numbers live under ``part_c_evaluation``.
    """
    if not PHASE1_METRICS.exists():
        return {}
    try:
        payload = json.loads(PHASE1_METRICS.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    section = payload.get("part_c_evaluation", payload)
    return {
        "offline": section.get("offline", {}),
        "closed_loop": section.get("closed_loop", {}),
    }


def _load_json(path: Path) -> Dict[str, object]:
    """Read a comparison JSON, or an empty dict when it is missing/broken."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def write_report(results: Dict[str, object], path: Path) -> None:
    """Write the 4-way Markdown comparison.

    Columns: Teacher | Mini-Transformer (Phase 1) | Gemma 3 1B QLoRA (80k) |
    Gemma 3 1B QLoRA (Full Epoch). The 80k column comes from the
    ``baseline_80k`` payload (the previous run's comparison JSON).
    """
    closed = results.get("closed_loop", {}) or {}
    offline = results.get("offline", {}) or {}
    cfg = EvalConfig()
    phase1 = results.get("phase1_reference", {}) or {}
    baseline = results.get("baseline_80k", {}) or {}

    mini_closed = phase1.get("closed_loop", {}) or {}
    mini_offline = phase1.get("offline", {}) or {}

    base_closed = baseline.get("closed_loop", {}) or {}
    base_offline = baseline.get("offline", {}) or {}
    base_training = baseline.get("training", {}) or {}

    def fmt(value, digits: int = 4, dash: str = "n/a") -> str:
        if value is None:
            return dash
        if isinstance(value, (int, float)):
            return f"{value:.{digits}f}"
        return str(value)

    def delta(new_value, old_value, digits: int = 4) -> str:
        if not isinstance(new_value, (int, float)) or not isinstance(old_value, (int, float)):
            return "n/a"
        return f"{new_value - old_value:+.{digits}f}"

    val = offline.get("val", {}) or {}
    test = offline.get("test", {}) or {}
    mini_val = mini_offline.get("val", {}) or {}
    mini_test = mini_offline.get("test", {}) or {}
    base_val = base_offline.get("val", {}) or {}
    base_test = base_offline.get("test", {}) or {}

    rows = [
        (
            "Red win rate (160 bouts)",
            fmt(cfg.teacher_win_rate, 4),
            fmt(mini_closed.get("red_win_rate"), 4),
            fmt(base_closed.get("red_win_rate"), 4),
            fmt(closed.get("red_win_rate"), 4),
        ),
        (
            "Adaptive counter acc. (turns 0-10)",
            "n/a",
            fmt(mini_closed.get("adaptive_counter_accuracy_turns_0_10"), 4),
            fmt(base_closed.get("adaptive_counter_accuracy_turns_0_10"), 4),
            fmt(closed.get("adaptive_counter_accuracy_turns_0_10"), 4),
        ),
        (
            "Adaptive counter acc. (turns 20-41)",
            "n/a",
            fmt(mini_closed.get("adaptive_counter_accuracy_turns_20_41"), 4),
            fmt(base_closed.get("adaptive_counter_accuracy_turns_20_41"), 4),
            fmt(closed.get("adaptive_counter_accuracy_turns_20_41"), 4),
        ),
        (
            "Adaptive counter lift",
            "n/a",
            fmt(mini_closed.get("adaptive_counter_accuracy_lift"), 4),
            fmt(base_closed.get("adaptive_counter_accuracy_lift"), 4),
            fmt(closed.get("adaptive_counter_accuracy_lift"), 4),
        ),
        (
            "Illegal stamina-gated moves committed",
            "0",
            fmt(mini_closed.get("illegal_gated_committed"), 0),
            fmt(base_closed.get("illegal_gated_committed"), 0),
            fmt(closed.get("illegal_gated_committed"), 0),
        ),
        (
            "Illegal stamina-gated moves *proposed* (RS_LOW)",
            "0",
            "n/a",
            fmt(base_closed.get("illegal_gated_proposed"), 0),
            fmt(closed.get("illegal_gated_proposed"), 0),
        ),
        (
            "Val masked CE (21 RED_ACT)",
            "n/a",
            fmt(mini_val.get("cross_entropy"), 4),
            fmt(base_val.get("cross_entropy"), 4),
            fmt(val.get("cross_entropy"), 4),
        ),
        (
            "Val top-1 accuracy",
            "n/a",
            fmt(mini_val.get("top1_accuracy"), 4),
            fmt(base_val.get("top1_accuracy"), 4),
            fmt(val.get("top1_accuracy"), 4),
        ),
        (
            "Val top-3 accuracy",
            "n/a",
            fmt(mini_val.get("top3_accuracy"), 4),
            fmt(base_val.get("top3_accuracy"), 4),
            fmt(val.get("top3_accuracy"), 4),
        ),
        (
            "Test masked CE (21 RED_ACT)",
            "n/a",
            fmt(mini_test.get("cross_entropy"), 4),
            fmt(base_test.get("cross_entropy"), 4),
            fmt(test.get("cross_entropy"), 4),
        ),
        (
            "Test top-1 accuracy",
            "n/a",
            fmt(mini_test.get("top1_accuracy"), 4),
            fmt(base_test.get("top1_accuracy"), 4),
            fmt(test.get("top1_accuracy"), 4),
        ),
        (
            "Test top-3 accuracy",
            "n/a",
            fmt(mini_test.get("top3_accuracy"), 4),
            fmt(base_test.get("top3_accuracy"), 4),
            fmt(test.get("top3_accuracy"), 4),
        ),
        (
            "Illegal gated rate before masking (test)",
            "n/a",
            fmt(mini_test.get("illegal_gated_rate_before_mask"), 4),
            fmt(base_test.get("illegal_gated_rate_before_mask"), 4),
            fmt(test.get("illegal_gated_rate_before_mask"), 4),
        ),
        (
            "Illegal gated rate after masking (test)",
            "n/a",
            fmt(mini_test.get("illegal_gated_rate_after_mask"), 4),
            fmt(base_test.get("illegal_gated_rate_after_mask"), 4),
            fmt(test.get("illegal_gated_rate_after_mask"), 4),
        ),
    ]

    training = results.get("training", {}) or {}

    lines = [
        "# Phase 2 - Gemma 3 1B QLoRA: 80k baseline vs full epoch",
        "",
        "Model: `C:\\models\\gemma-3-1b-pt` (4-bit NF4, LoRA r=16/alpha=32, "
        "63 trainable token rows).",
        "",
        "| Metric | Teacher | Mini-Transformer (Phase 1) "
        "| Gemma 3 1B QLoRA (80k) | Gemma 3 1B QLoRA (Full Epoch) |",
        "|---|---|---|---|---|",
    ]
    for name, teacher, mini, base, gemma in rows:
        lines.append(f"| {name} | {teacher} | {mini} | {base} | {gemma} |")

    lines += ["", "## Per-style closed-loop win rate", ""]
    styles = ["STYLE_SWARMER", "STYLE_ADAPTIVE", "STYLE_OUTBOXER", "STYLE_COUNTER"]
    known = set((mini_closed.get("by_style", {}) or {}).keys())
    known |= set((base_closed.get("by_style", {}) or {}).keys())
    known |= set((closed.get("by_style", {}) or {}).keys())
    styles = [s for s in styles if s in known] + sorted(known - set(styles))

    if styles:
        lines += [
            "| Style | Mini-Transformer (Phase 1) | Gemma 3 1B QLoRA (80k) "
            "| Gemma 3 1B QLoRA (Full Epoch) | Delta vs 80k |",
            "|---|---|---|---|---|",
        ]
        for style in styles:
            mini_rate = ((mini_closed.get("by_style", {}) or {}).get(style, {}) or {}).get(
                "red_win_rate"
            )
            base_rate = ((base_closed.get("by_style", {}) or {}).get(style, {}) or {}).get(
                "red_win_rate"
            )
            full_rate = ((closed.get("by_style", {}) or {}).get(style, {}) or {}).get(
                "red_win_rate"
            )
            lines.append(
                f"| {style} | {fmt(mini_rate)} | {fmt(base_rate)} | {fmt(full_rate)} "
                f"| {delta(full_rate, base_rate)} |"
            )
        lines.append("")

        counter_mini = ((mini_closed.get("by_style", {}) or {}).get("STYLE_COUNTER", {}) or {}).get(
            "red_win_rate"
        )
        counter_base = ((base_closed.get("by_style", {}) or {}).get("STYLE_COUNTER", {}) or {}).get(
            "red_win_rate"
        )
        counter_full = ((closed.get("by_style", {}) or {}).get("STYLE_COUNTER", {}) or {}).get(
            "red_win_rate"
        )
        if counter_full is not None:
            lines += [
                f"`STYLE_COUNTER`: 80k {fmt(counter_base)} -> full epoch "
                f"{fmt(counter_full)} ({delta(counter_full, counter_base)}); "
                f"Phase 1 {fmt(counter_mini)}.",
                "",
            ]

    for split in ("val", "test"):
        block = offline.get(split, {}) or {}
        by_style = block.get("by_style", {}) or {}
        if not by_style:
            continue
        lines += [
            f"## Per-style accuracy ({split}, full epoch)",
            "",
            "| Style | top-1 | top-3 | CE | illegal before mask | illegal after mask |",
            "|---|---|---|---|---|---|",
        ]
        for name, bucket in by_style.items():
            lines.append(
                f"| {name} | {fmt(bucket.get('top1_accuracy'))} | "
                f"{fmt(bucket.get('top3_accuracy'))} | {fmt(bucket.get('cross_entropy'))} | "
                f"{fmt(bucket.get('illegal_gated_rate_before_mask'))} | "
                f"{fmt(bucket.get('illegal_gated_rate_after_mask'))} |"
            )
        lines.append("")

    if training or base_training:
        lines += ["## Training", "", "| Run | windows | steps | peak VRAM | best eval CE | wall time |",
                  "|---|---|---|---|---|---|"]
        if base_training:
            lines.append(
                f"| Gemma 3 1B QLoRA (80k) | "
                f"{fmt(base_training.get('train_samples'), 0)} | "
                f"{fmt(base_training.get('steps_completed'), 0)} | "
                f"{fmt(base_training.get('peak_vram_gb'), 2)} GB | "
                f"{fmt(base_training.get('best_eval_cross_entropy'))} | "
                f"{fmt(base_training.get('wall_seconds'), 1)} s |"
            )
        if training:
            lines.append(
                f"| Gemma 3 1B QLoRA (Full Epoch) | "
                f"{fmt(training.get('train_samples'), 0)} | "
                f"{fmt(training.get('steps_completed'), 0)} | "
                f"{fmt(training.get('peak_vram_gb'), 2)} GB | "
                f"{fmt(training.get('best_eval_cross_entropy'))} | "
                f"{fmt(training.get('wall_seconds'), 1)} s |"
            )
        lines.append("")
        if training:
            lines += [
                f"- Full-epoch LR schedule: lr={fmt(training.get('learning_rate'), 6)}, "
                f"warmup={fmt(training.get('warmup_steps'), 0)} steps, "
                f"effective batch {fmt(training.get('effective_batch_size'), 0)}.",
                f"- Optimizer: {training.get('optimizer')}.",
                "",
            ]

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------- main
def main() -> None:
    args = parse_args()
    device_str = select_training_gpu()
    device = torch.device(device_str)
    print(f"device: {torch.cuda.get_device_name(0)}", flush=True)

    adapter_dir = Path(args.adapter)
    if not (adapter_dir / "adapter_config.json").exists():
        raise SystemExit(
            f"adapter not found: {adapter_dir}\n"
            "Run: D:\\MLops\\.venv\\Scripts\\python.exe "
            "-m ai_training.gemma3_qlora.train_gemma3"
        )

    model = load_adapter(adapter_dir, device=device,
                         attn_implementation=args.attn_implementation)
    print(f"loaded adapter: {adapter_dir}", flush=True)

    results: Dict[str, object] = {
        "adapter": str(adapter_dir),
        "device": torch.cuda.get_device_name(0),
        "phase1_reference": load_phase1(),
    }

    baseline_path = Path(args.baseline_comparison) if args.baseline_comparison else None
    if baseline_path is not None and baseline_path.exists():
        results["baseline_80k"] = _load_json(baseline_path)
        print(f"baseline column from {baseline_path}", flush=True)
    else:
        print("no baseline comparison found - the 80k column will be n/a", flush=True)

    # ------------------------------------------------------------- offline
    offline: Dict[str, object] = {}
    cache_path = Path(args.offline_cache) if args.offline_cache else None
    if cache_path is not None and cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if all(split_name in cached for split_name in ("val", "test")):
                offline = cached
                print(f"reusing the cached offline metrics from {cache_path}", flush=True)
        except json.JSONDecodeError:
            offline = {}

    if not args.skip_offline and not offline:
        for split_name in ("val", "test"):
            split = load_stratified_split(split_name, verbose=False)
            print(f"evaluating {split_name} ({len(split):,} windows)...", flush=True)
            t0 = time.time()
            metrics = offline_metrics(
                model, split, device, batch_size=args.batch_size,
                limit=args.max_val_windows,
            )
            offline[split_name] = metrics
            print(
                f"  {split_name}: ce={metrics['cross_entropy']:.4f} "
                f"top1={metrics['top1_accuracy']:.4f} top3={metrics['top3_accuracy']:.4f} "
                f"illegal before={metrics['illegal_gated_rate_before_mask']:.4f} "
                f"after={metrics['illegal_gated_rate_after_mask']:.4f} "
                f"({time.time() - t0:.0f}s)",
                flush=True,
            )
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(
                json.dumps(offline, indent=2, default=str), encoding="utf-8"
            )
            print(f"cached the offline metrics in {cache_path}", flush=True)
    if offline:
        results["offline"] = offline

    # --------------------------------------------------------- closed loop
    if not args.skip_closed_loop:
        print(f"running {args.bouts} closed-loop bouts...", flush=True)
        group = max(1, args.closed_loop_group)
        if args.no_batched_closed_loop or group == 1:
            closed = run_closed_loop(
                model, device, args.bouts, args.temperature, args.seed
            )
        else:
            closed = run_closed_loop_batched(
                model, device, args.bouts, args.temperature, args.seed,
                group_size=group,
            )
        results["closed_loop"] = closed
        print(
            f"  red win rate {closed['red_win_rate']:.4f} "
            f"(teacher {EvalConfig().teacher_win_rate}, "
            f"mini-transformer {EvalConfig().mini_transformer_win_rate}) | "
            f"adaptive lift {closed['adaptive_counter_accuracy_lift']:+.4f} | "
            f"illegal committed {closed['illegal_gated_committed']}",
            flush=True,
        )

    # ---------------------------------------------------------- training
    training_path = Path(__file__).resolve().parent / "results" / "phase2_training.json"
    if training_path.exists():
        try:
            results["training"] = json.loads(training_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = RESULTS_DIR / "phase2_comparison.json"
    json_path.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    print(f"wrote {json_path}", flush=True)

    report_path = RESULTS_DIR / "phase2_report.md"
    write_report(results, report_path)
    print(f"wrote {report_path}", flush=True)


if __name__ == "__main__":
    main()
