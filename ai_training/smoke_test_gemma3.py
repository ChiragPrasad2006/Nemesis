"""Part B - Gemma 3 1B QLoRA + ``trainable_token_indices`` smoke test.

Verifies, on the RTX 5060 Ti (8 GB):

1. **Causal shift / ``loss_mask`` alignment.** The 63 boxing tokens are
   ``<unused0> .. <unused62>`` in the Gemma vocab (ids 6..68). The RED_ACT
   label lives at ``loss_mask`` positions; because ``logits[:, :-1]``
   predicts ``input_ids[:, 1:]``, the mask must be shifted by one before it
   is applied to the labels. Every unmasked label must be a RED_ACT token
   (``<unused0> .. <unused20>``).
2. **4-bit NF4 + LoRA + trainable tokens.** LoRA (r=16, alpha=32) on the
   attention and MLP projections, plus PEFT ``trainable_token_indices``
   restricted to the 63 ``<unused0>..<unused62>`` rows. Gemma 3 ties
   ``lm_head`` to ``embed_tokens``, so PEFT's tied-adapter path keeps both
   in sync *without* copying the full 262 144-row embedding.
3. **Gradient isolation.** After 10 optimiser steps, the 63 target rows must
   have moved (L2 delta > 0) while five unrelated text rows must be bit-exact
   unchanged (L2 delta == 0.0).
4. **Latency.** Warmed-up CUDA latency (mean + p95 over 50 runs) for a
   1-token forward pass with a KV cache of length 256 vs 380, batch 1,
   feeding 9 new tokens and slicing out the 21 legal RED_ACT logits.

No checkpoints are written to disk.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch

from .paths import (
    DATA_DIR,
    GEMMA_RED_ACT_TOKEN_IDS,
    GEMMA_UNUSED_TOKEN_IDS,
    MODEL_PATH,
    REQUIRED_GPU_NAME,
    merge_results,
    select_training_gpu,
)

#: The Gemma tokenizer maps the 63 boxing tokens ``<unused0>..<unused62>`` to
#: the contiguous Gemma ids 6..68, so a boxing id ``i`` is Gemma id ``i + 6``.
GEMMA_UNUSED_BASE = 6

#: Five ordinary text tokens that must never move.
CONTROL_TOKENS = ("the", "boxer", "round", "punch", "boxing")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--rows", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--latency-runs", type=int, default=50)
    p.add_argument("--skip-latency", action="store_true")
    return p.parse_args()


# --------------------------------------------------------------------- data
def load_rows(path: Path, count: int) -> List[dict]:
    rows: List[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            rows.append(json.loads(line))
            if len(rows) >= count:
                break
    return rows


def check_causal_shift(rows: List[dict], tokenizer) -> Dict[str, object]:
    """Verify the causal-shift / loss-mask contract on real data."""
    red_act_ids = set(GEMMA_RED_ACT_TOKEN_IDS)
    all_unused = set(GEMMA_UNUSED_TOKEN_IDS)
    n_label_tokens = 0
    n_in_range = 0
    per_row = []

    for idx, row in enumerate(rows):
        ids = row["token_ids"]
        mask = row["loss_mask"]
        assert len(ids) == len(mask), f"row {idx}: id/mask length mismatch"
        supervised = [i for i, m in enumerate(mask) if m == 1]
        assert supervised, f"row {idx}: no supervised positions"

        # Causal LM: logits[:, :-1] predicts input_ids[:, 1:].
        # Therefore the mask applied to the *labels* is loss_mask[:, 1:].
        # `ids` holds the 63-token boxing ids; the RED_ACT moves are 0..20,
        # which the Gemma tokenizer maps to <unused0>..<unused20> (ids 6..26).
        shifted_mask = mask[1:]
        positions = [i for i, m in enumerate(shifted_mask) if m == 1]

        # A supervised label must be a RED_ACT token (<unused0>..<unused20>).
        for p in positions:
            n_label_tokens += 1
            label_id = ids[p + 1]
            assert 0 <= label_id <= 20, (
                f"row {idx}: supervised label {label_id} is not a RED_ACT move"
            )
            # the same token viewed in the Gemma vocabulary
            gemma_id = label_id + GEMMA_UNUSED_BASE
            if gemma_id in red_act_ids:
                n_in_range += 1

        # Every label position must map to a supervised token position.
        assert set(positions) == {s - 1 for s in supervised if s >= 1}, (
            f"row {idx}: shifted mask does not align with supervised positions"
        )
        # Every supervised token must itself be a legal RED_ACT token.
        for s in supervised:
            assert 0 <= ids[s] < 21, f"row {idx}: supervised token {ids[s]} is not a move"
        per_row.append(
            {
                "row": idx,
                "supervised_positions": len(supervised),
                "shifted_label_positions": len(positions),
            }
        )

    assert n_label_tokens == n_in_range, (
        f"only {n_in_range}/{n_label_tokens} supervised labels are RED_ACT tokens"
    )

    # Load vocab_map.json and verify all 63 tokens & 21 RED_ACT moves.
    vocab_map = json.loads((DATA_DIR / "vocab_map.json").read_text(encoding="utf-8"))
    assert vocab_map["size"] == 63, f"expected vocab size 63, got {vocab_map['size']}"
    move_entries = [t for t in vocab_map["tokens"] if t["group"] == "moves"]
    assert len(move_entries) == 21, f"expected 21 move tokens, got {len(move_entries)}"

    # Tokenizer round-trip: <unusedN> -> Gemma id.
    tok_checks = []
    for n in (0, 20, 62):
        entry = vocab_map["tokens"][n]
        symbol = entry["gemma_token"]
        gid = tokenizer.convert_tokens_to_ids(symbol)
        assert gid in all_unused, f"{symbol} -> {gid} is outside the 63 unused ids"
        tok_checks.append({"token": symbol, "gemma_id": gid})

    return {
        "rows_checked": len(rows),
        "supervised_label_tokens": n_label_tokens,
        "all_labels_are_red_act": n_in_range == n_label_tokens,
        "red_act_gemma_id_range": [min(GEMMA_RED_ACT_TOKEN_IDS), max(GEMMA_RED_ACT_TOKEN_IDS)],
        "unused_gemma_id_range": [min(GEMMA_UNUSED_TOKEN_IDS), max(GEMMA_UNUSED_TOKEN_IDS)],
        "tokenizer_checks": tok_checks,
        "per_row": per_row,
    }


# --------------------------------------------------------------------- model
def build_model(args: argparse.Namespace):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_PATH),
        quantization_config=bnb,
        device_map={"": 0},
        dtype=torch.bfloat16,
        attn_implementation="eager",
    )
    model.config.use_cache = False

    embed_name = "model.embed_tokens"
    lora = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        trainable_token_indices={embed_name: list(GEMMA_UNUSED_TOKEN_IDS)},
    )
    peft_model = get_peft_model(model, lora)
    return peft_model, embed_name


def embedding_rows(peft_model, embed_name: str, token_ids: List[int]) -> torch.Tensor:
    """Current (post-update) embedding rows for ``token_ids``."""
    module = peft_model.base_model.model
    for part in embed_name.split("."):
        module = getattr(module, part)
    wrapper = module
    adapter = wrapper.token_adapter
    merged = adapter.get_merged_weights(list(adapter.active_adapters))
    idx = torch.tensor(token_ids, device=merged.device, dtype=torch.long)
    return merged.index_select(0, idx).detach().float().clone()


def main() -> None:
    args = parse_args()
    device_str = select_training_gpu()
    device = torch.device(device_str)
    print(f"device: {torch.cuda.get_device_name(0)}")
    if REQUIRED_GPU_NAME:
        assert REQUIRED_GPU_NAME in torch.cuda.get_device_name(0)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_PATH))

    # ---------------------------------------------------------- 1. alignment
    rows = load_rows(DATA_DIR / "val_gemma.jsonl", args.rows)
    alignment = check_causal_shift(rows, tokenizer)
    print(
        f"alignment OK: {alignment['supervised_label_tokens']} supervised labels, "
        f"all RED_ACT = {alignment['all_labels_are_red_act']}"
    )

    # ---------------------------------------------------------- 2. build model
    torch.cuda.reset_peak_memory_stats()
    peft_model, embed_name = build_model(args)
    peft_model.train()

    trainable = [(n, p) for n, p in peft_model.named_parameters() if p.requires_grad]
    trainable_names = [n for n, _ in trainable]
    delta_names = [n for n in trainable_names if "trainable_tokens_delta" in n]
    lora_names = [n for n in trainable_names if "lora_" in n]
    assert delta_names, "PEFT did not create a trainable_tokens_delta parameter"
    assert lora_names, "PEFT did not create LoRA parameters"

    # The tied lm_head must NOT have been copied into modules_to_save.
    modules_to_save = getattr(peft_model.peft_config["default"], "modules_to_save", None)
    assert not modules_to_save, f"modules_to_save should be empty, got {modules_to_save}"

    print(f"trainable tensors: {len(trainable)} (lora={len(lora_names)}, delta={len(delta_names)})")

    control_ids = [tokenizer.convert_tokens_to_ids(t) for t in CONTROL_TOKENS]
    for cid, name in zip(control_ids, CONTROL_TOKENS):
        assert cid not in set(GEMMA_UNUSED_TOKEN_IDS), f"{name} collides with the trainable set"
    print(f"control token ids: {dict(zip(CONTROL_TOKENS, control_ids))}")

    target_ids = list(GEMMA_UNUSED_TOKEN_IDS)
    before_target = embedding_rows(peft_model, embed_name, target_ids)
    before_control = embedding_rows(peft_model, embed_name, control_ids)

    # ---------------------------------------------------------- 3. train
    optimizer = torch.optim.AdamW(
        [p for _, p in trainable], lr=args.lr, weight_decay=0.0, betas=(0.9, 0.95)
    )

    batch_rows = rows[: args.batch_size]
    input_ids = torch.tensor(
        [[r["token_ids"][i] for i in range(len(r["token_ids"]))] for r in batch_rows],
        dtype=torch.long,
        device=device,
    )
    # Gemma ids: <unusedN> in the boxing vocab -> Gemma token id.
    # The boxing vocab maps symbol index i to "<unused{i}>"; the Gemma
    # tokenizer maps <unused0> -> 6, so gemma_id = 6 + symbol_id.
    gemma_ids = input_ids + GEMMA_UNUSED_BASE
    loss_mask = torch.tensor(
        [r["loss_mask"] for r in batch_rows], dtype=torch.long, device=device
    )
    labels = gemma_ids.clone()

    losses: List[float] = []
    step_records: List[Dict[str, float]] = []
    for step in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        out = peft_model(input_ids=gemma_ids, attention_mask=torch.ones_like(gemma_ids))
        logits = out.logits
        # Causal shift: logits[:, :-1] predicts labels[:, 1:], so the mask
        # applied to the labels is loss_mask[:, 1:].
        shift_mask = loss_mask[:, 1:].contiguous().bool()
        # Select only the supervised positions *before* upcasting: the full
        # (batch, 380, 262144) float copy would need >3 GB on an 8 GB card.
        flat_idx = shift_mask.view(-1).nonzero(as_tuple=True)[0]
        shift_logits = logits[:, :-1, :].reshape(-1, logits.size(-1)).index_select(
            0, flat_idx
        )
        shift_labels = labels[:, 1:].reshape(-1).index_select(0, flat_idx)
        loss = torch.nn.functional.cross_entropy(
            shift_logits.float(), shift_labels
        )
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
        step_records.append(
            {
                "step": step + 1,
                "loss": losses[-1],
                "peak_vram_gb": torch.cuda.max_memory_allocated() / 1024**3,
            }
        )
        print(f"  step {step + 1}/{args.steps} loss={losses[-1]:.4f}", flush=True)

    peak_vram = torch.cuda.max_memory_allocated() / 1024**3

    # ---------------------------------------------------------- 4. isolation
    after_target = embedding_rows(peft_model, embed_name, target_ids)
    after_control = embedding_rows(peft_model, embed_name, control_ids)

    target_delta = (after_target - before_target).norm(dim=1)
    control_delta = (after_control - before_control).norm(dim=1)

    n_moved = int((target_delta > 0).sum())
    control_all_zero = bool((control_delta == 0.0).all())
    print(f"target rows moved: {n_moved}/{len(target_ids)}")
    print(f"control row deltas: {[float(x) for x in control_delta]}")
    assert n_moved > 0, "no trainable-token row moved - the delta is not learning"
    assert control_all_zero, "a control embedding row changed - gradient isolation failed"

    # Gradient isolation, checked directly on the grads as well.
    grad_isolation = {}
    delta_param = None
    for name, param in peft_model.named_parameters():
        if "trainable_tokens_delta" in name:
            delta_param = param
            break
    assert delta_param is not None
    assert delta_param.grad is not None
    grad_rows = delta_param.grad.detach().float()
    nonzero_grad_rows = int((grad_rows.norm(dim=1) > 0).sum())
    grad_isolation = {
        "delta_grad_shape": list(grad_rows.shape),
        "rows_with_nonzero_grad": nonzero_grad_rows,
        "rows_total": int(grad_rows.shape[0]),
        "grad_norm_mean": float(grad_rows.norm(dim=1).mean()),
    }
    assert nonzero_grad_rows <= len(target_ids)

    # ---------------------------------------------------------- 5. latency
    latency: Dict[str, object] = {}
    if not args.skip_latency:
        latency = measure_latency(peft_model, tokenizer, args.latency_runs)
        for key, value in latency.items():
            print(f"  latency[{key}]: {value}")

    # ---------------------------------------------------------- results
    results = {
        "alignment": alignment,
        "peft": {
            "peft_version": __import__("peft").__version__,
            "transformers_version": __import__("transformers").__version__,
            "trainable_token_indices_supported": True,
            "trainable_token_indices_count": len(target_ids),
            "lora": {"r": args.lora_r, "alpha": args.lora_alpha},
            "trainable_tensors": len(trainable),
            "lora_tensors": len(lora_names),
            "trainable_token_tensors": len(delta_names),
            "modules_to_save": modules_to_save,
            "tie_word_embeddings": bool(
                peft_model.base_model.model.config.tie_word_embeddings
            ),
        },
        "training": {
            "steps": args.steps,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "losses": losses,
            "loss_first": losses[0],
            "loss_last": losses[-1],
            "loss_decrease": losses[0] - losses[-1],
            "loss_decreased": losses[-1] < losses[0],
            "peak_vram_gb": peak_vram,
            "per_step": step_records,
        },
        "gradient_isolation": {
            "target_rows_moved": n_moved,
            "target_rows_total": len(target_ids),
            "target_delta_l2_mean": float(target_delta.mean()),
            "target_delta_l2_max": float(target_delta.max()),
            "control_tokens": list(CONTROL_TOKENS),
            "control_token_ids": control_ids,
            "control_delta_l2": [float(x) for x in control_delta],
            "control_delta_all_exactly_zero": control_all_zero,
            "grad": grad_isolation,
        },
        "latency": latency,
        "device": torch.cuda.get_device_name(0),
    }
    path = merge_results("part_b_gemma3_qlora", results)
    print(f"\nwrote {path}")
    print(
        f"loss {losses[0]:.4f} -> {losses[-1]:.4f} | peak VRAM {peak_vram:.2f} GB | "
        f"moved rows {n_moved}/{len(target_ids)} | control delta all zero: {control_all_zero}"
    )


def measure_latency(peft_model, tokenizer, runs: int) -> Dict[str, object]:
    """1-token forward with a KV cache of length 256 vs 380, batch 1."""
    device = torch.device("cuda:0")
    peft_model.eval()
    peft_model.config.use_cache = True

    out: Dict[str, object] = {"runs": runs, "batch_size": 1, "new_tokens": 9}

    for cache_len in (256, 380):
        # Build a cache of `cache_len` tokens, then feed 9 more.
        prefix = torch.randint(
            6, 69, (1, cache_len), device=device, dtype=torch.long
        )
        with torch.no_grad():
            pre = peft_model(input_ids=prefix, use_cache=True)
        past = pre.past_key_values

        new_tokens = torch.randint(6, 69, (1, 9), device=device, dtype=torch.long)

        def reset_cache():
            if hasattr(past, "crop"):
                past.crop(cache_len)

        def one_pass():
            with torch.no_grad():
                o = peft_model(
                    input_ids=new_tokens,
                    past_key_values=past,
                    use_cache=True,
                )
            # Slice the 21 legal RED_ACT logits out of the last position.
            legal = o.logits[0, -1, list(GEMMA_RED_ACT_TOKEN_IDS)]
            return legal

        # warm-up
        for _ in range(10):
            reset_cache()
            one_pass()

        timings: List[float] = []
        for _ in range(runs):
            reset_cache()
            if hasattr(past, "get_seq_length"):
                assert past.get_seq_length() == cache_len, (
                    f"KV cache leaked: {past.get_seq_length()} != {cache_len}"
                )
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            one_pass()
            if device.type == "cuda":
                torch.cuda.synchronize()
            timings.append((time.perf_counter() - t0) * 1000.0)

        timings_sorted = sorted(timings)
        p95_idx = max(0, int(round(0.95 * (len(timings_sorted) - 1))))
        out[f"cache_len_{cache_len}"] = {
            "cache_len": cache_len,
            "mean_ms": statistics.fmean(timings),
            "p50_ms": timings_sorted[len(timings_sorted) // 2],
            "p95_ms": timings_sorted[p95_idx],
            "min_ms": timings_sorted[0],
            "max_ms": timings_sorted[-1],
        }
    return out


if __name__ == "__main__":
    main()
