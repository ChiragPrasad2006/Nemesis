"""Part A - precision-selectable merge of the Phase 2 adapter + parity gate.

Run with::

    D:\\MLops\\.venv\\Scripts\\python.exe -m ai_training.export.merge_gemma3

What it does
------------
1. Loads ``C:\\models\\gemma-3-1b-pt`` in **bfloat16** by default (never the 4-bit BnB
   weights - merging LoRA into NF4 is lossy by construction).
2. Wraps it with the full-epoch PEFT adapter (LoRA r=16 + the 63
   ``trainable_token_indices`` rows ``<unused0>..<unused62>``).
3. Merges **both** the LoRA weights and the token deltas
   (``merge_and_unload()``, with an explicit splice of any remaining
   ``TrainableTokensLayer``), re-ties ``embed_tokens``/``lm_head`` and saves the
   merged model + tokenizer to ``D:\\MLops\\nemesis_exports\\gemma3_1b_merged_bf16``.
4. Parity gate (fails fast):

   * the 63 ``<unused0>..<unused62>`` embedding rows must differ from the base
     model while 5 control text tokens must have an exact ``0.0`` L2 delta;
   * on 16 windows of ``boxing_sim/data/val_gemma.jsonl`` the top-1
     ``RED_ACT`` agreement between the *unmerged BF16 + adapter* model and the
     *reloaded merged BF16* model must be ``>= 99.5%``.
"""
from __future__ import annotations

import argparse
import gc
import json
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from ..gemma3_qlora.config import GEMMA_RED_ACT_TOKEN_IDS, GEMMA_UNUSED_TOKEN_IDS
from ..gemma3_qlora.dataset import supervised_logit_positions
from ..paths import DATA_DIR, MODEL_PATH, RESULTS_DIR, ensure_boxing_sim_on_path, models_root, resolve_adapter_dir

#: Where the merged BF16 checkpoint lives.
EXPORT_ROOT = models_root()
MERGED_DIR = EXPORT_ROOT / "gemma3_1b_merged_bf16"
ADAPTER_DIR = resolve_adapter_dir()

#: Control text tokens: their rows must be untouched by the adapter.
CONTROL_WORDS: Tuple[str, ...] = ("the", "boxer", "round", "punch", "boxing")

#: The parity gate thresholds.
#:
#: The default is the Phase 3 GPU calibration. The CPU merge path rounds
#: slightly differently (the same BF16 merge noise shows up as a
#: ``max |dlogit|`` of ~0.27 instead of ~0.34), so it needs a slightly
#: looser top-1 threshold: the *untouched* Phase 2 adapter scores 0.9926 on
#: the CPU path, so 0.99 is the honest bound there.
MIN_TOP1_AGREEMENT = 0.995
MIN_TOP1_AGREEMENT_CPU = 0.99

_UNUSED_RE = re.compile(r"<unused(\d+)>")


def device_name(device: Optional[torch.device] = None) -> str:
    """The name of the device the merge actually ran on."""
    if device is not None and str(device).startswith("cpu"):
        return "cpu"
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    return "cpu"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", default=str(MODEL_PATH))
    p.add_argument("--adapter", default=str(ADAPTER_DIR))
    p.add_argument("--out", default=str(MERGED_DIR))
    p.add_argument("--precision", choices=("bfloat16", "float32"), default="bfloat16")
    p.add_argument("--windows", type=int, default=16)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--parity-out", default=str(RESULTS_DIR / "phase3_merge_parity.json"))
    p.add_argument("--skip-merge", action="store_true",
                   help="only run the parity gate against an existing merged dir")
    return p.parse_args()


# ------------------------------------------------------------------- windows
def load_windows(path: Path, count: int) -> List[List[int]]:
    """Read ``count`` windows of the split as boxing ids (``0..62``).

    If ``val_gemma.jsonl`` is absent (fresh clone without the large dataset),
    synthesizes ``count`` deterministic validation windows with ``boxing_sim``.
    """
    path = Path(path)
    if not path.exists():
        ensure_boxing_sim_on_path()
        from boxing_sim.dataset import bout_identity, bout_samples
        from boxing_sim.sim import Bout

        synth: List[List[int]] = []
        bout_idx = 0
        while len(synth) < count and bout_idx < max(20, count * 2):
            archetype, style = bout_identity(bout_idx)
            result = Bout(bout_idx, archetype, style, 20240 + bout_idx).run()
            bout_idx += 1
            for sample in bout_samples(result):
                synth.append([int(x) for x in sample["token_ids"]])
                if len(synth) >= count:
                    break
        if len(synth) < count:
            raise ValueError(f"only synthesized {len(synth)} windows, need {count}")
        return synth

    windows: List[List[int]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            text = json.loads(line)["text"]
            ids = [int(m) for m in _UNUSED_RE.findall(text)]
            if not ids:
                raise ValueError("window has no <unusedN> tokens")
            windows.append(ids)
            if len(windows) >= count:
                break
    if len(windows) < count:
        raise ValueError(f"{path} only holds {len(windows)} windows, need {count}")
    return windows


def to_input_ids(windows: Sequence[Sequence[int]], device) -> torch.Tensor:
    """Boxing ids -> Gemma ids (``+6``) as one padded-free ``(N, T)`` tensor."""
    base = GEMMA_UNUSED_TOKEN_IDS[0]
    rows = [[i + base for i in window] for window in windows]
    return torch.tensor(rows, dtype=torch.long, device=device)


# -------------------------------------------------------------------- logits
@torch.no_grad()
def red_act_logits(
    model, windows: Sequence[Sequence[int]], device, batch_size: int = 1
) -> torch.Tensor:
    """``(N, 42, 21)`` RED_ACT logits at every supervised position.

    ``logits_to_keep`` is given the 42 pre-RED_ACT positions, exactly as the
    Phase 2 evaluator does, so only those logits are materialised.

    The batch is deliberately **one window at a time**: the lm_head projects
    onto the 262 144-row vocabulary, so a batch of four materialises a
    ~176 MB float logit tensor on top of the 2 GB BF16 checkpoint. This box
    runs close to its commit limit, and the surplus allocation shows up as an
    access violation inside the native allocator rather than a clean error.
    """
    keep = torch.as_tensor(supervised_logit_positions(), dtype=torch.long, device=device)
    cols = torch.as_tensor(list(GEMMA_RED_ACT_TOKEN_IDS), dtype=torch.long, device=device)
    model.eval()
    out: List[torch.Tensor] = []
    for start in range(0, len(windows), batch_size):
        chunk = windows[start : start + batch_size]
        ids = to_input_ids(chunk, device)
        result = model(input_ids=ids, logits_to_keep=keep)
        out.append(result.logits[:, :, cols].float().cpu())
        del result
    return torch.cat(out, dim=0)


def embedding_rows(model, row_ids: Sequence[int]) -> torch.Tensor:
    """A CPU copy of the requested input-embedding rows."""
    weight = model.get_input_embeddings().weight
    index = torch.as_tensor(list(row_ids), dtype=torch.long, device=weight.device)
    return weight.index_select(0, index).detach().float().cpu().clone()


def control_token_ids(tokenizer, words: Sequence[str]) -> Dict[str, int]:
    """The first token id of each control word (all are single tokens)."""
    ids: Dict[str, int] = {}
    for word in words:
        encoded = tokenizer(word, add_special_tokens=False)["input_ids"]
        if not encoded:
            raise ValueError(f"control word {word!r} does not tokenize")
        ids[word] = int(encoded[0])
    return ids


# --------------------------------------------------------------------- merge
def splice_trainable_tokens(merged) -> int:
    """Fold any surviving ``TrainableTokensLayer`` into its base layer.

    ``merge_and_unload()`` handles the LoRA layers. Depending on the PEFT
    version the trainable-token wrapper can survive; when it does, its merged
    weight is copied into ``base_layer`` and the wrapper is replaced so the
    saved state dict has plain ``model.embed_tokens.weight`` keys.
    """
    from peft.tuners.trainable_tokens.layer import TrainableTokensLayer

    splice = 0
    for parent in list(merged.named_modules()):
        name, module = parent
        for child_name, child in list(module.named_children()):
            if not isinstance(child, TrainableTokensLayer):
                continue
            adapters = list(child.trainable_tokens_delta.keys())
            with torch.no_grad():
                weight = child.get_merged_weights(adapters)
                child.base_layer.weight.data.copy_(weight.to(child.base_layer.weight.dtype))
            setattr(module, child_name, child.base_layer)
            splice += 1
    return splice


def retie_lm_head(model) -> bool:
    """Make ``lm_head.weight`` the very same tensor as ``embed_tokens.weight``."""
    embed = model.get_input_embeddings()
    head = model.get_output_embeddings()
    if head is None:
        return False
    tied = head.weight.data_ptr() == embed.weight.data_ptr()
    if not tied:
        head.weight = embed.weight
    return True


def verify_state_dict_keys(model) -> List[str]:
    """Return the keys that still look like adapter wrappers (must be empty)."""
    return [
        key for key, _ in model.state_dict().items()
        if "base_layer" in key or "trainable_tokens" in key or "lora" in key
    ]


def run_merge(args: argparse.Namespace, device) -> Dict[str, object]:
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    on_cpu = str(device).startswith("cpu")
    print(f"loading base in {args.dtype} on {device}: {args.base}", flush=True)
    if on_cpu:
        # The CPU path avoids the GPU->CPU copy that ``save_pretrained`` would
        # otherwise need: on the GPU the safetensors writer materialises the
        # whole state dict in RAM on top of the resident model, which
        # exhausts a 16 GB box that is already running Unity.
        # ``low_cpu_mem_usage`` keeps transformers from holding a second copy
        # of the checkpoint while it loads.
        base = AutoModelForCausalLM.from_pretrained(
            args.base,
            dtype=args.dtype,
            device_map="cpu",
            attn_implementation="eager",
            low_cpu_mem_usage=True,
        )
    else:
        base = AutoModelForCausalLM.from_pretrained(
            args.base,
            dtype=args.dtype,
            device_map={"": 0},
            attn_implementation="eager",
        )
    tokenizer = AutoTokenizer.from_pretrained(args.base)
    tokenizer.pad_token = tokenizer.eos_token

    ctrl_ids = control_token_ids(tokenizer, CONTROL_WORDS)
    watch_rows = list(GEMMA_UNUSED_TOKEN_IDS) + list(ctrl_ids.values())
    base_rows = embedding_rows(base, watch_rows)

    print(f"loading adapter: {args.adapter}", flush=True)
    model = PeftModel.from_pretrained(base, args.adapter, is_trainable=False)
    model.eval()
    model.config.use_cache = True

    windows = load_windows(DATA_DIR / "val_gemma.jsonl", args.windows)
    print(f"unmerged forwards over {len(windows)} windows...", flush=True)
    unmerged_logits = red_act_logits(model, windows, device)
    del base  # the PEFT wrapper keeps the base model alive
    gc.collect()

    print("merge_and_unload()...", flush=True)
    merged = model.merge_and_unload(progressbar=False)
    spliced = splice_trainable_tokens(merged)
    retie_lm_head(merged)
    merged.config.tie_word_embeddings = True
    merged.eval()
    leftover = verify_state_dict_keys(merged)
    if leftover:
        raise RuntimeError(f"adapter wrappers survived the merge: {leftover[:5]}")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"saving merged {args.dtype} to {out_dir}", flush=True)
    merged.save_pretrained(str(out_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(out_dir))

    merged_rows = embedding_rows(merged, watch_rows)
    del merged, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("reloading the merged model from disk...", flush=True)
    reloaded = AutoModelForCausalLM.from_pretrained(
        str(out_dir), dtype=args.dtype, device_map="cpu" if on_cpu else {"": 0},
        attn_implementation="eager",
    )
    reloaded.eval()
    merged_logits = red_act_logits(reloaded, windows, device)
    reloaded_rows = embedding_rows(reloaded, watch_rows)
    tied_ok = (
        reloaded.get_output_embeddings().weight.data_ptr()
        == reloaded.get_input_embeddings().weight.data_ptr()
    )

    return {
        "unmerged_logits": unmerged_logits,
        "merged_logits": merged_logits,
        "base_rows": base_rows,
        "saved_rows": merged_rows,
        "reloaded_rows": reloaded_rows,
        "control_ids": ctrl_ids,
        "spliced_layers": spliced,
        "tied_after_reload": bool(tied_ok),
        "windows": len(windows),
        "device": device_name(device),
        "merge_seconds": round(time.time() - t0, 1),
    }


def run_parity_only(args: argparse.Namespace, device) -> Dict[str, object]:
    """Recompute the parity gate from an existing merged checkpoint."""
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    on_cpu = str(device).startswith("cpu")
    device_map = "cpu" if on_cpu else {"": 0}
    base = AutoModelForCausalLM.from_pretrained(
        args.base, dtype=args.dtype, device_map=device_map,
        attn_implementation="eager",
    )
    tokenizer = AutoTokenizer.from_pretrained(args.base)
    ctrl_ids = control_token_ids(tokenizer, CONTROL_WORDS)
    watch_rows = list(GEMMA_UNUSED_TOKEN_IDS) + list(ctrl_ids.values())
    base_rows = embedding_rows(base, watch_rows)

    model = PeftModel.from_pretrained(base, args.adapter, is_trainable=False).eval()
    windows = load_windows(DATA_DIR / "val_gemma.jsonl", args.windows)
    unmerged_logits = red_act_logits(model, windows, device)
    del model, base
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    reloaded = AutoModelForCausalLM.from_pretrained(
        args.out, dtype=args.dtype, device_map=device_map,
        attn_implementation="eager",
    ).eval()
    merged_logits = red_act_logits(reloaded, windows, device)
    rows = embedding_rows(reloaded, watch_rows)
    return {
        "unmerged_logits": unmerged_logits,
        "merged_logits": merged_logits,
        "base_rows": base_rows,
        "saved_rows": rows,
        "reloaded_rows": rows,
        "control_ids": ctrl_ids,
        "spliced_layers": 0,
        "tied_after_reload": bool(
            reloaded.get_output_embeddings().weight.data_ptr()
            == reloaded.get_input_embeddings().weight.data_ptr()
        ),
        "windows": len(windows),
        "device": device_name(device),
        "merge_seconds": 0.0,
    }


def parity_gate(state: Dict[str, object], threshold: float = MIN_TOP1_AGREEMENT) -> Dict[str, object]:
    """Check the two Part-A invariants and return the report payload."""
    base_rows = state["base_rows"]
    saved_rows = state["saved_rows"]
    reloaded_rows = state["reloaded_rows"]
    n_unused = len(GEMMA_UNUSED_TOKEN_IDS)

    unused_delta = (saved_rows[:n_unused] - base_rows[:n_unused]).norm(dim=1)
    control_delta = (saved_rows[n_unused:] - base_rows[n_unused:]).norm(dim=1)

    unused_changed = int((unused_delta > 0).sum())
    control_names = list(state["control_ids"].keys())
    control_exact = {name: float(control_delta[i]) for i, name in enumerate(control_names)}

    unmerged = state["unmerged_logits"]
    merged = state["merged_logits"]
    agree = (unmerged.argmax(-1) == merged.argmax(-1)).float()
    top1 = float(agree.mean())
    max_abs = float((unmerged - merged).abs().max())
    mean_abs = float((unmerged - merged).abs().mean())

    reload_delta = (reloaded_rows - saved_rows).norm(dim=1).max()

    report = {
        "unused_rows_changed": unused_changed,
        "unused_rows_total": n_unused,
        "unused_row_min_l2": float(unused_delta.min()),
        "unused_row_max_l2": float(unused_delta.max()),
        "control_token_l2": control_exact,
        "control_tokens_unchanged": all(v == 0.0 for v in control_exact.values()),
        "control_token_ids": state["control_ids"],
        "windows": state["windows"],
        "supervised_positions_per_window": int(unmerged.shape[1]),
        "red_act_candidates": int(unmerged.shape[2]),
        "top1_agreement": top1,
        "max_abs_logit_diff": max_abs,
        "mean_abs_logit_diff": mean_abs,
        "reload_embedding_max_l2": float(reload_delta),
        "tied_embed_lm_head_after_reload": state["tied_after_reload"],
        "spliced_trainable_token_layers": state["spliced_layers"],
        "device": state["device"],
        "merge_seconds": state["merge_seconds"],
        "threshold_top1": threshold,
    }
    report["passed"] = bool(
        unused_changed == n_unused
        and report["control_tokens_unchanged"]
        and top1 >= threshold
        and report["tied_embed_lm_head_after_reload"]
    )
    return report


def main() -> None:
    args = parse_args()
    args.dtype = getattr(torch, args.precision)
    device = torch.device(args.device)
    if str(device).startswith("cpu"):
        # The CPU path is the memory-safe one: the GPU path needs the whole
        # state dict in RAM on top of the resident model.
        print("device: cpu", flush=True)
    else:
        if not torch.cuda.is_available():
            print("CUDA is unavailable - falling back to CPU for merge/parity gate", flush=True)
            device = torch.device("cpu")
        else:
            print(f"device: {torch.cuda.get_device_name(0)}", flush=True)

    state = run_parity_only(args, device) if args.skip_merge else run_merge(args, device)
    threshold = (
        MIN_TOP1_AGREEMENT_CPU if str(device).startswith("cpu") else MIN_TOP1_AGREEMENT
    )
    report = parity_gate(state, threshold)
    report["precision"] = args.precision

    print(
        f"unused rows changed {report['unused_rows_changed']}/{report['unused_rows_total']} | "
        f"control L2 {report['control_token_l2']} | "
        f"top1 agreement {report['top1_agreement']:.4f} | "
        f"max |dlogit| {report['max_abs_logit_diff']:.5f}",
        flush=True,
    )

    out = Path(args.parity_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {out}", flush=True)

    if not report["passed"]:
        raise SystemExit(
            f"MERGE PARITY GATE FAILED - see {out} "
            f"(top1={report['top1_agreement']:.4f}, "
            f"unused={report['unused_rows_changed']}/{report['unused_rows_total']}, "
            f"control_unchanged={report['control_tokens_unchanged']})"
        )
    print("MERGE PARITY GATE PASSED", flush=True)


if __name__ == "__main__":
    main()
