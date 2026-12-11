# AI Training - Phase 1 & 2

Baseline AI work for the Nemesis boxing policy. Everything runs on the
**RTX 5060 Ti (cuda:0)** with `D:\MLops\.venv\Scripts\python.exe`; the
scripts refuse to run on any other device.

```powershell
D:\MLops\.venv\Scripts\python.exe -m ai_training.train_mini_transformer
D:\MLops\.venv\Scripts\python.exe -m ai_training.smoke_test_gemma3
D:\MLops\.venv\Scripts\python.exe -m ai_training.eval_baseline
D:\MLops\.venv\Scripts\python.exe -m ai_training.collect_results
D:\MLops\.venv\Scripts\python.exe -m pytest ai_training/tests -q
```

## Phase 2 - Gemma 3 1B QLoRA

```powershell
# Train: stratified 80 000-window budget, 2 500 steps, effective batch 32
D:\MLops\.venv\Scripts\python.exe -m ai_training.gemma3_qlora.train_gemma3

# Evaluate: offline val/test + 160 closed-loop bouts + the report
D:\MLops\.venv\Scripts\python.exe -m ai_training.eval_gemma3

# The closed loop is batched by default; use --closed-loop-group 1 for the
# one-policy-per-bout driver (10x slower, identical metrics).
D:\MLops\.venv\Scripts\python.exe -m ai_training.eval_gemma3 --closed-loop-group 8
```

Useful training flags: `--max-train-samples`, `--max-steps`, `--full-epoch`,
`--resume <checkpoint_dir>`, `--eval-every`, `--gradient-checkpointing`.

## Phase 3 - merged GGUF + sub-10 ms local inference

```powershell
# Part A: lossless BF16 merge + the mandatory parity gate
D:\MLops\.venv\Scripts\python.exe -m ai_training.export.merge_gemma3

# Part B: F16 GGUF -> Q4_K_M + Q8_0, token-map check, F16 cleanup
D:\MLops\.venv\Scripts\python.exe -m ai_training.export.quantize_gguf

# Part C: the localhost server Unity connects to in Phase 4
D:\MLops\.venv\Scripts\python.exe -m ai_training.inference.server --model Q4_K_M

# Part D: latency + closed-loop benchmarks and the report
D:\MLops\.venv\Scripts\python.exe -m ai_training.inference.bench_phase3
```

All large artefacts live on `D:` and are never committed:
`D:\MLops\nemesis_exports\gemma3_1b_merged_bf16` (BF16, ~2 GB),
`D:\MLops\nemesis_exports\gguf\nemesis_gemma3_1b_q4_k_m.gguf` (~0.8 GB) and
`...q8_0.gguf` (~1.0 GB). The intermediate F16 GGUF is deleted once both
quantised files pass the token-map check.

### Phase 3 package (`export/`, `inference/`)

| Path | Purpose |
|------|---------|
| `export/merge_gemma3.py` | BF16 merge of LoRA + `trainable_token_indices`, parity gate |
| `export/quantize_gguf.py` | `convert_hf_to_gguf` + `llama-quantize`, token verification |
| `export/fix_tokenizer.py` | restores the original gemma3 tokenizer files |
| `export/patch_converter.py` | relaxes the gemma3 `<image_soft_token>` assert |
| `inference/llama_ctypes.py` | `ctypes` binding for the prebuilt `llama.dll` |
| `inference/engine.py` | persistent-KV incremental engine + chunk eviction |
| `inference/protocol.py` | newline-delimited JSON messages |
| `inference/server.py` | TCP server (`127.0.0.1:5055`, `TCP_NODELAY`) |
| `inference/bench_phase3.py` | latency + closed-loop benchmarks and the report |
| `tests/test_phase3.py` | parity, token map, eviction stride, gating, server |
| `results/phase3_merge_parity.json` | the merge gate numbers |
| `results/phase3_gguf_build.json` | GGUF sizes + token-map verification |
| `results/phase3_benchmarks.json` | every measured number |
| `results/phase3_report.md` | the side-by-side report |

### Backend note

`llama-cpp-python` cannot be built on this machine (no `nvcc`, no prebuilt
Windows CUDA wheel, RTX 5060 Ti is Blackwell `sm_120`), so the engine drives
the official prebuilt Windows CUDA binaries in `D:\llama.cpp` through
`llama.dll` + `ctypes`. That backend is also the only one that exposes
`llama_memory_seq_rm` / `llama_memory_seq_add`, which the header-preserving
9-token chunk eviction needs. The token order is identical to
`gemma3_qlora/adapter.py`: header `[CTRL_ROUND_START][STYLE_X]`, then per turn
`[7 obs][RED_ACT][BLUE_ACT]`; the decision tick feeds the previous turn's two
action tokens plus the 7 new observation tokens as **one** 9-token pass.

## Layout

| Path | Purpose |
|------|---------|
| `paths.py` | Repo layout, GPU pinning (`select_training_gpu`), metrics merging |
| `mini_transformer/config.py` | `ModelConfig` / `TrainConfig` |
| `mini_transformer/model.py` | Pre-LN causal Transformer (RoPE) + `masked_lm_loss` |
| `mini_transformer/data.py` | One-off JSONL -> `uint8` cache on the D: drive |
| `mini_transformer/masking.py` | Legal-action masking (stamina gate) |
| `mini_training/adapter.py` | Live Red policy for `boxing_sim` (9-token sliding window) |
| `train_mini_transformer.py` | Training loop (bf16, AdamW, cosine LR) |
| `smoke_test_gemma3.py` | Part B: Gemma-3-1B 4-bit QLoRA + `trainable_token_indices` |
| `eval_baseline.py` | Part C: offline metrics, closed-loop bouts, latency |
| `tests/test_phase1.py` | Shift/mask alignment, legal masking, checkpoint I/O, no-leak adapter |
| `results/phase1_metrics.json` | Every measured number |

### Phase 2 package (`gemma3_qlora/`)

| Path | Purpose |
|------|---------|
| `gemma3_qlora/config.py` | `ModelConfig` / `TrainConfig` / `EvalConfig`, token-id constants |
| `gemma3_qlora/dataset.py` | Window loading, 40-cell stratification, the masked loss |
| `gemma3_qlora/train_gemma3.py` | The QLoRA training loop (cosine LR, grad accum, eval) |
| `gemma3_qlora/adapter.py` | `Gemma3RedPolicy` (live policy) + adapter load/save |
| `eval_gemma3.py` | Head-to-head evaluation vs. Teacher and the Mini-Transformer |
| `tests/test_phase2.py` | Adapter round-trip, shift alignment, no-leak + eviction contract |
| `results/phase2_comparison.json` | Every measured number |
| `results/phase2_report.md` | Side-by-side Markdown table |

## Key invariants

**Causal shift.** `logits[:, :-1]` predicts `input_ids[:, 1:]`, so the mask
applied to the *labels* is `loss_mask[:, 1:]`. A supervised label is always a
RED_ACT move (`<unused0>..<unused20>` in the Gemma vocabulary). The window
layout is `2 header + 42 turns x 9 tokens`; the RED_ACT token sits at slot 7
of each turn block.

**Gemma ids.** The boxing vocabulary is 63 symbols; in the Gemma tokenizer
they are `<unused0>..<unused62>`, i.e. the contiguous ids 6..68. A boxing id
`i` maps to the Gemma id `i + 6`.

**Restricted logits.** The forward pass only materialises the 42 logit
positions that predict a RED_ACT token (`logits_to_keep` with an index
tensor). This is *bit-identical* to the unrestricted forward (verified: max
abs diff 0.0) and keeps the peak VRAM inside the 8 GB card without gradient
checkpointing.

**No leakage.** The live adapter only ever receives an `Observation`, which
has no field for Blue's current action. Blue's action enters the window only
after the turn is resolved, as slot 8 of the completed 9-token chunk.

**Stamina gate.** `M_DASH`, `A_HKR` and `A_UPP` are illegal below 30 stamina
(`RS_LOW`). The policy masks them; the measured illegal-move rate is 0.

Note that the simulator rewrites an illegal stamina-gated move to `N_IDL`
*before* it is recorded, so the recorded `red_action` can never show a
violation - the closed-loop `illegal_gated_committed` counter is
structurally 0 for any policy. The evaluator therefore also reports
`illegal_gated_proposed`, which counts the action the *policy* proposed at
an `RS_LOW` decision point (before the simulator sanitises it). That is the
number that actually verifies the policy's 21-move masking.

**GPU.** `select_training_gpu()` asserts the device name is the RTX 5060 Ti
and raises otherwise.

**Do not run GPU tests while a GPU training job is live.** A second 4-bit
model on the same card (e.g. `pytest` loading the adapter) roughly triples
the training step time and can exhaust the pagefile.

**The closed loop is batched.** A single live policy issues 7-token and
2-token forwards, which leaves the GPU *kernel-launch-bound* (measured:
12-46% utilisation and 13-28 W of a 162 W budget). The bouts are
independent, so `eval_gemma3` runs them in groups of `--closed-loop-group`
(default 8) that advance in lockstep and share one batched forward. That
is a **~10x wall-clock win** with identical reported metrics (verified:
win rate, avg turns, counter accuracy and the illegal-move counters all
match the unbatched driver exactly). `--closed-loop-group 1` restores the
one-policy-per-bout driver.

**`logits_to_keep=1`.** Gemma 3 has a 262 144-token vocabulary, so the
unrestricted head allocates 5.8 GiB for a 380-token window. The live
policy asks for the final position only, which is *bit-identical* to the
unrestricted head for that position (verified: max abs diff 0.0).

## Data cache

`boxing_sim/data/*.jsonl` is ~2 GB of JSON and is parsed **once** into
`uint8` arrays under `D:/nemesis_cache/mini_transformer` (override with
`NEMESIS_CACHE_DIR`). Rebuilding takes ~36 s for all 360,685 train windows.
The per-window Blue archetype (needed for the 40-cell stratification) is
cached separately under `D:/nemesis_cache/gemma3_qlora`.

## Checkpoints

The best checkpoint is written to
`ai_training/checkpoints/mini_transformer_best.pt` (54 MB, git-ignored) and
mirrored on the D: drive. Only the best epoch is kept.

Phase 2 writes **only PEFT adapters** (LoRA r=16 + the 63 trainable token
rows, ~55 MB) to `ai_training/checkpoints/gemma3_qlora/` - git-ignored. The
best adapter goes to `best/`; the latest resumable state (adapter +
optimiser + scheduler) goes to `last/step_<N>/`, with `save_total_limit=2`.
A merged 2 GB checkpoint is never written.
