# Phase 3 - merged GGUF Gemma 3 1B: latency and closed-loop quality

Device: NVIDIA GeForce RTX 5060 Ti.  Backend: llama.dll (ctypes, CUDA).  Context: 512 tokens, 380-token window, header-preserving 9-token chunk eviction.

## Merge parity gate (Part A)

| Check | Value | Pass |
|---|---|---|
| `<unused0..62>` embedding rows changed | 63/63 | True |
| Control text tokens L2 delta | the 0.0, boxer 0.0, round 0.0, punch 0.0, boxing 0.0 | True |
| Top-1 RED_ACT agreement (unmerged vs merged BF16) | 0.9955 | True |
| Max abs logit diff | 0.34375 | - |

## Pure engine latency (warmed, Unity closed)

| Quant | mean | p50 | p95 | p99 | max | turns | evictions | ctx range | peak VRAM |
|---|---|---|---|---|---|---|---|---|---|
| Q4_K_M | 7.01 | 7.05 | 7.79 | 8.98 | 13.31 | 500 | 458 | 9-378 | 2204 MB (+1437 vs idle) |
| Q8_0 | 7.16 | 7.20 | 7.91 | 8.88 | 13.21 | 500 | 458 | 9-378 | 3204 MB (+1549 vs idle) |

## End-to-end TCP round trip (client -> server -> client)

| Quant | turns | mean | p50 | p95 | p99 | max |
|---|---|---|---|---|---|---|
| Q4_K_M | 200 | 6.25 | 6.39 | 6.81 | 8.79 | 11.97 |
| Q8_0 | 200 | 6.63 | 6.84 | 7.21 | 8.66 | 10.08 |

## Closed-loop `boxing_sim` (160 stratified bouts, seed 20240)

| Metric | Full-Epoch BF16/4-bit PEFT | GGUF Q8_0 | GGUF Q4_K_M |
|---|---|---|---|
| Red win rate (160 bouts) | 0.6750 | 0.7250 | 0.7125 |
| KO bouts | 51 | 59 | 60 |
| Avg turns | 535.6 | 519.0 | 517.1 |
| Adaptive counter acc. (turns 0-10) | 0.0523 | 0.0682 | 0.0705 |
| Adaptive counter acc. (turns 20-41) | 0.2386 | 0.2614 | 0.2511 |
| Adaptive counter lift | 0.1864 | 0.1932 | 0.1807 |
| Illegal stamina-gated moves committed | 0 | 0 | 0 |
| Illegal stamina-gated moves proposed (RS_LOW) | 0 | 0 | 0 |

### Per-style Red win rate

| Style | Full-Epoch BF16/4-bit PEFT | GGUF Q8_0 | GGUF Q4_K_M |
|---|---|---|---|
| STYLE_SWARMER | 1.00 | 1.00 | 1.00 |
| STYLE_ADAPTIVE | 0.70 | 0.62 | 0.65 |
| STYLE_OUTBOXER | 0.45 | 0.65 | 0.53 |
| STYLE_COUNTER | 0.55 | 0.62 | 0.68 |

## GGUF artefacts

| Quant | File | Size | `<unusedN>` map |
|---|---|---|---|
| Q4_K_M | nemesis_gemma3_1b_q4_k_m.gguf | 768.7 MB | ok |
| Q8_0 | nemesis_gemma3_1b_q8_0.gguf | 1019.8 MB | ok |
