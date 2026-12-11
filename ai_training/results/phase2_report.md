# Phase 2 - Gemma 3 1B QLoRA: 80k baseline vs full epoch

Model: `C:\models\gemma-3-1b-pt` (4-bit NF4, LoRA r=16/alpha=32, 63 trainable token rows).

| Metric | Teacher | Mini-Transformer (Phase 1) | Gemma 3 1B QLoRA (80k) | Gemma 3 1B QLoRA (Full Epoch) |
|---|---|---|---|---|
| Red win rate (160 bouts) | 0.7310 | 0.7375 | 0.6375 | 0.6750 |
| Adaptive counter acc. (turns 0-10) | n/a | 0.0568 | 0.1091 | 0.0523 |
| Adaptive counter acc. (turns 20-41) | n/a | 0.2420 | 0.2375 | 0.2386 |
| Adaptive counter lift | n/a | 0.1852 | 0.1284 | 0.1864 |
| Illegal stamina-gated moves committed | 0 | 0 | 0 | 0 |
| Illegal stamina-gated moves *proposed* (RS_LOW) | 0 | n/a | 0 | 0 |
| Val masked CE (21 RED_ACT) | n/a | 1.1709 | 1.2084 | 1.1757 |
| Val top-1 accuracy | n/a | 0.5227 | 0.5156 | 0.5215 |
| Val top-3 accuracy | n/a | 0.9492 | 0.9398 | 0.9479 |
| Test masked CE (21 RED_ACT) | n/a | 1.1699 | 1.2074 | 1.1749 |
| Test top-1 accuracy | n/a | 0.5245 | 0.5171 | 0.5229 |
| Test top-3 accuracy | n/a | 0.9488 | 0.9397 | 0.9476 |
| Illegal gated rate before masking (test) | n/a | 0.0000 | 0.0000 | 0.0000 |
| Illegal gated rate after masking (test) | n/a | 0.0000 | 0.0000 | 0.0000 |

## Per-style closed-loop win rate

| Style | Mini-Transformer (Phase 1) | Gemma 3 1B QLoRA (80k) | Gemma 3 1B QLoRA (Full Epoch) | Delta vs 80k |
|---|---|---|---|---|
| STYLE_SWARMER | 1.0000 | 1.0000 | 1.0000 | +0.0000 |
| STYLE_ADAPTIVE | 0.6750 | 0.6500 | 0.7000 | +0.0500 |
| STYLE_OUTBOXER | 0.6000 | 0.5500 | 0.4500 | -0.1000 |
| STYLE_COUNTER | 0.6750 | 0.3500 | 0.5500 | +0.2000 |

`STYLE_COUNTER`: 80k 0.3500 -> full epoch 0.5500 (+0.2000); Phase 1 0.6750.

## Per-style accuracy (val, full epoch)

| Style | top-1 | top-3 | CE | illegal before mask | illegal after mask |
|---|---|---|---|---|---|
| STYLE_ADAPTIVE | 0.5199 | 0.9361 | 1.1837 | 0.0000 | 0.0000 |
| STYLE_COUNTER | 0.4486 | 0.9577 | 1.2396 | 0.0000 | 0.0000 |
| STYLE_SWARMER | 0.5481 | 0.9560 | 1.1026 | 0.0000 | 0.0000 |
| STYLE_OUTBOXER | 0.5780 | 0.9455 | 1.1497 | 0.0000 | 0.0000 |

## Per-style accuracy (test, full epoch)

| Style | top-1 | top-3 | CE | illegal before mask | illegal after mask |
|---|---|---|---|---|---|
| STYLE_ADAPTIVE | 0.5230 | 0.9354 | 1.1825 | 0.0000 | 0.0000 |
| STYLE_COUNTER | 0.4505 | 0.9583 | 1.2349 | 0.0000 | 0.0000 |
| STYLE_SWARMER | 0.5458 | 0.9543 | 1.1095 | 0.0000 | 0.0000 |
| STYLE_OUTBOXER | 0.5801 | 0.9450 | 1.1492 | 0.0000 | 0.0000 |

## Training

| Run | windows | steps | peak VRAM | best eval CE | wall time |
|---|---|---|---|---|---|
| Gemma 3 1B QLoRA (80k) | 80000 | 2500 | 5.09 GB | 1.2006 | 11878.0 s |
| Gemma 3 1B QLoRA (Full Epoch) | 360685 | 11272 | 5.10 GB | 1.1687 | 30240.9 s |

- Full-epoch LR schedule: lr=0.000120, warmup=338 steps, effective batch 32.
- Optimizer: paged_adamw_8bit.
