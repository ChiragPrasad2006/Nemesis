# Phase 2 - Gemma 3 1B QLoRA vs. Phase 1

Model: `C:\models\gemma-3-1b-pt` (4-bit NF4, LoRA r=16/alpha=32, 63 trainable token rows).

| Metric | Teacher | Mini-Transformer (Phase 1) | Gemma 3 1B QLoRA (Phase 2) |
|---|---|---|---|
| Red win rate (160 bouts) | 0.7310 | 0.7375 | 0.6375 |
| Adaptive counter acc. (turns 0-10) | n/a | 0.0568 | 0.1091 |
| Adaptive counter acc. (turns 20-41) | n/a | 0.2420 | 0.2375 |
| Adaptive counter lift | n/a | 0.1852 | 0.1284 |
| Illegal stamina-gated moves committed | 0 | 0 | 0 |
| Illegal stamina-gated moves *proposed* (RS_LOW) | 0 | n/a | 0 |
| Val masked CE (21 RED_ACT) | n/a | 1.1709 | 1.2084 |
| Val top-1 accuracy | n/a | 0.5227 | 0.5156 |
| Val top-3 accuracy | n/a | 0.9492 | 0.9398 |
| Test masked CE (21 RED_ACT) | n/a | 1.1699 | 1.2074 |
| Test top-1 accuracy | n/a | 0.5245 | 0.5171 |
| Test top-3 accuracy | n/a | 0.9488 | 0.9397 |
| Illegal gated rate before masking (test) | n/a | 0.0000 | 0.0000 |
| Illegal gated rate after masking (test) | n/a | 0.0000 | 0.0000 |

## Per-style accuracy (Phase 2)

### val

| Style | top-1 | top-3 | CE | illegal before mask | illegal after mask |
|---|---|---|---|---|---|
| STYLE_ADAPTIVE | 0.5053 | 0.9157 | 1.2629 | 0.0000 | 0.0000 |
| STYLE_COUNTER | 0.4483 | 0.9565 | 1.2452 | 0.0002 | 0.0000 |
| STYLE_SWARMER | 0.5468 | 0.9541 | 1.1115 | 0.0000 | 0.0000 |
| STYLE_OUTBOXER | 0.5729 | 0.9393 | 1.1763 | 0.0000 | 0.0000 |

### test

| Style | top-1 | top-3 | CE | illegal before mask | illegal after mask |
|---|---|---|---|---|---|
| STYLE_ADAPTIVE | 0.5081 | 0.9150 | 1.2621 | 0.0000 | 0.0000 |
| STYLE_COUNTER | 0.4498 | 0.9569 | 1.2404 | 0.0000 | 0.0000 |
| STYLE_SWARMER | 0.5449 | 0.9526 | 1.1187 | 0.0000 | 0.0000 |
| STYLE_OUTBOXER | 0.5750 | 0.9389 | 1.1763 | 0.0000 | 0.0000 |

## Closed-loop win rate by style (Phase 2)

| Style | bouts | red win rate |
|---|---|---|
| STYLE_ADAPTIVE | 40 | 0.6500 |
| STYLE_COUNTER | 40 | 0.3500 |
| STYLE_SWARMER | 40 | 1.0000 |
| STYLE_OUTBOXER | 40 | 0.5500 |

## Training

- Steps: 2500 (effective batch 32)
- Training windows: 80,000
- Peak VRAM: 5.09 GB
- Wall time: 11878.0 s
- Best eval CE: 1.2006
