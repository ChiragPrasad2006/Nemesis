# Phase 5 - post-battle adaptive learning

Device: NVIDIA GeForce RTX 5060 Ti.  Base model: `nemesis_gemma3_1b_q4_k_m.gguf`.  Adapted model: `nemesis_gemma3_1b_adapted_q4_k_m.gguf`.

## Relabeling

| Metric | Value |
|---|---|
| Turns total | 1800 |
| Turns relabeled | 946 |
| Turns retained | 854 |
| Illegal relabels | 0 |

## Exploit adaptation (A_JAB -> A_BDY -> A_HKL)

The simulator's counter has two halves and both are measured: the **evasion** (Red's action cleanly beats Blue's strike, so no damage lands) and the **counter** (Red takes the counter window the evade opened and lands the punish, worth 1.4x-1.5x damage). A policy that only defends can hold the opponent off but loses on points; the adapted policy converts evasions into punishes.

| Metric | Before | After | Delta |
|---|---|---|---|
| Red win rate (20 bouts) | 0.0000 | 1.0000 | +1.0000 |
| Counter rate (open window punished) | 0.0000 | 0.8890 | +0.8890 |
| Evasion rate (clean defence) | 0.8598 | 0.4722 | -0.3875 |
| Counter + evasion rate | 0.8598 | 0.8373 | -0.0224 |
| Punishes taken | 0 | 1834 | - |
| Counter windows opened | 3430 | 2063 | - |
| Illegal gated moves proposed | 0 | 0 | - |

## Core regression (stratified boxing_sim bouts)

| Metric | Before | After | Delta |
|---|---|---|---|
| Red win rate (40 bouts) | 0.6750 | 0.6750 | +0.0000 |
| Illegal gated moves proposed | 0 | 0 | - |

## Pipeline

| Stage | Wall clock |
|---|---|
| Relabel | 0.1 s |
| QLoRA update (120 steps) | 402.9 s |
| Merge (BF16, parity gate) | 209.5 s |
| Tokenizer restore | 1.9 s |
| Q4_K_M export | 44.4 s |
| Merge + export | 255.8 s |
| Total | 658.8 s |
| Peak VRAM during the update | 1.77 GB |

- Adapted adapter: `D:\MLops\nemesis_exports\adapted\latest_adapter`
- Adapted model: `D:\MLops\nemesis_exports\adapted\nemesis_gemma3_1b_adapted_q4_k_m.gguf`

## Live TCP round trip (reloaded adapted model)

| Metric | Value |
|---|---|
| Turns | 50 |
| Mean RTT | 6.64 ms |
| p95 RTT | 12.44 ms |
| Max RTT | 15.80 ms |
| Errors | 0 |
| Illegal moves | 0 |

## Verdict

- PASS - counter rate improved (open window punished)
- PASS - win rate lifted against the exploit
- PASS - no catastrophic forgetting (win rate drop <= 0.05)
- PASS - mean TCP RTT < 10 ms
- PASS - 0 illegal moves over the TCP run
- PASS - 0 illegal relabels

### Measured lifts

| Lift | Value |
|---|---|
| Win rate vs the exploit | +1.0000 |
| Counter rate (open window punished) | +0.8890 |
| Evasion rate (clean defence) | -0.3875 |
| Counter + evasion rate | -0.0224 |
| Core win-rate drop (40 bouts) | +0.0000 |
