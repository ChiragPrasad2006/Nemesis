# boxing_sim

Deterministic-physics, stochastic-policy 2D boxing simulator and dataset generator.
Blue is the messy human/opponent side; Red is the AI teacher whose decisions become
the training targets.

```
boxing_sim/
  .venv/                  isolated virtualenv (pytest only, stdlib simulator)
  boxing_sim/
    vocab.py              63-token vocabulary + window layout
    geometry.py           8x8 m ring, distance/ring/angle tokenisation
    actions.py            action table, boxing RPS, chain + counter rules
    boxer.py              fighter state
    resolution.py         simultaneous tick resolution
    sim.py                Bout loop, clock, observation snapshots
    policies/
      blue.py             10 archetypes + 10-18% injected noise
      red.py              4 teacher personas, softmax sampling
    dataset.py            380-token windows, stratified splits, transcripts
    cli.py               `python -m boxing_sim generate`
  tests/test_simulator.py contract + balance tests
  requirements.txt
```

## Run

```bash
cd boxing_sim
py -3 -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt

.venv/Scripts/python.exe -m boxing_sim generate --bouts 30000 --out data
.venv/Scripts/python.exe -m pytest tests -q -s
```

`--bouts 100` gives a fast smoke run; `--workers 0` uses `cpu_count - 1`.

## Simulation

* 8.0 m x 8.0 m ring, positions clamped a hand's width inside the ropes.
* 3 rounds x 90 s at a 0.45 s decision cadence: 200 ticks per round, 600 per bout.
* HP 100, stamina 100 (bucketed `RS_HIGH/MID/LOW`), guard integrity 100
  (`ST_BLUE_GUARD_LOW` under 30, guard break at 0).
* Heavy strikes (`A_HKR`, `A_UPP`) set a windup on the tick they are thrown and
  resolve on the next tick; `ST_BLUE_WINDUP` is visible on that resolution tick,
  which gives Red one legitimate tick to read and defend. Stamina is charged at
  windup time, not on release, and windup releases record `N_IDL` follow-through
  in the action stream so gated actions never appear under `RS_LOW`.
* Boxing RPS matches `actions-boxer.pdf` (`D_SLIP_R` evades `A_JAB`, `D_SLIP_L`
  evades `A_CRS`/`A_JAB`, `D_DUCK` evades hooks, `A_BDY` bypasses `D_BLK_HI`
  and drains stamina, `M_DASH` is a burst back-dash).
* Footwork matters: a defender who is moving is a lead target, so the attacker's
  effective reach drops by 0.28 m. That is what keeps 600-tick bouts from turning
  into a slugfest.
* Chain cancels: `A_JAB -> A_CRS`, `A_JAB -> A_CRS -> A_HKL` and
  `A_JAB -> A_BDY -> A_HKL` (1.5x guard damage), `D_DUCK -> A_UPP -> A_HKR`
  (1.5x damage), `D_SLIP_L -> A_HKL` / `D_SLIP_R -> A_CRS` (1.4x damage).
* Stamina: four consecutive strikes double the cost of the fifth onward; below
  `RS_LOW` (30) `M_DASH`, `A_HKR` and `A_UPP` are illegal and fall back to `N_IDL`.

### No-leak rule

`Bout.run` freezes one observation, then calls Red and Blue on that same snapshot.
Red's entry point is `RedPolicy.decide(obs)`: the signature cannot carry Blue's
current action, the observation dataclass has no such field, and Blue's action is
only appended to the history *after* resolution. The dataset reflects this: each
turn emits `RED_ACT` **before** `BLUE_ACT`, so a causal LM teacher never sees the
opponent's answer while predicting it.

## Token stream

63 symbols mapped 1:1 to `<unused0>`..`<unused62>` and integer ids 0..62
(`data/vocab_map.json` holds every direction of the map plus
`legal_red_action_ids = [0..20]`).

Per turn (9 tokens): `DIST, RING, ANGLE, RS, STATUS, HP_DIFF, CLOCK, RED_ACT, BLUE_ACT`.
A 380-token window is `2 header tokens + 42 turns x 9`
(`CTRL_ROUND_START`/`CTRL_KD_RESET` + `STYLE_*`).

## Dataset

`data/train_gemma.jsonl`, `val_gemma.jsonl`, `test_gemma.jsonl` (27k / 1.5k / 1.5k
bouts, stratified 90/5/5 inside every archetype x style cell, including the
final tail window of full rounds so `CLK_LATE`/`CLK_FINAL_LATE` are preserved). Each line:

```json
{"text": "<unused0>...", "token_ids": [0, ...], "loss_mask": [0, 0, ...],
 "meta": {"red_style": "STYLE_ADAPTIVE", "blue_archetype": "jab_spammer", "red_win": true}}
```

`loss_mask` is 1 only at the 42 `RED_ACT` indices, so both Gemma 3 1B QLoRA
(Unsloth/TRL `SFTTrainer` with `completion_only_loss`-style masking) and a small
character-level Transformer trained on `token_ids` learn the teacher policy only.
`data/debug_samples.txt` has 20 turn-by-turn transcripts for eyeballing.

## Tests

`tests/test_simulator.py` checks the 9-token stride and 380-token length, the
absence of any path from Blue's current action into Red's decision, that all 63
tokens appear (it prints a frequency histogram), that no gated action is ever
emitted below 30 stamina, plus the Red win rate and the adaptive counter-accuracy
lift (turns 20-41 vs 0-10).
