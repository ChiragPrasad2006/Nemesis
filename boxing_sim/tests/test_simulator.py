"""Simulator / dataset contract tests.

Covers: window stride and length, zero future leakage, all 63 tokens alive,
no illegal stamina actions in RED_ACT, and Red win rate plus the adaptive
counter-accuracy lift.
"""
from __future__ import annotations

import inspect
import json
from collections import Counter

import pytest

from boxing_sim.actions import ACTIONS, LOW_STAMINA_GATE, STAMINA_GATED
from boxing_sim.dataset import SPLITS, generate
from boxing_sim.policies.blue import ARCHETYPES
from boxing_sim.policies.observation import Observation
from boxing_sim.policies.red import RED_STYLES, RedPolicy
from boxing_sim.sim import Bout
from boxing_sim.vocab import (
    HEADER_TOKENS,
    RED_ACT_OFFSET,
    SYMBOLS,
    TURN_TOKENS,
    TURNS_PER_WINDOW,
    WINDOW_TOKENS,
)


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    out = tmp_path_factory.mktemp("boxing_data")
    generate(str(out), bouts=100, seed=2024, workers=1, debug_bouts=2, progress=False)
    return out


@pytest.fixture(scope="module")
def results():
    bouts = []
    for index in range(160):
        archetype = ARCHETYPES[index % len(ARCHETYPES)]
        style = RED_STYLES[(index // len(ARCHETYPES)) % len(RED_STYLES)]
        bouts.append(Bout(index, archetype, style, 4242 + index * 17).run())
    return bouts


def _iter_samples(path):
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line)


# 1 ---------------------------------------------------------------------------
def test_window_stride_and_length(generated):
    checked = 0
    for split in SPLITS:
        for sample in _iter_samples(generated / f"{split}_gemma.jsonl"):
            ids = sample["token_ids"]
            mask = sample["loss_mask"]
            text = sample["text"]
            assert len(ids) == WINDOW_TOKENS <= 384
            assert len(mask) == WINDOW_TOKENS
            assert len(text) > 0
            # 2 header + 42 turns x 9 tokens
            assert len(ids) == HEADER_TOKENS + TURNS_PER_WINDOW * TURN_TOKENS
            red_positions = [
                HEADER_TOKENS + turn * TURN_TOKENS + RED_ACT_OFFSET
                for turn in range(TURNS_PER_WINDOW)
            ]
            assert [i for i, flag in enumerate(mask) if flag] == red_positions
            assert sum(mask) == TURNS_PER_WINDOW
            assert all(i < 21 for i in (ids[p] for p in red_positions))
            checked += 1
    assert checked > 0


# 2 ---------------------------------------------------------------------------
def test_no_future_leakage():
    signature = inspect.signature(RedPolicy.decide)
    assert list(signature.parameters) == ["self", "obs"]
    fields = set(Observation.__dataclass_fields__)
    assert not any("blue_action" in name or name == "blue_act" for name in fields)
    assert "blue_recent" in fields  # only completed turns reach Red

    seen = []

    class Probe(RedPolicy):
        def observe_decision(self, obs):
            seen.append(len(obs.blue_recent))
            return super().observe_decision(obs)

    bout = Bout(0, "jab_spammer", "STYLE_ADAPTIVE", 11)
    bout.red_policy = Probe("STYLE_ADAPTIVE", 5)
    result = bout.run()
    assert seen, "policy was never consulted"
    assert len(seen) == len(result.turns)
    # At turn t Red has seen exactly t completed Blue actions, capped at 6.
    assert seen == [min(turn, 6) for turn in range(len(seen))]


# 3 ---------------------------------------------------------------------------
def test_all_63_tokens_present(generated, capsys):
    counts = Counter()
    for split in SPLITS:
        for sample in _iter_samples(generated / f"{split}_gemma.jsonl"):
            counts.update(sample["token_ids"])

    missing = [SYMBOLS[i] for i in range(len(SYMBOLS)) if counts[i] == 0]
    total = sum(counts.values())
    histogram = sorted(
        ((counts[i], SYMBOLS[i]) for i in range(len(SYMBOLS))), reverse=True
    )
    with capsys.disabled():
        print("\n--- token frequency histogram (100 bouts) ---")
        for count, name in histogram:
            share = 100.0 * count / max(total, 1)
            print(f"{name:<18} {count:>10}  {share:6.3f}%")
    assert not missing, f"dead tokens: {missing}"
    assert len(SYMBOLS) == 63


# 4 ---------------------------------------------------------------------------
def test_no_illegal_stamina_actions(results):
    violations = []
    gated_turns = 0
    for bout in results:
        for turn in bout.turns:
            if turn.red_action in STAMINA_GATED:
                gated_turns += 1
                if turn.red_stamina_before < LOW_STAMINA_GATE:
                    violations.append(
                        (bout.bout_id, turn.turn, turn.red_action, round(turn.red_stamina_before, 2))
                    )
            if turn.blue_action in STAMINA_GATED and turn.blue_stamina_before < LOW_STAMINA_GATE:
                violations.append(
                    (bout.bout_id, turn.turn, f"blue:{turn.blue_action}", round(turn.blue_stamina_before, 2))
                )
    assert gated_turns > 0, "gated actions never sampled - test would be vacuous"
    assert not violations, f"illegal low-stamina actions: {violations[:5]}"


# 5 ---------------------------------------------------------------------------
def test_red_win_rate(results):
    rate = sum(1 for bout in results if bout.red_win) / len(results)
    print(f"\nRed win rate over {len(results)} bouts: {rate:.3f}")
    assert 0.15 < rate < 0.95, rate


def test_adaptive_counter_lift(results):
    def accuracy(low, high):
        turns = hits = 0
        for bout in results:
            if bout.red_style != "STYLE_ADAPTIVE":
                continue
            for turn in bout.turns:
                if low <= turn.turn <= high:
                    turns += 1
                    hits += int(turn.prediction_hit)
        return hits / turns, turns

    early, early_turns = accuracy(0, 10)
    late, late_turns = accuracy(20, 41)
    print(
        f"\nadaptive counter accuracy: turns 0-10={early:.3f} ({early_turns} turns) "
        f"turns 20-41={late:.3f} ({late_turns} turns)"
    )
    assert early_turns > 0 and late_turns > 0
    assert late > early, (early, late)


# 6 ---------------------------------------------------------------------------
def test_rps_and_chain_contracts():
    import random
    from boxing_sim.actions import chain_bonus, counter_multiplier, defense_outcome, is_chain_prefix
    from boxing_sim.boxer import Boxer
    from boxing_sim.resolution import resolve_turn

    # Alignment with actions-boxer.pdf
    assert defense_outcome("D_SLIP_R", "A_JAB") == "evade"
    assert defense_outcome("D_SLIP_R", "A_HKL") == "hit"
    assert defense_outcome("D_BLK_LO", "A_CRS") == "hit"
    assert defense_outcome("D_BLK_LO", "A_BDY") == "block"
    assert defense_outcome("D_BLK_HI", "A_BDY") == "hit"

    # Slip counter should not double-multiply 1.4 x 1.4
    dmg_mult, _, _ = chain_bonus(["D_SLIP_L"], "A_HKL")
    assert dmg_mult * counter_multiplier("D_SLIP_L", "A_HKL") == pytest.approx(1.40)

    # Passive defend clears chain_seq; D_DUCK -> A_UPP -> A_HKR cancels immediately
    rng = random.Random(7)
    blue = Boxer("blue", pos=(-0.5, 0.0))
    red = Boxer("red", pos=(0.5, 0.0))
    resolve_turn(blue, red, "N_IDL", "A_JAB", rng)
    assert red.chain_seq == ["A_JAB"]
    resolve_turn(blue, red, "N_IDL", "D_BLK_HI", rng)
    assert red.chain_seq == []

    # D_DUCK evades A_HKR -> A_UPP resolves immediately -> A_HKR resolves immediately
    blue.windup = "A_HKR"
    resolve_turn(blue, red, "N_IDL", "D_DUCK", rng)
    assert red.chain_seq == ["D_DUCK"]
    assert red.counter_kind == "D_DUCK"
    ev1 = resolve_turn(blue, red, "N_IDL", "A_UPP", rng)
    assert red.windup is None and ev1.resolved_red == "A_UPP"
    assert is_chain_prefix(red.chain_seq)
    ev2 = resolve_turn(blue, red, "N_IDL", "A_HKR", rng)
    assert red.windup is None and ev2.resolved_red == "A_HKR"


def test_windup_release_survives_stamina_drop_and_whiff_exposes():
    import random
    from boxing_sim.boxer import Boxer
    from boxing_sim.resolution import resolve_turn

    rng = random.Random(3)
    blue = Boxer("blue", pos=(-0.6, 0.0), stamina=35.0)
    red = Boxer("red", pos=(0.6, 0.0))
    ev0 = resolve_turn(blue, red, "A_HKR", "N_IDL", rng)
    assert blue.windup == "A_HKR"
    assert blue.stamina < 30.0
    assert ev0.resolved_blue == "A_HKR"

    # Move Red far away so Blue's wound-up A_HKR whiffs on release tick.
    red.pos = (3.5, 0.0)
    ev1 = resolve_turn(blue, red, "N_IDL", "N_IDL", rng)
    assert ev1.resolved_blue == "A_HKR"
    assert blue.exposed in ("ANG_B_FLANK_L", "ANG_B_FLANK_R")


def test_stratified_split_quotas():
    from boxing_sim.dataset import assign_splits

    s100 = assign_splits(100, seed=42)
    assert Counter(s100) == {"train": 90, "val": 5, "test": 5}
    s30k = assign_splits(30000, seed=1234)
    assert Counter(s30k) == {"train": 27000, "val": 1500, "test": 1500}


def test_cli_module_entrypoint():
    import subprocess
    import sys

    proc = subprocess.run(
        [sys.executable, "-m", "boxing_sim", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "generate" in proc.stdout
