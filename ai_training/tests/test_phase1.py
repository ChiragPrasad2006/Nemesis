"""Phase 1 tests: shift/mask alignment, legal masking, checkpoint I/O, and
the no-leakage closed-loop adapter.

Run with::

    D:\\MLops\\.venv\\Scripts\\python.exe -m pytest ai_training/tests -q
"""
from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai_training.mini_transformer.adapter import (  # noqa: E402
    KNOWN_TURN_TOKENS,
    MiniTransformerRedPolicy,
)
from ai_training.mini_transformer.config import ModelConfig  # noqa: E402
from ai_training.mini_transformer.data import (  # noqa: E402
    HEADER_TOKENS,
    RED_ACT_OFFSET,
    STYLE_TOKENS,
    TURN_TOKENS,
    TURNS_PER_WINDOW,
    WINDOW_TOKENS,
    canonical_loss_mask,
)
from ai_training.mini_transformer.masking import (  # noqa: E402
    ALL_ACTION_IDS,
    GATED_ACTION_IDS,
    legal_action_ids,
    legal_action_ids_for_bucket,
    mask_logits,
    sample_action,
)
from ai_training.mini_transformer.model import (  # noqa: E402
    MiniTransformer,
    masked_lm_loss,
)
from ai_training.paths import ensure_boxing_sim_on_path  # noqa: E402

ensure_boxing_sim_on_path()

from boxing_sim.actions import LOW_STAMINA_GATE, STAMINA_GATED  # noqa: E402
from boxing_sim.policies.observation import Observation  # noqa: E402
from boxing_sim.vocab import (  # noqa: E402
    ID_TO_SYMBOL,
    MOVE_ID,
    MOVE_TOKENS,
    STAM_ID,
    SYMBOL_TO_ID,
)

DATA_DIR = REPO_ROOT / "boxing_sim" / "data"


# --------------------------------------------------------------------------
# 1. shift / mask alignment
# --------------------------------------------------------------------------
def test_canonical_mask_matches_dataset():
    """The loss_mask in the real JSONL equals the canonical turn layout."""
    canon = canonical_loss_mask()
    assert canon.shape == (WINDOW_TOKENS,)
    assert canon.sum() == TURNS_PER_WINDOW

    path = DATA_DIR / "val_gemma.jsonl"
    if not path.exists():
        pytest.skip("val_gemma.jsonl not available")
    with path.open(encoding="utf-8") as handle:
        for i, line in enumerate(handle):
            row = json.loads(line)
            mask = np.asarray(row["loss_mask"], dtype=np.uint8)
            assert np.array_equal(mask, canon), f"row {i}: loss_mask mismatch"
            ids = row["token_ids"]
            for p in np.where(canon == 1)[0]:
                assert ids[p] < 21, f"row {i}: supervised token {ids[p]} is not a move"
            if i >= 3:
                break


def test_supervised_positions_are_red_act_offsets():
    mask = canonical_loss_mask()
    positions = np.where(mask == 1)[0]
    assert len(positions) == TURNS_PER_WINDOW
    for pos in positions:
        assert (pos - HEADER_TOKENS) % TURN_TOKENS == RED_ACT_OFFSET
        assert HEADER_TOKENS <= pos < WINDOW_TOKENS
    # evenly spaced by one turn
    assert list(positions[1:] - positions[:-1]) == [TURN_TOKENS] * (len(positions) - 1)


def test_masked_loss_shifts_labels_correctly():
    """logits[:, :-1] predicts input_ids[:, 1:] -> the mask shifts by one."""
    torch.manual_seed(0)
    model = MiniTransformer(ModelConfig(d_model=32, n_layers=1, n_heads=2, d_ff=64))
    model.eval()

    ids = torch.randint(0, 63, (2, 24))
    mask = torch.zeros(2, 24, dtype=torch.long)
    mask[:, 9] = 1
    mask[:, 18] = 1

    with torch.no_grad():
        logits = model(ids)
    total, n = masked_lm_loss(logits, ids, mask)
    assert n == 4  # two supervised positions per row, shifted

    import torch.nn.functional as F

    manual = 0.0
    for b in range(2):
        for pos in (9, 18):
            manual += float(F.cross_entropy(logits[b, pos - 1], ids[b, pos]))
    assert manual == pytest.approx(float(total), rel=1e-4)


def test_masked_loss_ignores_unmasked_positions():
    torch.manual_seed(1)
    model = MiniTransformer(ModelConfig(d_model=32, n_layers=1, n_heads=2, d_ff=64))
    model.eval()
    ids = torch.randint(0, 63, (1, 24))
    mask = torch.zeros(1, 24, dtype=torch.long)
    mask[:, 9] = 1

    with torch.no_grad():
        logits = model(ids)
    total_a, n_a = masked_lm_loss(logits, ids, mask)

    # Perturbing an *unsupervised* target must not change the loss.
    ids2 = ids.clone()
    ids2[0, 15] = (int(ids2[0, 15]) + 7) % 63
    with torch.no_grad():
        logits2 = model(ids2)
    total_b, n_b = masked_lm_loss(logits2, ids2, mask)
    assert n_a == n_b == 1
    assert float(total_a) == pytest.approx(float(total_b), rel=1e-4)


def test_no_future_leakage_in_model():
    """Changing a future token must not alter earlier logits."""
    torch.manual_seed(2)
    model = MiniTransformer(ModelConfig(d_model=32, n_layers=2, n_heads=2, d_ff=64))
    model.eval()
    ids = torch.randint(0, 63, (1, 30))
    ids2 = ids.clone()
    ids2[0, 25] = (int(ids2[0, 25]) + 11) % 63
    with torch.no_grad():
        l1 = model(ids)
        l2 = model(ids2)
    assert torch.allclose(l1[:, :24], l2[:, :24], atol=1e-4)


# --------------------------------------------------------------------------
# 2. legal action masking
# --------------------------------------------------------------------------
def test_legal_action_ids_respect_stamina_gate():
    high = legal_action_ids(100.0)
    low = legal_action_ids(LOW_STAMINA_GATE - 1.0)
    assert len(high) == 21
    assert len(low) == 21 - len(STAMINA_GATED) == 18
    for name in STAMINA_GATED:
        assert MOVE_ID[name] not in low
        assert MOVE_ID[name] in high
    # exactly at the threshold the gate is not yet active
    assert len(legal_action_ids(LOW_STAMINA_GATE)) == 21


def test_legal_action_ids_for_bucket():
    assert len(legal_action_ids_for_bucket(STAM_ID["RS_LOW"])) == 18
    assert len(legal_action_ids_for_bucket(STAM_ID["RS_MID"])) == 21
    assert len(legal_action_ids_for_bucket(STAM_ID["RS_HIGH"])) == 21


def test_mask_logits_sets_disallowed_to_neg_inf():
    logits = torch.zeros(63)
    allowed = legal_action_ids(LOW_STAMINA_GATE - 1.0)
    masked = mask_logits(logits, allowed)
    for i in range(63):
        if i in allowed:
            assert torch.isfinite(masked[i])
        else:
            assert masked[i] == float("-inf")


def test_sample_action_never_returns_illegal_move():
    torch.manual_seed(3)
    logits = torch.randn(63)
    allowed = legal_action_ids(LOW_STAMINA_GATE - 1.0)
    for _ in range(50):
        pick = sample_action(logits, allowed, temperature=0.3)
        assert pick in allowed
        assert pick not in GATED_ACTION_IDS


def test_sample_action_respects_temperature_zero_sharply():
    logits = torch.zeros(63)
    logits[5] = 50.0  # a strong preference
    allowed = tuple(range(21))
    picks = {sample_action(logits, allowed, temperature=0.01) for _ in range(20)}
    assert picks == {5}


# --------------------------------------------------------------------------
# 3. checkpoint load / inference
# --------------------------------------------------------------------------
def test_checkpoint_roundtrip_and_inference(tmp_path):
    torch.manual_seed(4)
    cfg = ModelConfig(d_model=64, n_layers=2, n_heads=4, d_ff=128)
    model = MiniTransformer(cfg)
    model.eval()  # dropout must be off for a deterministic comparison
    ids = torch.randint(0, 63, (2, 40))
    with torch.no_grad():
        before = model(ids)

    path = tmp_path / "ckpt.pt"
    torch.save({"model": model.state_dict(), "config": cfg.to_dict(), "epoch": 0}, path)

    loaded_ckpt = torch.load(path, map_location="cpu", weights_only=False)
    restored_cfg = ModelConfig.from_dict(loaded_ckpt["config"])
    restored = MiniTransformer(restored_cfg)
    restored.load_state_dict(loaded_ckpt["model"])
    restored.eval()
    with torch.no_grad():
        after = restored(ids)
    assert torch.allclose(before, after, atol=1e-5)

    # the restored config round-trips
    assert restored_cfg.to_dict() == cfg.to_dict()
    assert restored_cfg.vocab_size == 63
    assert restored_cfg.max_seq_len == 384


def test_model_parameter_budget():
    cfg = ModelConfig()
    model = MiniTransformer(cfg)
    n = model.num_parameters()
    assert 3_000_000 <= n <= 5_500_000, f"{n} parameters is outside the 3M-5M budget"


def test_model_rejects_overlong_sequence():
    model = MiniTransformer(ModelConfig(d_model=32, n_layers=1, n_heads=2, d_ff=64))
    with pytest.raises(AssertionError):
        model(torch.randint(0, 63, (1, 400)))


# --------------------------------------------------------------------------
# 4. closed-loop adapter: no leakage + window discipline
# --------------------------------------------------------------------------
def _fake_obs(turn: int = 0, stam: float = 100.0) -> Observation:
    return Observation(
        turn=turn,
        round_no=1,
        ticks_left_in_round=100,
        dist="D_MID",
        ring="R_CENTER",
        angle="ANG_ALIGNED",
        red_stamina="RS_HIGH",
        status="ST_NEUTRAL",
        hp_diff="HP_EVEN",
        clock="CLK_EARLY",
        red_style="STYLE_ADAPTIVE",
        blue_archetype="jab_spammer",
        dist_m=1.8,
        hp_red=100.0,
        hp_blue=100.0,
        stam_red=stam,
        stam_blue=100.0,
        guard_blue=100.0,
        guard_red=100.0,
        blue_recent=(),
        red_recent=(),
        blue_x=-1.0,
        blue_z=0.0,
        red_x=1.0,
        red_z=0.0,
        red_counter_ready=False,
        red_chain_ready=False,
    )


def test_adapter_signature_cannot_receive_blue_action():
    """The adapter's entry point only accepts an Observation."""
    sig = inspect.signature(MiniTransformerRedPolicy.observe_decision)
    assert list(sig.parameters) == ["self", "obs"]
    fields = set(Observation.__dataclass_fields__)
    assert not any("blue_action" in name or name == "blue_act" for name in fields)
    assert "blue_recent" in fields  # only completed turns reach Red


def test_adapter_context_excludes_current_blue_action():
    """The tokens the model sees never contain the current turn's Blue action."""
    torch.manual_seed(5)
    model = MiniTransformer(
        ModelConfig(d_model=32, n_layers=1, n_heads=2, d_ff=64)
    ).eval()
    policy = MiniTransformerRedPolicy(model, "STYLE_ADAPTIVE", device="cpu", seed=7)

    obs = _fake_obs(turn=0)
    policy.observe_decision(obs)
    context = policy._context_ids()
    # header (2) + the 7 tokens known for the current turn
    assert len(context) == HEADER_TOKENS + KNOWN_TURN_TOKENS
    assert context[-KNOWN_TURN_TOKENS:] == policy._obs_tokens(obs)
    # The current turn's BLUE_ACT slot is not there yet.
    assert SYMBOL_TO_ID["N_IDL"] not in context[-KNOWN_TURN_TOKENS:]


def test_adapter_window_stays_within_budget_and_evicts_oldest():
    torch.manual_seed(6)
    model = MiniTransformer(
        ModelConfig(d_model=32, n_layers=1, n_heads=2, d_ff=64)
    ).eval()
    policy = MiniTransformerRedPolicy(model, "STYLE_ADAPTIVE", device="cpu", seed=8)

    for turn in range(120):
        policy.observe_decision(_fake_obs(turn=turn))
        policy.commit("A_JAB", "D_BLK_HI")
        context = policy._context_ids()
        assert len(context) <= policy.window_tokens
        assert len(context) >= HEADER_TOKENS + KNOWN_TURN_TOKENS

    # The buffer holds the most recent turns, oldest evicted.
    assert len(policy._buffer) == policy.max_turns
    assert policy._buffer[-1][-2:] == [
        SYMBOL_TO_ID["A_JAB"],
        SYMBOL_TO_ID["D_BLK_HI"],
    ]


def test_adapter_only_ever_commits_legal_actions():
    torch.manual_seed(7)
    model = MiniTransformer(
        ModelConfig(d_model=32, n_layers=1, n_heads=2, d_ff=64)
    ).eval()
    policy = MiniTransformerRedPolicy(model, "STYLE_COUNTER", device="cpu", seed=9)
    # Low stamina -> the three heavy moves must never be chosen.
    for turn in range(25):
        obs = _fake_obs(turn=turn, stam=LOW_STAMINA_GATE - 5.0)
        action_id, _ = policy.observe_decision(obs)
        assert action_id in legal_action_ids(LOW_STAMINA_GATE - 5.0)
        assert ID_TO_SYMBOL[action_id] not in STAMINA_GATED
        policy.commit(ID_TO_SYMBOL[action_id], "A_CRS")


def test_adapter_decide_matches_observe_decision_shape():
    torch.manual_seed(8)
    model = MiniTransformer(
        ModelConfig(d_model=32, n_layers=1, n_heads=2, d_ff=64)
    ).eval()
    policy = MiniTransformerRedPolicy(model, "STYLE_SWARMER", device="cpu", seed=10)
    obs = _fake_obs(turn=3)
    action_id, prediction = policy.observe_decision(obs)
    assert isinstance(action_id, int)
    assert 0 <= action_id < 21
    assert prediction is None  # the model does not predict Blue's action


def test_adapter_new_round_clears_the_window():
    torch.manual_seed(9)
    model = MiniTransformer(
        ModelConfig(d_model=32, n_layers=1, n_heads=2, d_ff=64)
    ).eval()
    policy = MiniTransformerRedPolicy(model, "STYLE_OUTBOXER", device="cpu", seed=11)
    for turn in range(5):
        policy.observe_decision(_fake_obs(turn=turn))
        policy.commit("A_JAB", "A_CRS")
    assert len(policy._buffer) == 5
    policy.new_round()
    assert len(policy._buffer) == 0
    assert policy._pending_turn == []
