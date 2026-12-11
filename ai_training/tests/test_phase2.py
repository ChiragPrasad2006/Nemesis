"""Phase 2 tests: adapter loading, causal-shift alignment, and the closed-loop
no-leakage contract.

Run with::

    D:\\MLops\\.venv\\Scripts\\python.exe -m pytest ai_training/tests -q

The GPU tests are skipped automatically when the Phase 2 adapter has not been
trained yet, so the suite stays green on a fresh clone.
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

from ai_training.gemma3_qlora.adapter import (  # noqa: E402
    KNOWN_TURN_TOKENS,
    Gemma3RedPolicy,
    boxing_to_gemma,
    gemma_to_boxing,
    trim_cache_head,
)
from ai_training.gemma3_qlora.config import (  # noqa: E402
    EMBED_MODULE_NAME,
    GEMMA_RED_ACT_TOKEN_IDS,
    GEMMA_UNUSED_TOKEN_IDS,
)
from ai_training.gemma3_qlora.dataset import (  # noqa: E402
    NUM_CELLS,
    canonical_loss_mask,
    masked_red_act_loss,
    supervised_label_positions,
    supervised_logit_positions,
    to_gemma_ids,
)
from ai_training.mini_transformer.data import (  # noqa: E402
    HEADER_TOKENS,
    RED_ACT_OFFSET,
    STYLE_TOKENS,
    TURN_TOKENS,
    TURNS_PER_WINDOW,
    WINDOW_TOKENS,
)
from ai_training.mini_transformer.masking import (  # noqa: E402
    GATED_ACTION_IDS,
    legal_action_ids,
)
from ai_training.paths import ensure_boxing_sim_on_path  # noqa: E402

ensure_boxing_sim_on_path()

from boxing_sim.actions import LOW_STAMINA_GATE, STAMINA_GATED  # noqa: E402
from boxing_sim.policies.observation import Observation  # noqa: E402
from boxing_sim.vocab import ID_TO_SYMBOL, SYMBOL_TO_ID  # noqa: E402

DATA_DIR = REPO_ROOT / "boxing_sim" / "data"
BEST_ADAPTER = REPO_ROOT / "ai_training" / "checkpoints" / "gemma3_qlora" / "best"

needs_adapter = pytest.mark.skipif(
    not (BEST_ADAPTER / "adapter_config.json").exists(),
    reason="Phase 2 adapter has not been trained yet",
)
needs_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs CUDA"
)


# --------------------------------------------------------------------------
# 1. vocabulary + causal shift
# --------------------------------------------------------------------------
def test_gemma_token_mapping_is_the_verified_offset():
    """Boxing id ``i`` -> Gemma ``<unused{i}>`` -> id ``i + 6``."""
    assert GEMMA_UNUSED_TOKEN_IDS == tuple(range(6, 69))
    assert GEMMA_RED_ACT_TOKEN_IDS == tuple(range(6, 27))
    for i in (0, 20, 62):
        assert boxing_to_gemma(i) == i + 6
        assert gemma_to_boxing(i + 6) == i


def test_canonical_loss_mask_marks_only_red_act_slots():
    mask = canonical_loss_mask()
    assert mask.shape == (WINDOW_TOKENS,)
    assert mask.sum() == TURNS_PER_WINDOW == 42

    positions = supervised_label_positions()
    assert positions.tolist() == [
        HEADER_TOKENS + t * TURN_TOKENS + RED_ACT_OFFSET for t in range(TURNS_PER_WINDOW)
    ]
    for pos in positions:
        assert mask[pos] == 1
        assert (pos - HEADER_TOKENS) % TURN_TOKENS == RED_ACT_OFFSET
    assert list(positions[1:] - positions[:-1]) == [TURN_TOKENS] * (TURNS_PER_WINDOW - 1)


def test_logit_positions_are_the_causal_shift_of_the_labels():
    """``logits[:, p]`` predicts ``input_ids[:, p + 1]``."""
    labels = supervised_label_positions()
    logits = supervised_logit_positions()
    assert np.array_equal(logits, labels - 1)
    assert logits[0] >= 0
    assert logits[-1] < WINDOW_TOKENS - 1


def test_masked_loss_uses_the_shift_not_the_raw_position():
    """A wrong (unshifted) mask must give a different loss than the right one."""
    torch.manual_seed(0)
    vocab = 70
    seq = 24
    ids = torch.randint(6, 69, (1, seq))
    mask = torch.zeros(1, seq, dtype=torch.long)
    mask[:, 9] = 1
    mask[:, 18] = 1

    logits = torch.randn(1, seq, vocab)

    right, n_right = masked_red_act_loss(logits, ids, mask)
    assert n_right == 2

    # The unshifted variant supervises the wrong labels: the mask is applied
    # to the *raw* positions, so logits[p] is trained against labels[p]
    # instead of labels[p + 1].
    raw_logits = logits[:, [9, 18], :]
    raw_labels = ids[:, [9, 18]]
    raw_mask = torch.ones(1, 2, dtype=torch.long)
    wrong, n_wrong = masked_red_act_loss(
        raw_logits, raw_labels, raw_mask, restricted=True
    )
    assert n_wrong == 2
    assert float(right) != pytest.approx(float(wrong), rel=1e-6)

    # Manual check of the shifted loss.
    import torch.nn.functional as F

    manual = 0.5 * (
        float(F.cross_entropy(logits[0, 8], ids[0, 9]))
        + float(F.cross_entropy(logits[0, 17], ids[0, 18]))
    )
    assert float(right) == pytest.approx(manual, rel=1e-4)


def test_masked_loss_matches_the_restricted_logit_path():
    """The restricted-logit fast path equals the full-sequence causal shift."""
    torch.manual_seed(1)
    vocab = 70
    seq = 24
    ids = torch.randint(6, 69, (2, seq))
    mask = torch.zeros(2, seq, dtype=torch.long)
    mask[:, 9] = 1
    mask[:, 18] = 1

    logits = torch.randn(2, seq, vocab)
    full_loss, full_n = masked_red_act_loss(logits, ids, mask)

    # Restrict to the two supervised logit positions (8 and 17).
    restricted_logits = logits[:, [8, 17], :]
    restricted_labels = ids[:, 1:][:, [8, 17]]
    restricted_mask = mask[:, 1:][:, [8, 17]]
    fast_loss, fast_n = masked_red_act_loss(
        restricted_logits, restricted_labels, restricted_mask, restricted=True
    )
    assert fast_n == full_n == 4
    assert float(fast_loss) == pytest.approx(float(full_loss), rel=1e-5)


def test_real_dataset_rows_align_with_the_canonical_mask():
    """The real JSONL rows match the canonical layout and use RED_ACT labels."""
    path = DATA_DIR / "val_gemma.jsonl"
    if not path.exists():
        pytest.skip("val_gemma.jsonl not available")
    canon = canonical_loss_mask()
    with path.open(encoding="utf-8") as handle:
        for i, line in enumerate(handle):
            row = json.loads(line)
            mask = np.asarray(row["loss_mask"], dtype=np.uint8)
            assert np.array_equal(mask, canon), f"row {i}: loss_mask mismatch"
            ids = row["token_ids"]
            for p in supervised_label_positions():
                assert ids[p] < 21, f"row {i}: supervised token {ids[p]} is not a move"
            if i >= 3:
                break


def test_to_gemma_ids_maps_the_dataset_vocabulary():
    tokens = np.arange(63, dtype=np.uint8)
    gemma = to_gemma_ids(tokens)
    assert gemma[0] == 6
    assert gemma[20] == 26
    assert gemma[62] == 68
    assert gemma.max() <= 68


# --------------------------------------------------------------------------
# 2. stratified sampling
# --------------------------------------------------------------------------
def test_stratified_indices_spread_over_every_cell():
    from ai_training.gemma3_qlora.dataset import stratified_indices

    cells = np.array([c % NUM_CELLS for c in range(NUM_CELLS * 50)], dtype=np.uint16)
    picked = stratified_indices(cells, NUM_CELLS * 10, seed=7)
    assert picked.size == NUM_CELLS * 10
    counts = np.bincount(cells[picked], minlength=NUM_CELLS)
    assert counts.min() == counts.max() == 10
    assert len(set(picked.tolist())) == picked.size  # no duplicates


def test_stratified_indices_are_deterministic():
    from ai_training.gemma3_qlora.dataset import stratified_indices

    cells = np.array([c % NUM_CELLS for c in range(NUM_CELLS * 20)], dtype=np.uint16)
    a = stratified_indices(cells, 400, seed=3)
    b = stratified_indices(cells, 400, seed=3)
    assert np.array_equal(a, b)


# --------------------------------------------------------------------------
# 2b. offline metric alignment (CPU, no model needed)
# --------------------------------------------------------------------------
class _FakeOut:
    def __init__(self, logits):
        self.logits = logits


class _NextTokenOracle:
    """Puts all the probability mass on ``input_ids[:, p + 1]``."""

    def eval(self):
        return self

    def __call__(self, input_ids=None, attention_mask=None, logits_to_keep=None, **kw):
        batch, length = input_ids.shape
        keep = (
            logits_to_keep
            if logits_to_keep is not None
            else torch.arange(length, device=input_ids.device)
        )
        logits = torch.zeros(batch, len(keep), 70, dtype=torch.float32)
        logits.scatter_(2, input_ids[:, keep + 1].unsqueeze(-1), 30.0)
        return _FakeOut(logits)


def test_offline_metrics_align_with_the_hand_built_ground_truth():
    """The offline evaluator recovers the truth from a perfect predictor.

    A hand-built window is used: every turn is ``RS_LOW`` and every other
    supervised label is a stamina-gated move. The oracle must score CE 0 and
    top-1 1.0, the before-mask illegal count must equal the number of gated
    labels, and the legal mask must drive it to 0.
    """
    from ai_training.eval_gemma3 import offline_metrics
    from ai_training.gemma3_qlora.dataset import StratifiedSplit
    from ai_training.mini_transformer.masking import GATED_ACTION_IDS
    from boxing_sim.vocab import STAM_ID

    rs_low = STAM_ID["RS_LOW"]
    gated = set(GATED_ACTION_IDS)

    tokens = np.zeros((1, WINDOW_TOKENS), dtype=np.uint8)
    for turn in range(TURNS_PER_WINDOW):
        tokens[0, HEADER_TOKENS + turn * TURN_TOKENS + 3] = rs_low

    labels = supervised_label_positions()
    expected_gated = 0
    for i, pos in enumerate(labels):
        move = 4 if i % 2 == 0 else 0  # 4 = M_DASH (gated), 0 = M_IN (legal)
        tokens[0, pos] = move
        if move in gated:
            expected_gated += 1

    split = StratifiedSplit(
        tokens,
        np.zeros((1,), dtype=np.uint8),
        np.zeros((1,), dtype=np.uint8),
        np.zeros((1,), dtype=np.uint16),
    )
    out = offline_metrics(_NextTokenOracle(), split, torch.device("cpu"), batch_size=1)

    assert out["supervised_tokens"] == TURNS_PER_WINDOW
    assert out["cross_entropy"] == pytest.approx(0.0, abs=1e-3)
    assert out["top1_accuracy"] == 1.0
    assert out["top3_accuracy"] == 1.0
    # The RS_LOW token lives in Gemma id space (offset by 6).
    assert out["rs_low_positions"] == TURNS_PER_WINDOW
    assert out["illegal_gated_count_before_mask"] == expected_gated
    assert out["illegal_gated_count_after_mask"] == 0
    # The per-style breakdown must account for every supervised token.
    assert sum(b["tokens"] for b in out["by_style"].values()) == TURNS_PER_WINDOW


# --------------------------------------------------------------------------
# 3. closed-loop policy contract (CPU, no model needed for the shape checks)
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


def test_policy_signature_cannot_receive_blue_action():
    """The entry point only accepts an Observation."""
    sig = inspect.signature(Gemma3RedPolicy.observe_decision)
    assert list(sig.parameters) == ["self", "obs"]
    fields = set(Observation.__dataclass_fields__)
    assert not any("blue_action" in name or name == "blue_act" for name in fields)
    assert "blue_recent" in fields


def test_policy_rejects_an_unknown_style():
    with pytest.raises(ValueError):
        Gemma3RedPolicy(None, "STYLE_NOPE", device="cpu")


def test_policy_never_sees_the_current_turns_blue_action():
    """The committed chunk only gains BLUE_ACT *after* the turn resolves."""
    policy = Gemma3RedPolicy(None, "STYLE_ADAPTIVE", device="cpu", seed=1)
    obs = _fake_obs(turn=0)
    policy._pending_turn = policy._obs_tokens(obs)
    context = policy._context_ids()
    assert len(context) == HEADER_TOKENS + KNOWN_TURN_TOKENS
    assert context[-KNOWN_TURN_TOKENS:] == policy._obs_tokens(obs)
    # The current turn's BLUE_ACT slot is not there yet.
    assert SYMBOL_TO_ID["N_IDL"] not in context[-KNOWN_TURN_TOKENS:]


def test_policy_window_evicts_whole_9_token_chunks():
    """The buffer holds whole turns and never exceeds the window budget."""
    policy = Gemma3RedPolicy(None, "STYLE_COUNTER", device="cpu", seed=2)
    for turn in range(120):
        policy._pending_turn = policy._obs_tokens(_fake_obs(turn=turn))
        policy.commit("A_JAB", "D_BLK_HI")

    assert len(policy._buffer) == policy.max_turns
    for chunk in policy._buffer:
        assert len(chunk) == TURN_TOKENS
    assert policy._buffer[-1][-2:] == [
        SYMBOL_TO_ID["A_JAB"],
        SYMBOL_TO_ID["D_BLK_HI"],
    ]
    assert policy.window_length() <= policy.window_tokens


def _one_layer_cache(seq: int = 20, heads: int = 1, dim: int = 4):
    """A ``DynamicCache`` with exactly one populated layer.

    ``transformers`` 5.x creates the layers lazily, so a bare
    ``DynamicCache()`` has no layers until the first forward pass. Building
    the cache from ``ddp_cache_data`` gives a populated layer directly.
    """
    from transformers import DynamicCache

    keys = torch.arange(
        2 * heads * seq * dim, dtype=torch.float32
    ).reshape(2, heads, seq, dim)
    values = torch.zeros(2, heads, seq, dim)
    cache = DynamicCache(ddp_cache_data=[(keys, values)])
    return cache, cache.layers[0]


def test_cache_eviction_keeps_the_length_a_multiple_of_the_chunk_size():
    """Every cached layer is trimmed by the same number of tokens."""
    cache, layer = _one_layer_cache()
    assert layer.keys.shape[-2] == 20
    original = layer.keys.clone()

    trim_cache_head(cache, offset=2, count=9)
    assert layer.keys.shape[-2] == 11
    assert layer.values.shape[-2] == 11
    # The retained prefix (the 2 header tokens) is untouched.
    assert torch.equal(layer.keys[:, :, :2, :], original[:, :, :2, :])
    # The tail after the evicted chunk is preserved too.
    assert torch.equal(layer.keys[:, :, 2:, :], original[:, :, 11:, :])


def test_trim_cache_head_is_a_no_op_for_zero():
    cache, layer = _one_layer_cache()
    trim_cache_head(cache, offset=2, count=0)
    assert layer.keys.shape[-2] == 20


def test_policy_legal_masking_uses_the_stamina_gate():
    """The 21-move mask excludes the three stamina-gated moves below 30."""
    low = legal_action_ids(LOW_STAMINA_GATE - 1.0)
    assert len(low) == 21 - len(STAMINA_GATED) == 18
    for name in STAMINA_GATED:
        assert SYMBOL_TO_ID[name] not in low
    high = legal_action_ids(LOW_STAMINA_GATE)
    assert len(high) == 21


def test_policy_sampler_respects_the_legal_mask_and_the_seed():
    """The sampler only returns allowed ids and is reproducible per seed."""
    from ai_training.gemma3_qlora.adapter import boxing_to_gemma
    from ai_training.mini_transformer.masking import ALL_ACTION_IDS

    torch.manual_seed(0)
    logits = torch.randn(69)

    def sampler(seed=11, temperature=0.3):
        policy = Gemma3RedPolicy(None, "STYLE_ADAPTIVE", device="cpu", seed=seed)
        policy.temperature = temperature
        return policy

    allowed = tuple(ALL_ACTION_IDS)
    picks = {sampler()._sample(logits, allowed) for _ in range(50)}
    assert picks <= set(allowed)

    # The stamina mask must never let a gated move through.
    legal = tuple(a for a in ALL_ACTION_IDS if a not in GATED_ACTION_IDS)
    picks = {sampler()._sample(logits, legal) for _ in range(200)}
    assert not (picks & set(GATED_ACTION_IDS))

    # Same seed -> the same action sequence; different seed -> a different one.
    a = sampler(seed=42)
    b = sampler(seed=42)
    c = sampler(seed=43)
    seq_a = [a._sample(logits, allowed) for _ in range(50)]
    assert seq_a == [b._sample(logits, allowed) for _ in range(50)]
    assert seq_a != [c._sample(logits, allowed) for _ in range(50)]

    # The action with the peak logit dominates the samples.
    sharp = torch.full((69,), -30.0)
    sharp[boxing_to_gemma(7)] = 30.0
    policy = sampler(seed=5)
    hits = sum(1 for _ in range(500) if policy._sample(sharp, allowed) == 7)
    assert hits / 500 > 0.95


# --------------------------------------------------------------------------
# 3b. the closed-loop metrics actually respond to the policy (CPU)
# --------------------------------------------------------------------------
class _StubPolicy:
    """A minimal policy that records what it proposed.

    ``pick`` decides the action from the observation and the last resolved
    Blue action.
    """

    def __init__(self, model, style, device="cpu", temperature=0.3, seed=None, **kw):
        self.style = style
        self.last_blue = None

    def reset(self):
        self.last_blue = None

    def new_round(self):
        self.last_blue = None

    def observe_decision(self, obs):
        raise NotImplementedError

    def commit(self, action_symbol, blue_symbol):
        self.last_blue = blue_symbol


class _CounterStub(_StubPolicy):
    """Picks a legal counter to Blue's previous action when one exists."""

    def observe_decision(self, obs):
        from boxing_sim.actions import CLEAN_BEATS, legal_actions

        allowed = set(legal_actions(obs.stam_red))
        choice = None
        if self.last_blue:
            for answer in sorted(CLEAN_BEATS.get(self.last_blue, set())):
                if answer in allowed:
                    choice = answer
                    break
        if choice is None:
            choice = sorted(allowed)[0]
        return SYMBOL_TO_ID[choice], None


class _IllegalStub(_StubPolicy):
    """Always proposes a stamina-gated move."""

    def observe_decision(self, obs):
        gated = sorted(STAMINA_GATED)
        return SYMBOL_TO_ID[gated[0]], None


class _LegalStub(_StubPolicy):
    """Always proposes a legal move."""

    def observe_decision(self, obs):
        from boxing_sim.actions import legal_actions

        allowed = sorted(set(legal_actions(obs.stam_red)))
        return SYMBOL_TO_ID[allowed[0]], None


def _run_closed_loop_with(stub_cls, bouts=4):
    import ai_training.eval_gemma3 as ev

    original = ev.Gemma3RedPolicy
    ev.Gemma3RedPolicy = stub_cls
    try:
        return ev.run_closed_loop(
            None, torch.device("cpu"), bouts=bouts, temperature=0.3, seed=20240
        )
    finally:
        ev.Gemma3RedPolicy = original


def test_closed_loop_counter_accuracy_metric_responds_to_the_policy():
    """A countering policy must score a non-zero adaptive counter accuracy."""
    out = _run_closed_loop_with(_CounterStub)
    assert out["bouts"] == 4
    assert out["adaptive_turns_20_41"] > 0, "no late-turn records captured"
    assert out["adaptive_counter_accuracy_turns_20_41"] > 0.0, \
        "the counter-accuracy metric never fired"


def test_closed_loop_illegal_move_metric_responds_to_the_policy():
    """The proposed-illegal counter must fire for an illegal policy only.

    The simulator rewrites an illegal stamina-gated move to ``N_IDL``
    before it is recorded, so ``illegal_gated_committed`` is structurally 0.
    The policy's *proposed* action is the only observable violation.
    """
    illegal = _run_closed_loop_with(_IllegalStub)
    assert illegal["rs_low_decisions"] > 0
    assert illegal["illegal_gated_proposed"] > 0, \
        "the proposed-illegal counter never fired"
    assert illegal["illegal_gated_committed"] == 0, \
        "the simulator should have sanitised every illegal move"

    legal = _run_closed_loop_with(_LegalStub)
    assert legal["rs_low_decisions"] > 0
    assert legal["illegal_gated_proposed"] == 0, \
        "a legal-only policy was counted as proposing illegal moves"


# --------------------------------------------------------------------------
# 4. adapter round-trip (GPU + a trained adapter)
# --------------------------------------------------------------------------
@needs_cuda
@needs_adapter
def test_saved_adapter_loads_and_preserves_non_target_embeddings():
    """The saved adapter loads cleanly and leaves non-target text rows at 0.0 drift."""
    from ai_training.gemma3_qlora.adapter import load_adapter

    model = load_adapter(BEST_ADAPTER, device="cuda:0")
    base = model.base_model.model
    embed = base.model.embed_tokens
    adapter = embed.token_adapter

    control = [1437, 3, 979, 130075, 98296]  # "the", "boxer", "round", "punch", "boxing"
    for cid in control:
        assert cid not in set(GEMMA_UNUSED_TOKEN_IDS)

    merged = adapter.get_merged_weights(list(adapter.active_adapters))
    idx = torch.tensor(control, device=merged.device, dtype=torch.long)
    rows = merged.index_select(0, idx).detach().float().clone()

    # The base (unmodified) rows for the same tokens.
    base_weight = adapter.base_layer.weight
    base_rows = base_weight.index_select(0, idx).detach().float().clone()

    drift = (rows - base_rows).norm(dim=1)
    assert torch.all(drift == 0.0), f"non-target embeddings drifted: {drift}"

    # The trainable rows must be present and finite.
    target_idx = torch.tensor(list(GEMMA_UNUSED_TOKEN_IDS), device=merged.device)
    target_rows = merged.index_select(0, target_idx).detach().float()
    assert torch.isfinite(target_rows).all()
    assert target_rows.shape[0] == 63

    del model
    torch.cuda.empty_cache()


def test_init_from_resets_step_and_starts_nonzero_lr(monkeypatch, tmp_path):
    """--init-from loads adapter weights with start_step=0 and a fresh non-zero LR."""
    import sys
    from types import SimpleNamespace
    from ai_training.gemma3_qlora import train_gemma3 as tg
    from ai_training.gemma3_qlora.config import ModelConfig, TrainConfig

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_gemma3",
            "--full-epoch",
            "--init-from",
            str(tmp_path),
            "--lr",
            "1.2e-4",
            "--warmup-ratio",
            "0.03",
        ],
    )
    args = tg.parse_args()
    assert args.full_epoch is True
    assert args.init_from == str(tmp_path)
    assert args.lr == pytest.approx(1.2e-4)
    assert args.warmup_ratio == pytest.approx(0.03)
    assert args.max_steps is None

    loaded = {}

    class _FakeModel:
        def train(self):
            loaded["train_called"] = True

    monkeypatch.setattr(tg, "build_base_model", lambda cfg, attn_implementation="eager": "BASE")
    import peft

    def _fake_from_pretrained(base, path, is_trainable=False):
        loaded["base"] = base
        loaded["path"] = path
        loaded["is_trainable"] = is_trainable
        return _FakeModel()

    monkeypatch.setattr(peft.PeftModel, "from_pretrained", staticmethod(_fake_from_pretrained))

    model_cfg = ModelConfig()
    train_cfg = TrainConfig(
        full_epoch=True,
        max_steps=11271,
        learning_rate=1.2e-4,
        warmup_ratio=0.03,
    )
    model, start_step, best_metric, resumed_state = tg.load_model_for_training(
        model_cfg, train_cfg, init_from=str(tmp_path)
    )
    assert loaded["base"] == "BASE"
    assert loaded["path"] == str(tmp_path)
    assert loaded["is_trainable"] is True
    assert loaded["train_called"] is True
    assert start_step == 0
    assert best_metric == float("inf")
    assert resumed_state == {}

    warmup_steps = max(1, int(train_cfg.max_steps * train_cfg.warmup_ratio))
    first_lr = tg.cosine_lr(
        start_step, train_cfg.max_steps, warmup_steps,
        train_cfg.learning_rate, train_cfg.min_lr_ratio,
    )
    assert first_lr > 0.0
    assert first_lr < train_cfg.learning_rate


@needs_cuda
@needs_adapter
def test_adapter_preserves_the_tied_lm_head():
    """Gemma 3 ties ``lm_head`` to ``embed_tokens``; the adapter keeps them tied."""
    from ai_training.gemma3_qlora.adapter import load_adapter

    model = load_adapter(BEST_ADAPTER, device="cuda:0")
    base = model.base_model.model
    assert base.config.tie_word_embeddings is True
    embed = base.model.embed_tokens
    lm_head = base.lm_head
    assert hasattr(embed, "token_adapter")
    assert hasattr(lm_head, "token_adapter")
    # The lm_head adapter is *tied* to the embedding adapter, so the same
    # delta drives both sides of the tied weight.
    assert lm_head.token_adapter.tied_adapter is not None
    assert lm_head.token_adapter.tied_adapter is embed.token_adapter
    del model
    torch.cuda.empty_cache()


@needs_cuda
@needs_adapter
def test_saved_adapter_is_compact():
    """Only a small PEFT adapter is on disk - never a merged 2 GB checkpoint."""
    total = sum(p.stat().st_size for p in BEST_ADAPTER.rglob("*") if p.is_file())
    assert total < 400 * 1024**2, f"adapter is {total / 1024**2:.0f} MB - too large"
    names = {p.name for p in BEST_ADAPTER.iterdir() if p.is_file()}
    assert "adapter_config.json" in names
    assert not any(name.endswith(".safetensors") and "model" == name.split(".")[0]
                   for name in names)


@needs_adapter
def test_saved_adapter_payload_is_complete_and_compact():
    """The saved payload holds every LoRA target and the 63-row token delta.

    This is a *file-level* check (no GPU needed): the adapter must contain
    A and B tensors for all seven target projections on every layer, the
    trainable-token delta, and **no** full 262 144-row embedding.
    """
    import re

    from safetensors import safe_open

    config = json.loads(
        (BEST_ADAPTER / "adapter_config.json").read_text(encoding="utf-8")
    )
    assert config["peft_type"] == "LORA"
    assert config["r"] == 16
    assert config["lora_alpha"] == 32
    assert config["lora_dropout"] == 0.05
    assert sorted(config["target_modules"]) == [
        "down_proj", "gate_proj", "k_proj", "o_proj", "q_proj", "up_proj", "v_proj",
    ]
    # The 63 boxing tokens are trained through ``trainable_token_indices``,
    # not through a full ``modules_to_save`` embedding copy.
    assert not config.get("modules_to_save")
    indices = config["trainable_token_indices"]
    (module_name, ids), = indices.items()
    assert module_name == "model.embed_tokens"
    assert len(ids) == 63
    assert sorted(ids) == list(GEMMA_UNUSED_TOKEN_IDS)

    path = BEST_ADAPTER / "adapter_model.safetensors"
    with safe_open(path, framework="pt") as f:
        keys = list(f.keys())
        shapes = {k: tuple(f.get_slice(k).get_shape()) for k in keys}
        delta_keys = [k for k in keys if "trainable_tokens_delta" in k]

    # A and B for every target module on every layer.
    pattern = re.compile(r"layers\.(\d+)\.(?:self_attn|mlp)\.(\w+)\.lora_([AB])")
    modules = set()
    layers = set()
    for key in keys:
        m = pattern.search(key)
        if m:
            layers.add(int(m.group(1)))
            modules.add(m.group(2))
    assert modules == {
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    }
    assert len(layers) == 26, f"only {len(layers)} layers carry LoRA weights"

    # The trainable-token delta is present and has the expected shape.
    assert len(delta_keys) == 1
    assert shapes[delta_keys[0]] == (63, 1152)

    # No full embedding matrix is stored (that would be ~2 GB).
    huge = {k: s for k, s in shapes.items() if len(s) >= 2 and s[0] > 20_000}
    assert not huge, f"adapter stores a full embedding: {huge}"


@needs_cuda
@needs_adapter
def test_batched_policy_group_matches_the_single_policy():
    """The batched group must reproduce the single policy's decisions.

    A live policy issues 7-token and 2-token forwards, which leaves the GPU
    kernel-launch-bound. The batched group runs several members through one
    forward instead. The decisions must be the same (up to the 4-bit
    matmul's own nondeterminism), and the cache/window bookkeeping must
    match exactly.
    """
    from ai_training.gemma3_qlora.adapter import (
        BatchedGemma3RedPolicies,
        Gemma3RedPolicy,
        load_adapter,
    )

    model = load_adapter(BEST_ADAPTER, device="cuda:0")
    styles = ["STYLE_ADAPTIVE", "STYLE_COUNTER", "STYLE_SWARMER", "STYLE_OUTBOXER"]
    seeds = [101, 202, 303, 404]

    singles = [
        Gemma3RedPolicy(model, styles[i], device="cuda:0", temperature=0.3, seed=seeds[i])
        for i in range(len(styles))
    ]
    reference = []
    for turn in range(10):
        picks = [p.observe_decision(_fake_obs(turn=turn, stam=60.0))[0] for p in singles]
        reference.append(picks)
        for p in singles:
            p.commit("A_JAB", "D_BLK_HI")

    group = BatchedGemma3RedPolicies(
        model, styles, device="cuda:0", temperature=0.3, seeds=seeds
    )
    observed = []
    for turn in range(10):
        obs = [_fake_obs(turn=turn, stam=60.0) for _ in styles]
        observed.append([a for a, _ in group.observe_decision(obs)])
        group.commit(["A_JAB"] * len(styles), ["D_BLK_HI"] * len(styles))

    # The cache and the logical window must match the single policy.
    assert group.cache_length() == singles[0].cache_length()
    assert group.window_length() == singles[0].window_length()

    # The decisions must agree. The 4-bit matmul reorders its reduction when
    # batched, so a near-tie in the sampled distribution can flip one
    # action; anything beyond a couple of flips would be a real bug.
    differing = sum(
        1
        for r, o in zip(reference, observed)
        for a, b in zip(r, o)
        if a != b
    )
    assert differing <= 2, f"{differing} decisions differ - the batching is not equivalent"

    del model
    torch.cuda.empty_cache()


@needs_cuda
@needs_adapter
def test_batched_policy_group_evicts_in_whole_turn_chunks():
    """The shared batched cache is trimmed by whole 9-token turn chunks."""
    from ai_training.gemma3_qlora.adapter import (
        BatchedGemma3RedPolicies,
        load_adapter,
    )

    model = load_adapter(BEST_ADAPTER, device="cuda:0")
    styles = ["STYLE_ADAPTIVE", "STYLE_COUNTER"]
    group = BatchedGemma3RedPolicies(
        model, styles, device="cuda:0", temperature=0.3, seeds=[1, 2]
    )

    turns = group.members[0].max_turns + 6
    for turn in range(turns):
        obs = [_fake_obs(turn=turn) for _ in styles]
        group.observe_decision(obs)
        group.commit(["A_JAB"] * len(styles), ["D_BLK_HI"] * len(styles))

    # The header is 2 tokens, so the cache is always 2 + 9 * n_turns.
    assert (group.cache_length() - HEADER_TOKENS) % TURN_TOKENS == 0
    assert group.cache_length() == HEADER_TOKENS + TURN_TOKENS * group.members[0].max_turns
    assert group.cache_length() <= group.window_tokens
    # Every layer must be trimmed identically.
    lengths = {layer.keys.shape[-2] for layer in group._cache.layers}
    assert lengths == {group.cache_length()}

    del model
    torch.cuda.empty_cache()


# --------------------------------------------------------------------------
# 5. incremental decoding matches a fresh forward (GPU)
# --------------------------------------------------------------------------
@needs_cuda
@needs_adapter
def test_policy_cache_eviction_stays_aligned_to_9_token_chunks():
    """The live policy's KV cache is trimmed in whole 9-token turn chunks.

    The header is 2 tokens, so the cache length is always
    ``2 + 9 * n_turns`` - evicting a chunk keeps that alignment, which is
    what makes the incremental decode equivalent to a fresh forward.
    """
    from ai_training.gemma3_qlora.adapter import load_adapter

    model = load_adapter(BEST_ADAPTER, device="cuda:0")
    policy = Gemma3RedPolicy(model, "STYLE_ADAPTIVE", device="cuda:0", seed=5)

    turns = policy.max_turns + 6
    for turn in range(turns):
        # The real loop: decide first (which feeds the 7 known observation
        # tokens into the cache), then commit the resolved turn.
        policy.observe_decision(_fake_obs(turn=turn))
        policy.commit("A_JAB", "D_BLK_HI")

    # The cache holds the header plus whole turn chunks.
    assert policy.cache_length() == HEADER_TOKENS + TURN_TOKENS * policy.max_turns
    assert (policy.cache_length() - HEADER_TOKENS) % TURN_TOKENS == 0

    # Every layer was trimmed by the same amount, so they stay in sync.
    lengths = {layer.keys.shape[-2] for layer in policy._cache.layers}
    assert lengths == {policy.cache_length()}

    # The policy's logical window and the physical cache agree.
    assert policy.window_length() == policy.cache_length()

    # The cache never exceeds the training window size.
    assert policy.cache_length() <= policy.window_tokens

    del model
    torch.cuda.empty_cache()


@needs_cuda
def test_incremental_decode_matches_a_fresh_forward():
    """A trimmed KV cache + absolute position ids reproduce a fresh forward.

    Gemma 3 uses RoPE (relative), so keeping the positions *monotonic* across
    an eviction keeps the query aligned with the retained keys. Restarting
    the positions at the shortened cache length would misalign them.
    """
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig, DynamicCache

    from ai_training.gemma3_qlora.config import MODEL_PATH

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, quantization_config=bnb, device_map={"": 0},
        dtype=torch.bfloat16, attn_implementation="eager",
    )
    model.eval()
    model.config.use_cache = True

    device = torch.device("cuda:0")
    torch.manual_seed(3)
    seq = torch.randint(6, 69, (1, WINDOW_TOKENS), device=device)

    cache = DynamicCache(config=model.config)
    with torch.no_grad():
        model(input_ids=seq[:, : WINDOW_TOKENS - 9], use_cache=True, past_key_values=cache)
        trim_cache_head(cache, offset=HEADER_TOKENS, count=9)
        inc = model(
            input_ids=seq[:, WINDOW_TOKENS - 9:],
            use_cache=True,
            past_key_values=cache,
            position_ids=torch.arange(
                WINDOW_TOKENS - 9, WINDOW_TOKENS, device=device
            ).unsqueeze(0),
        ).logits[0, -1].float()
        ref = model(
            input_ids=seq[:, HEADER_TOKENS + 9:], use_cache=False
        ).logits[0, -1].float()

    cos = float(torch.nn.functional.cosine_similarity(inc, ref, dim=0))
    assert cos > 0.99, f"incremental decode diverged from a fresh forward (cos={cos})"

    del model
    torch.cuda.empty_cache()

