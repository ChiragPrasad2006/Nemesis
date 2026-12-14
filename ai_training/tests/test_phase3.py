"""Phase 3 tests: merge parity, GGUF token map, KV eviction, gating, server.

Run with::

    D:\\MLops\\.venv\\Scripts\\python.exe -m pytest ai_training/tests -q

Every GPU/GGUF test is skipped when its artefact is absent, so the suite stays
green on a machine that has not run Phase 3 yet.
"""
from __future__ import annotations

import json
import socket
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai_training.gemma3_qlora.config import (  # noqa: E402
    GEMMA_RED_ACT_TOKEN_IDS,
    GEMMA_UNUSED_TOKEN_IDS,
)
from ai_training.inference import protocol  # noqa: E402
from ai_training.inference.engine import (  # noqa: E402
    GATED_ACTION_IDS,
    Gemma3GGUFEngine,
    available_models,
    resolve_model_path,
)
from ai_training.paths import DATA_DIR, RESULTS_DIR, ensure_boxing_sim_on_path, models_root  # noqa: E402

ensure_boxing_sim_on_path()

from boxing_sim.actions import STAMINA_GATED  # noqa: E402
from boxing_sim.vocab import (  # noqa: E402
    HEADER_TOKENS,
    ID_TO_SYMBOL,
    MOVE_ID,
    SYMBOL_TO_ID,
    TURN_TOKENS,
    WINDOW_TOKENS,
)

PARITY_JSON = RESULTS_DIR / "phase3_merge_parity.json"
GGUF_BUILD_JSON = RESULTS_DIR / "phase3_gguf_build.json"
MERGED_DIR = models_root() / "gemma3_1b_merged_bf16"

needs_gguf = pytest.mark.skipif(
    not available_models(), reason="no quantised GGUF in the export dir"
)


def _engine(**kwargs) -> Gemma3GGUFEngine:
    return Gemma3GGUFEngine(model_path="Q4_K_M", **kwargs)


@pytest.fixture(scope="module")
def engine():
    if not available_models():
        pytest.skip("no quantised GGUF in the export dir")
    eng = _engine(seed=3)
    yield eng
    eng.close()


# ---------------------------------------------------------------- Part A gate
def test_merge_parity_report_passed():
    """The Part A gate: 63/63 rows changed, controls exact, top-1 >= 99.5%."""
    if not PARITY_JSON.exists():
        pytest.skip("merge parity gate has not run")
    report = json.loads(PARITY_JSON.read_text(encoding="utf-8"))
    assert report["unused_rows_changed"] == report["unused_rows_total"] == 63
    assert report["unused_row_min_l2"] > 0.0
    assert report["control_tokens_unchanged"] is True
    assert set(report["control_token_l2"]) == {"the", "boxer", "round", "punch", "boxing"}
    assert all(value == 0.0 for value in report["control_token_l2"].values())
    assert report["top1_agreement"] >= 0.995
    assert report["tied_embed_lm_head_after_reload"] is True
    assert report["passed"] is True


def test_merged_checkpoint_is_tied_and_complete():
    """The merged BF16 checkpoint exists with tied embeddings and no wrapper keys."""
    if not MERGED_DIR.exists():
        pytest.skip("merged BF16 checkpoint has not been built")
    payload = json.loads((MERGED_DIR / "config.json").read_text(encoding="utf-8"))
    assert payload["vocab_size"] == 262144
    assert payload.get("tie_word_embeddings") in (True, None)
    names = json.loads((MERGED_DIR / "model.safetensors.index.json").read_text()
                       if (MERGED_DIR / "model.safetensors.index.json").exists() else "{}")
    if names:
        keys = list(names.get("weight_map", {}))
        assert not [k for k in keys if "lora" in k or "trainable_tokens" in k]


# ------------------------------------------------------------------ Part B map
def test_gguf_token_map_matches_vocab_map():
    """``<unused0..62>`` are single GGUF tokens with the HF ids 6..68."""
    if not available_models():
        pytest.skip("no quantised GGUF in the export dir")
    vocab_map = json.loads((DATA_DIR / "vocab_map.json").read_text(encoding="utf-8"))
    expected = {int(k): v for k, v in vocab_map["id_to_gemma"].items()}
    for quant, path in available_models().items():
        eng = Gemma3GGUFEngine(path, verify_token_map=False)
        try:
            for boxing_id in range(63):
                assert eng._token_ids[boxing_id] == GEMMA_UNUSED_TOKEN_IDS[boxing_id], quant
                assert expected[boxing_id] == f"<unused{boxing_id}>"
            assert [eng._token_ids[i] for i in range(21)] == list(GEMMA_RED_ACT_TOKEN_IDS)
        finally:
            eng.close()
    if GGUF_BUILD_JSON.exists():
        report = json.loads(GGUF_BUILD_JSON.read_text(encoding="utf-8"))
        for quant, block in report["verified"].items():
            assert block["tokens_checked"] == 63
            assert block["matches_vocab_map"] is True, quant
            assert block["mismatches"] == []


# ------------------------------------------------------------------- Part C KV
@needs_gguf
def test_engine_starts_with_the_2_token_header(engine):
    """``reset`` clears the cache and primes ``[CTRL_ROUND_START][STYLE_X]``."""
    result = engine.reset("STYLE_COUNTER")
    assert result["ok"] is True
    assert engine.cache_length() == HEADER_TOKENS == 2
    assert engine.window_length() == HEADER_TOKENS
    health = engine.health()
    assert health["style"] == "STYLE_COUNTER"
    assert health["quantization"] in ("Q4_K_M", "Q8_0")
    assert isinstance(health["gpu_offload_supported"], bool)


@needs_gguf
def test_first_turn_feeds_7_tokens_then_9(engine):
    """The first delta is 7 tokens; every later tick is exactly 9."""
    engine.reset("STYLE_ADAPTIVE")
    obs = ["D_MID", "R_CENTER", "ANG_ALIGNED", "RS_HIGH", "ST_NEUTRAL", "HP_EVEN", "CLK_EARLY"]
    first = engine.step(prev_blue_act=None, obs=obs)
    assert first.ctx_len == HEADER_TOKENS + 7
    with pytest.raises(ValueError, match="prev_blue_act"):
        engine.step(prev_blue_act=None, obs=obs)
    second = engine.step(prev_blue_act=first.action, obs=obs)
    assert second.ctx_len == HEADER_TOKENS + 7 + 9


@needs_gguf
def test_header_preserving_9_token_chunk_eviction(engine):
    """Over 120 turns the stride never drifts and the header stays at 0..1."""
    engine.reset("STYLE_ADAPTIVE")
    max_turns = engine.max_turns
    assert max_turns == (WINDOW_TOKENS - HEADER_TOKENS - 7) // TURN_TOKENS == 41
    previous_blue = "N_IDL"
    evictions = 0
    for turn in range(120):
        obs = [
            "D_MID", "R_CENTER", "ANG_ALIGNED",
            ("RS_HIGH", "RS_MID", "RS_LOW")[turn % 3],
            "ST_NEUTRAL", "HP_EVEN", ("CLK_EARLY", "CLK_MID", "CLK_LATE")[turn % 3],
        ]
        result = engine.step(prev_blue_act=previous_blue, obs=obs)
        previous_blue = result.action
        turns_done = turn + 1
        # Whole 9-token chunks only: the cache is 2 + 9*k + (0 or 7) tokens.
        remainder = (result.ctx_len - HEADER_TOKENS) % TURN_TOKENS
        assert remainder in (0, 7), (turn, result.ctx_len)
        assert result.ctx_len <= WINDOW_TOKENS
        assert result.ctx_len >= HEADER_TOKENS + 9 * min(turns_done - 1, max_turns)
        evictions = engine.health()["evictions"]
        assert engine.health()["ctx_len"] == result.ctx_len
    assert evictions >= 2, evictions
    # The KV memory ends exactly on the last decoded token: no drift.
    _, pos_max = engine.sequence_positions()
    assert pos_max == engine.cache_length() - 1


@needs_gguf
def test_policy_contract_matches_adapter_token_order(engine):
    """``observe_decision`` + ``commit`` keeps the adapter.py token order."""
    from boxing_sim.policies.observation import Observation

    engine.reset("STYLE_ADAPTIVE")
    observation = Observation(
        turn=0, round_no=1, ticks_left_in_round=200, dist="D_CLOSE", ring="R_CENTER",
        angle="ANG_ALIGNED", red_stamina="RS_HIGH", status="ST_NEUTRAL",
        hp_diff="HP_EVEN", clock="CLK_EARLY", red_style="STYLE_ADAPTIVE",
        blue_archetype="jab_spammer", dist_m=1.2, hp_red=100.0, hp_blue=100.0,
        stam_red=100.0, stam_blue=100.0, guard_blue=100.0, guard_red=100.0,
        blue_recent=(), red_recent=(), blue_x=-1.0, blue_z=0.0, red_x=1.0, red_z=0.0,
        red_counter_ready=False, red_chain_ready=False,
    )
    action_id, _ = engine.observe_decision(observation)
    assert 0 <= action_id < 21
    assert engine.cache_length() == HEADER_TOKENS + 7
    engine.commit(ID_TO_SYMBOL[action_id], "A_JAB")
    assert engine.cache_length() == HEADER_TOKENS + 9
    assert engine.window_length() == HEADER_TOKENS + 9


# ---------------------------------------------------------------- stamina gate
@needs_gguf
def test_rs_low_never_outputs_a_gated_move(engine):
    """Hard stamina masking: 60 RS_LOW ticks never propose a gated move."""
    gated = {MOVE_ID[name] for name in STAMINA_GATED}
    assert set(GATED_ACTION_IDS) == gated
    engine.reset("STYLE_ADAPTIVE")
    obs = ["D_CLOSER" if False else "D_CLINCH", "R_CENTER", "ANG_ALIGNED",
           "RS_LOW", "ST_BLUE_GASSED", "HP_BLUE_LEAD", "CLK_LATE"]
    previous_blue = "N_IDL"
    for _ in range(60):
        result = engine.step(prev_blue_act=previous_blue, obs=obs)
        assert result.action_id not in gated, result.action
        assert set(result.masked) == gated
        previous_blue = result.action
    # Greedy decoding must respect the mask as well.
    result = engine.step(prev_blue_act=previous_blue, obs=obs, temperature=0.0)
    assert result.action_id not in gated


@needs_gguf
def test_high_stamina_allows_every_action(engine):
    """``RS_HIGH`` masks nothing, so all 21 candidates stay reachable."""
    engine.reset("STYLE_SWARMER")
    obs = ["D_CLINCH", "R_RED_ROPE", "ANG_CUT_L", "RS_HIGH", "ST_RED_CHAIN",
           "HP_RED_LEAD", "CLK_FINAL_LATE"]
    result = engine.step(prev_blue_act="N_IDL", obs=obs)
    assert result.masked == ()
    assert len(result.logits) == 21
    assert all(isinstance(value, float) for value in result.logits)


# ------------------------------------------------------------------- server
@needs_gguf
def test_tcp_server_health_reset_and_20_steps():
    """``health`` -> ``reset`` -> 20 ``step`` calls over a live localhost socket."""
    from ai_training.inference.server import build_server

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind((protocol.DEFAULT_HOST, 0))
        port = probe.getsockname()[1]

    server = build_server(model="Q4_K_M", port=port, warmup_turns=2, quiet=True)
    server.serve_in_thread()
    host, bound = server.server_address[0], server.server_address[1]
    try:
        with socket.create_connection((host, bound), timeout=15) as sock:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            stream = sock.makefile("rwb")

            def call(payload):
                stream.write(protocol.encode(payload))
                stream.flush()
                line = stream.readline()
                assert line, "server closed the connection"
                return protocol.decode(line)

            health = call({"cmd": "health"})
            assert health["ok"] is True
            assert health["quantization"] == "Q4_K_M"
            assert health["warm"] is True
            assert isinstance(health["gpu_offload_supported"], bool)

            reset = call({"cmd": "reset", "red_style": "STYLE_ADAPTIVE"})
            assert reset["ok"] is True
            assert reset["ctx_len"] == HEADER_TOKENS
            assert "latency_ms" in reset

            previous_blue = "N_IDL"
            for turn in range(20):
                obs = [
                    "D_MID", "R_CENTER", "ANG_ALIGNED",
                    ("RS_HIGH", "RS_LOW")[turn % 2],
                    "ST_NEUTRAL", "HP_EVEN", "CLK_EARLY",
                ]
                response = call({
                    "cmd": "step", "prev_blue_act": previous_blue, "obs": obs,
                    "red_stam": obs[3], "temperature": 0.3,
                })
                assert response["ok"] is True, response
                assert response["action"] in ID_TO_SYMBOL.values()
                assert 0 <= response["action_id"] < 21
                assert isinstance(response["latency_ms"], float)
                assert response["ctx_len"] <= WINDOW_TOKENS
                if obs[3] == "RS_LOW":
                    assert response["action_id"] not in set(GATED_ACTION_IDS)
                previous_blue = response["action"]
    finally:
        server.shutdown()
        server.server_close()


@needs_gguf
def test_server_rejects_a_bad_request():
    """A malformed request is answered with ``ok: false`` and an error string."""
    from ai_training.inference.server import build_server

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind((protocol.DEFAULT_HOST, 0))
        port = probe.getsockname()[1]
    server = build_server(model="Q4_K_M", port=port, warmup_turns=0, quiet=True)
    server.serve_in_thread()
    try:
        with socket.create_connection(server.server_address, timeout=15) as sock:
            stream = sock.makefile("rwb")
            stream.write(protocol.encode({"cmd": "step", "obs": ["D_MID"]}))
            stream.flush()
            response = protocol.decode(stream.readline())
            assert response["ok"] is False
            assert "obs" in response["error"]
    finally:
        server.shutdown()
        server.server_close()
