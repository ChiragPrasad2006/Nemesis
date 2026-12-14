"""Phase 5 tests: bout recorder schema, relabeling, replay mix, hot-reload.

Run with::

    D:\\MLops\\.venv\\Scripts\\python.exe -m pytest ai_training/tests -q
"""
from __future__ import annotations

import json
import socket
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai_training.adaptive.relabel_bout import (  # noqa: E402
    BoutTurn,
    build_replay_mix,
    build_windows,
    parse_bout,
    relabel_turns,
)
from ai_training.inference.engine import available_models  # noqa: E402
from ai_training.paths import DATA_DIR, ensure_boxing_sim_on_path  # noqa: E402

ensure_boxing_sim_on_path()

from boxing_sim.actions import MOVE_TOKENS, STAMINA_GATED  # noqa: E402
from boxing_sim.policies.red import legal_counter_for  # noqa: E402
from boxing_sim.vocab import (  # noqa: E402
    HEADER_TOKENS,
    TURN_TOKENS,
    TURNS_PER_WINDOW,
    WINDOW_TOKENS,
)

CSHARP_RECORDER = REPO_ROOT / "Assets" / "Scripts" / "Boxing" / "BoutRecorder.cs"
CSHARP_MATCH = REPO_ROOT / "Assets" / "Scripts" / "Boxing" / "MatchManager.cs"
CSHARP_HUD = REPO_ROOT / "Assets" / "Scripts" / "Boxing" / "PostFightScorecard.cs"
CSHARP_CLIENT = REPO_ROOT / "Assets" / "Scripts" / "Boxing" / "NemesisTcpClient.cs"

HAS_MODEL = bool(available_models())


# --------------------------------------------------------------- fixtures
def _turn(
    index: int,
    red_act: str = "N_IDL",
    blue_act: str = "N_IDL",
    red_dmg: float = 0.0,
    blue_dmg: float = 0.0,
    stamina: str = "RS_HIGH",
    round_idx: int = 1,
) -> BoutTurn:
    return BoutTurn(
        turn_idx=index,
        round_idx=round_idx,
        obs=("D_MID", "R_CENTER", "ANG_ALIGNED", stamina, "ST_NEUTRAL", "HP_EVEN", "CLK_EARLY"),
        red_act=red_act,
        blue_act=blue_act,
        red_dmg_taken=red_dmg,
        blue_dmg_taken=blue_dmg,
        red_guard_broken=False,
        stamina_gated="RS_LOW" if stamina == "RS_LOW" else "",
    )


def _bout_payload(turns: List[BoutTurn]) -> Dict[str, object]:
    return {
        "bout_id": "bout_test_0001",
        "timestamp": "2026-12-12T10:15:00.000Z",
        "red_style": "STYLE_ADAPTIVE",
        "winner": "red",
        "rounds_played": 1,
        "turns": [
            {
                "turn_idx": t.turn_idx,
                "round_idx": t.round_idx,
                "obs": list(t.obs),
                "red_act": t.red_act,
                "blue_act": t.blue_act,
                "red_dmg_taken": t.red_dmg_taken,
                "blue_dmg_taken": t.blue_dmg_taken,
                "red_guard_broken": t.red_guard_broken,
                "stamina_gated": t.stamina_gated,
            }
            for t in turns
        ],
    }


# ------------------------------------------------------------ BoutRecorder
def test_bout_recorder_json_schema_parses():
    """A Unity bout file parses into the exact 9-token turn layout."""
    turns = [_turn(i, red_act="A_JAB", blue_act="A_CRS") for i in range(5)]
    bout = parse_bout(_bout_payload(turns))

    assert bout.bout_id == "bout_test_0001"
    assert bout.red_style == "STYLE_ADAPTIVE"
    assert bout.winner == "red"
    assert bout.rounds_played == 1
    assert len(bout.turns) == 5
    for turn in bout.turns:
        assert len(turn.obs) == 7
        assert turn.red_act in MOVE_TOKENS
        assert turn.blue_act in MOVE_TOKENS
    # The no-leak order: the observation comes first, then the two actions.
    assert bout.turns[0].obs[0] == "D_MID"


def test_bout_recorder_rejects_malformed_records():
    """A malformed bout file fails loudly instead of training on garbage."""
    payload = _bout_payload([_turn(0)])
    payload.pop("winner")
    with pytest.raises(ValueError, match="winner"):
        parse_bout(payload)

    payload = _bout_payload([_turn(0)])
    payload["turns"][0]["obs"] = ["D_MID", "R_CENTER"]
    with pytest.raises(ValueError, match="7 observation tokens"):
        parse_bout(payload)

    payload = _bout_payload([_turn(0)])
    payload["turns"][0]["red_act"] = "NOT_A_MOVE"
    with pytest.raises(ValueError, match="red_act"):
        parse_bout(payload)


def test_csharp_recorder_declares_the_expected_fields():
    """The C# recorder and the Python parser agree on the schema."""
    source = CSHARP_RECORDER.read_text(encoding="utf-8")
    for field in (
        "bout_id", "timestamp", "red_style", "winner", "rounds_played",
        "turn_idx", "round_idx", "obs", "red_act", "blue_act",
        "red_dmg_taken", "blue_dmg_taken", "red_guard_broken", "stamina_gated",
    ):
        assert field in source, f"{field} missing from BoutRecorder.cs"
    assert "Logs/Bouts" in source
    # The recorder must never write into the tracked source tree.
    assert "bout_" in source


def test_unity_hud_and_matchmanager_expose_the_f9_trigger():
    """The F9 trigger and its status line are wired into the Unity side."""
    match = CSHARP_MATCH.read_text(encoding="utf-8")
    hud = CSHARP_HUD.read_text(encoding="utf-8")
    client = CSHARP_CLIENT.read_text(encoding="utf-8")

    assert "KeyCode.F9" in match
    assert "TriggerAdapt" in match
    assert "SendAdapt" in match
    assert "ADAPT AI" in hud and "_match.TriggerAdapt()" in hud
    assert "AdaptStatus" in hud
    assert '"adapt"' in client or "cmd = \"adapt\"" in client
    assert "bout_path" in client
    # The adapt request must not run on the Unity main thread.
    assert "new Thread" in client


# -------------------------------------------------------------- relabeling
def test_mistake_turns_are_relabelled_and_wins_are_retained():
    """Damage is corrected, clean turns are kept."""
    turns = [
        # Blue spams the jab; Red stands still and eats it -> mistake.
        _turn(0, red_act="N_IDL", blue_act="A_JAB", red_dmg=0.19),
        _turn(1, red_act="N_IDL", blue_act="A_JAB", red_dmg=0.19),
        _turn(2, red_act="N_IDL", blue_act="A_JAB", red_dmg=0.19),
        # Red lands a clean hit -> retained.
        _turn(3, red_act="A_CRS", blue_act="N_IDL", blue_dmg=0.34),
        # Red blocks the jab successfully -> retained.
        _turn(4, red_act="D_BLK_HI", blue_act="A_JAB"),
    ]
    actions, stats = relabel_turns(turns)

    assert stats.turns_total == 5
    assert stats.illegal_relabels == 0
    # The three punished turns get a counter; the jab habit is read from the
    # rolling history, so the first turn has no history yet and stays put.
    assert actions[1] != "N_IDL"
    assert actions[1] in MOVE_TOKENS
    # The winning turn keeps its action.
    assert actions[3] == "A_CRS"
    # The successful block keeps its action.
    assert actions[4] == "D_BLK_HI"
    assert stats.turns_relabeled >= 1
    assert stats.turns_retained + stats.turns_relabeled == stats.turns_total


def test_relabeling_does_not_double_count_same_action():
    """When the oracle picks Red's existing action, count it as retained only."""
    turns = [
        _turn(0, red_act="N_IDL", blue_act="A_JAB"),
        _turn(1, red_act="N_IDL", blue_act="A_JAB"),
        _turn(2, red_act="D_SLIP_R", blue_act="A_JAB"),
        # Red slipped right into A_JAB on turn 2, so the oracle picks A_CRS.
        # Pretend Red already threw A_CRS and still took chip/damage.
        _turn(3, red_act="A_CRS", blue_act="A_BDY", red_dmg=0.10),
    ]
    actions, stats = relabel_turns(turns)

    assert actions[3] == "A_CRS"
    assert stats.turns_relabeled == 0
    assert stats.turns_retained == stats.turns_total
    assert stats.turns_retained + stats.turns_relabeled == stats.turns_total


def test_relabeling_never_breaks_the_stamina_gate():
    """No relabelled action is a gated move while the stamina is RS_LOW."""
    turns = [
        _turn(i, red_act="N_IDL", blue_act="A_JAB", red_dmg=0.19, stamina="RS_LOW")
        for i in range(12)
    ]
    actions, stats = relabel_turns(turns)

    assert stats.illegal_relabels == 0
    for action in actions:
        assert action not in STAMINA_GATED, f"{action} is illegal at RS_LOW"


def test_counter_oracle_respects_the_stamina_gate():
    """The counter oracle itself never proposes a gated move at RS_LOW."""
    obs = ("D_MID", "R_CENTER", "ANG_ALIGNED", "RS_LOW", "ST_NEUTRAL", "HP_EVEN", "CLK_EARLY")
    for history in (
        ["A_JAB", "A_JAB", "A_JAB"],
        ["A_HKR", "A_HKR", "A_HKR"],
        ["A_UPP", "A_UPP", "A_UPP"],
        ["D_DUCK", "D_DUCK", "D_DUCK"],
    ):
        counter = legal_counter_for(obs, history, [], "RS_LOW")
        if counter is not None:
            assert counter not in STAMINA_GATED


def test_counter_oracle_never_reads_the_current_turn():
    """The counter only depends on the history, never on the live Blue action."""
    obs = ("D_MID", "R_CENTER", "ANG_ALIGNED", "RS_HIGH", "ST_NEUTRAL", "HP_EVEN", "CLK_EARLY")
    first = legal_counter_for(obs, ["A_JAB", "A_JAB", "A_JAB"], [], "RS_HIGH")
    second = legal_counter_for(obs, ["A_JAB", "A_JAB", "A_JAB"], [], "RS_HIGH")
    assert first == second


def test_counter_oracle_punishes_an_open_counter_window():
    """An evade opens the simulator's counter window - the punish comes first."""
    obs = ("D_MID", "R_CENTER", "ANG_ALIGNED", "RS_HIGH", "ST_NEUTRAL", "HP_EVEN", "CLK_EARLY")
    # Red slipped right into the jab last turn -> the counter-punch is A_CRS.
    assert legal_counter_for(obs, ["A_JAB"], ["D_SLIP_R"], "RS_HIGH") == "A_CRS"
    # Red slipped left into the jab -> the counter-punch is A_HKL.
    assert legal_counter_for(obs, ["A_JAB"], ["D_SLIP_L"], "RS_HIGH") == "A_HKL"
    # Red ducked the hook -> the counter-punch is the uppercut.
    assert legal_counter_for(obs, ["A_HKL"], ["D_DUCK"], "RS_HIGH") == "A_UPP"
    # A *block* does not evade, so it opens no window: no punish is offered.
    assert legal_counter_for(obs, ["A_JAB"], ["D_BLK_HI"], "RS_HIGH") is None


def test_counter_window_punish_respects_the_stamina_gate():
    """The duck punish is the uppercut, which the gate blocks at RS_LOW."""
    obs_low = ("D_MID", "R_CENTER", "ANG_ALIGNED", "RS_LOW", "ST_NEUTRAL", "HP_EVEN", "CLK_EARLY")
    counter = legal_counter_for(obs_low, ["A_HKL"], ["D_DUCK"], "RS_LOW")
    assert counter is None or counter not in STAMINA_GATED


def test_relabeled_windows_use_the_dataset_schema():
    """The corrected windows carry the exact train_gemma.jsonl schema."""
    turns = [_turn(i, red_act="A_JAB", blue_act="A_CRS") for i in range(TURNS_PER_WINDOW)]
    bout = parse_bout(_bout_payload(turns))
    actions, _ = relabel_turns(bout.turns)
    windows = build_windows(bout, actions)

    assert len(windows) == 1
    window = windows[0]
    assert len(window["token_ids"]) == WINDOW_TOKENS
    assert len(window["loss_mask"]) == WINDOW_TOKENS
    assert window["meta"]["source"] == "player_adapted"
    # The loss mask is 1 only at the RED_ACT slots.
    ones = [i for i, v in enumerate(window["loss_mask"]) if v == 1]
    expected = [
        HEADER_TOKENS + t * TURN_TOKENS + 7 for t in range(TURNS_PER_WINDOW)
    ]
    assert ones == expected
    assert window["text"].startswith("<unused")


# --------------------------------------------------------------- replay mix
def test_replay_mix_is_75_25():
    """The mix carries 25% player windows and 75% core replay windows."""
    player = [
        {"text": "<unused60><unused57>", "token_ids": [60, 57], "loss_mask": [0, 1],
         "meta": {"source": "player_adapted"}}
        for _ in range(7)
    ]
    core = [
        {"text": "<unused60><unused57>", "token_ids": [60, 57], "loss_mask": [0, 1],
         "meta": {"source": "core"}}
        for _ in range(300)
    ]
    mixed, report = build_replay_mix(player, core, total=400)

    assert len(mixed) == 400
    assert report["player_windows"] == 100
    assert report["core_windows"] == 300
    assert abs(report["player_fraction"] - 0.25) < 0.001
    sources = [w["meta"]["source"] for w in mixed]
    assert sources.count("player_adapted") == 100
    assert sources.count("core") == 300


def test_replay_mix_upsamples_a_small_player_set():
    """A single small bout is upsampled to hold its 25% share."""
    player = [
        {"text": "<unused60>", "token_ids": [60], "loss_mask": [1],
         "meta": {"source": "player_adapted"}}
        for _ in range(3)
    ]
    core = [
        {"text": "<unused60>", "token_ids": [60], "loss_mask": [1],
         "meta": {"source": "core"}}
        for _ in range(50)
    ]
    mixed, report = build_replay_mix(player, core, total=200)

    assert report["player_windows"] == 50
    assert report["core_windows"] == 150
    assert report["player_upsampled"] == 47
    assert report["player_source_windows"] == 3
    assert len(mixed) == 200
    upsampled = [
        w for w in mixed
        if w["meta"].get("source") == "player_adapted" and w["meta"].get("upsampled")
    ]
    assert len(upsampled) == 47


def test_replay_mix_tags_both_halves():
    """The core rows come from the dataset without a ``source`` of their own."""
    player = [
        {"text": "<unused60>", "token_ids": [60], "loss_mask": [1],
         "meta": {"source": "player_adapted"}}
    ]
    core = [
        {"text": "<unused60>", "token_ids": [60], "loss_mask": [1],
         "meta": {"red_style": "STYLE_COUNTER", "blue_archetype": "body_hunter"}}
        for _ in range(4)
    ]
    mixed, _ = build_replay_mix(player, core, total=8)

    sources = [w["meta"]["source"] for w in mixed]
    assert sources.count("player_adapted") == 2
    assert sources.count("core") == 6
    # The original cell metadata survives the tagging.
    assert all(
        w["meta"].get("blue_archetype") == "body_hunter"
        for w in mixed if w["meta"]["source"] == "core"
    )


def test_core_replay_sampling_covers_every_cell():
    """The 75% core half is stratified over all 40 archetype x style cells."""
    from ai_training.adaptive.relabel_bout import NUM_CELLS, sample_core_replay

    windows = sample_core_replay(
        Path(DATA_DIR) / "train_gemma.jsonl", 80, seed=1234, verbose=False
    )
    assert len(windows) == 80

    cells = {
        (w["meta"]["blue_archetype"], w["meta"]["red_style"]) for w in windows
    }
    assert len(cells) == NUM_CELLS, f"only {len(cells)}/{NUM_CELLS} cells covered"


def test_embedding_rows_are_frozen_during_the_update():
    """Only the attention/MLP LoRA projections may move between bouts."""
    import torch

    from ai_training.adaptive.adapt_model import (
        freeze_embedding_rows,
        trainable_parameters,
    )

    class _Fake(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.base_model = torch.nn.Module()
            self.base_model.model = torch.nn.Module()
            self.base_model.model.model = torch.nn.Module()
            self.base_model.model.model.embed_tokens = torch.nn.Module()
            self.base_model.model.model.embed_tokens.token_adapter = torch.nn.Module()
            self.base_model.model.model.embed_tokens.token_adapter.trainable_tokens_delta = (
                torch.nn.Parameter(torch.zeros(63, 4))
            )
            self.base_model.model.model.layers = torch.nn.Module()
            self.base_model.model.model.layers.lora_A = torch.nn.Parameter(
                torch.zeros(8, 4)
            )
            self.base_model.model.model.layers.lora_B = torch.nn.Parameter(
                torch.zeros(4, 8)
            )

    model = _Fake()
    frozen = freeze_embedding_rows(model)
    assert frozen == 1, "the trainable-token delta must be frozen"

    trainable = trainable_parameters(model)
    names = {name for name, param in model.named_parameters() if param.requires_grad}
    assert not any("trainable_tokens" in name for name in names)
    assert not any("embed_tokens" in name for name in names)
    assert any("lora" in name for name in names)
    assert trainable


def test_adaptive_merge_uses_full_precision(monkeypatch, tmp_path):
    from ai_training.adaptive import adapt_model

    command = []
    monkeypatch.setattr(adapt_model.subprocess, "run", lambda cmd, **kw: command.extend(cmd))
    adapt_model.run_merge(tmp_path, tmp_path, tmp_path / "parity.json")
    assert command[command.index("--precision") + 1] == "float32"


def test_bad_export_preserves_playable_model(monkeypatch, tmp_path):
    from argparse import Namespace
    from ai_training.adaptive import adapt_model

    served = tmp_path / "active.gguf"
    served.write_bytes(b"previous")

    def quantize(merged, f16, folder, results):
        folder.mkdir()
        (folder / "nemesis_gemma3_1b_q4_k_m.gguf").write_bytes(b"invalid")

    def reject(path):
        assert path.read_bytes() == b"invalid"
        raise RuntimeError("verification failed")

    monkeypatch.setattr(adapt_model, "run_merge", lambda *args: 0)
    monkeypatch.setattr(adapt_model, "run_fix_tokenizer", lambda *args: 0)
    monkeypatch.setattr(adapt_model, "run_quantize", quantize)
    monkeypatch.setattr(adapt_model, "verify_gguf", reject)
    with pytest.raises(RuntimeError, match="verification failed"):
        adapt_model.stage_export(Namespace(out_adapter=tmp_path, out_gguf=served))
    assert served.read_bytes() == b"previous"


def test_engine_exposes_a_vram_release_handshake():
    """The inference model has to be out of VRAM before the QLoRA update."""
    from ai_training.inference.engine import release_gpu_memory

    # Releasing an empty cache is a no-op, but it must exist and be callable:
    # the server's adapt command and the evaluation harness both use it.
    assert isinstance(release_gpu_memory(), int)


def test_training_refuses_to_start_without_enough_vram():
    """A starved GPU fails with a clear message, not an allocator OOM."""
    import torch

    from ai_training.adaptive import adapt_model

    calls = {}

    def _fake_mem_get_info():
        calls["asked"] = True
        return int(1.0 * (1024 ** 3)), int(8.0 * (1024 ** 3))

    # ``adapt_model`` imports torch lazily (the export stage must not pay for
    # it), so the patch goes on the real module - the function-local import
    # resolves to the very same object.
    original_cuda = torch.cuda.is_available
    original_info = torch.cuda.mem_get_info
    torch.cuda.is_available = lambda: True
    torch.cuda.mem_get_info = _fake_mem_get_info
    try:
        with pytest.raises(SystemExit) as excinfo:
            adapt_model.check_free_vram(minimum_gb=4.0)
        assert "VRAM" in str(excinfo.value)
        assert "unload" in str(excinfo.value)
        assert calls.get("asked") is True
    finally:
        torch.cuda.is_available = original_cuda
        torch.cuda.mem_get_info = original_info


# ------------------------------------------------------------------ hot-reload
def _connect(port: int) -> socket.socket:
    sock = socket.create_connection(("127.0.0.1", port), timeout=15)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    return sock


def _roundtrip(sock: socket.socket, payload: dict, buffer: bytearray) -> dict:
    sock.sendall((json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8"))
    while b"\n" not in buffer:
        chunk = sock.recv(65536)
        if not chunk:
            raise AssertionError("server closed the connection")
        buffer.extend(chunk)
    line, _, rest = buffer.partition(b"\n")
    buffer[:] = rest
    return json.loads(line)


@pytest.mark.skipif(not HAS_MODEL, reason="no quantised GGUF in the export dir")
def test_server_unload_reload_roundtrip():
    """``unload`` frees the model and ``reload`` loads it back."""
    from ai_training.inference.server import build_server

    server = build_server(
        model="Q4_K_M", host="127.0.0.1", port=0, warmup_turns=8,
        session_warmup_turns=2, quiet=True,
    )
    thread = server.serve_in_thread()
    port = server.server_address[1]
    buffer = bytearray()
    try:
        with _connect(port) as sock:
            health = _roundtrip(sock, {"cmd": "health"}, buffer)
            assert health["ok"] is True
            assert health["loaded"] is True
            served = health["model_path"]

            # The server keeps serving steps before the swap.
            step = _roundtrip(
                sock,
                {
                    "cmd": "step",
                    "prev_blue_act": None,
                    "obs": ["D_MID", "R_CENTER", "ANG_ALIGNED", "RS_HIGH",
                            "ST_NEUTRAL", "HP_EVEN", "CLK_EARLY"],
                    "red_stam": "RS_HIGH",
                    "temperature": 0.3,
                },
                buffer,
            )
            assert step["ok"] is True, step

            # Unload: the model is gone.
            unloaded = _roundtrip(sock, {"cmd": "unload"}, buffer)
            assert unloaded["ok"] is True, unloaded
            assert unloaded["loaded"] is False

            # Reload: the model is back. The default target is the adapted
            # Q4_K_M when it exists, otherwise the currently served model.
            reloaded = _roundtrip(sock, {"cmd": "reload"}, buffer)
            assert reloaded["ok"] is True, reloaded
            assert reloaded["loaded"] is True
            assert reloaded["warmup_ms"] > 0.0
            from ai_training.adaptive import ADAPTED_GGUF_PATH

            expected = (
                str(ADAPTED_GGUF_PATH)
                if ADAPTED_GGUF_PATH.exists()
                else served
            )
            assert reloaded["model_path"] == expected

            # An explicit path always wins over the default.
            reloaded = _roundtrip(
                sock, {"cmd": "reload", "model_path": served}, buffer
            )
            assert reloaded["ok"] is True, reloaded
            assert reloaded["loaded"] is True
            assert reloaded["model_path"] == served
            assert reloaded["warmup_ms"] > 0.0

            # The session recovers and serves steps again.
            step = _roundtrip(
                sock,
                {
                    "cmd": "step",
                    "prev_blue_act": None,
                    "obs": ["D_MID", "R_CENTER", "ANG_ALIGNED", "RS_HIGH",
                            "ST_NEUTRAL", "HP_EVEN", "CLK_EARLY"],
                    "red_stam": "RS_HIGH",
                    "temperature": 0.3,
                },
                buffer,
            )
            assert step["ok"] is True, step
            assert step["action"] in MOVE_TOKENS
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.mark.skipif(not HAS_MODEL, reason="no quantised GGUF in the export dir")
def test_server_reports_adapting_instead_of_crashing():
    """A step during an adaptation is answered with ``{"ok": false, "error": "adapting"}``."""
    from ai_training.inference import protocol
    from ai_training.inference.server import build_server

    server = build_server(
        model="Q4_K_M", host="127.0.0.1", port=0, warmup_turns=4,
        session_warmup_turns=1, quiet=True,
    )
    thread = server.serve_in_thread()
    port = server.server_address[1]
    try:
        with _connect(port) as sock:
            buffer = bytearray()
            _roundtrip(sock, {"cmd": "reset", "red_style": "STYLE_ADAPTIVE"}, buffer)
            # Simulate the adaptation window.
            server._adapting = True
            reply = _roundtrip(
                sock,
                {
                    "cmd": "step",
                    "prev_blue_act": None,
                    "obs": ["D_MID", "R_CENTER", "ANG_ALIGNED", "RS_HIGH",
                            "ST_NEUTRAL", "HP_EVEN", "CLK_EARLY"],
                    "red_stam": "RS_HIGH",
                    "temperature": 0.3,
                },
                buffer,
            )
            assert reply["ok"] is False
            assert reply["error"] == "adapting"
            server._adapting = False
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_protocol_parses_the_new_commands():
    """The new commands validate their payloads."""
    from ai_training.inference import protocol

    assert protocol.parse_reload({"cmd": "reload"}) is None
    assert protocol.parse_reload({"cmd": "reload", "model_path": "a.gguf"}) == "a.gguf"
    with pytest.raises(protocol.ProtocolError):
        protocol.parse_reload({"cmd": "reload", "model_path": "  "})
    with pytest.raises(protocol.ProtocolError):
        protocol.parse_reload({"cmd": "reload", "model_path": 7})

    assert protocol.parse_adapt({"cmd": "adapt", "bout_path": "b.json"}) == "b.json"
    with pytest.raises(protocol.ProtocolError):
        protocol.parse_adapt({"cmd": "adapt"})
    with pytest.raises(protocol.ProtocolError):
        protocol.parse_adapt({"cmd": "adapt", "bout_path": ""})

    for command in ("unload", "reload", "adapt"):
        assert command in protocol.KNOWN_COMMANDS
