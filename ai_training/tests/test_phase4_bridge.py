"""Phase 4 bridge tests: Unity-style TCP payloads and C# <-> Python parity.

The TCP test starts the real ``ai_training.inference.server`` with the Q4_K_M
GGUF and replays 50 decision ticks exactly as ``NemesisTcpClient.cs`` sends them
(health -> reset -> step). It crosses the 380-token window boundary, uses
``RS_LOW`` (stamina gate) and ``ST_BLUE_WINDUP``, and requires zero protocol
errors and zero illegal moves.

Run with::

    D:\\MLops\\.venv\\Scripts\\python.exe -m pytest ai_training/tests -q
"""
from __future__ import annotations

import json
import re
import socket
import statistics
import sys
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai_training.inference.engine import available_models  # noqa: E402
from ai_training.paths import ensure_boxing_sim_on_path  # noqa: E402

ensure_boxing_sim_on_path()

from boxing_sim import geometry  # noqa: E402
from boxing_sim.actions import MOVE_TOKENS, STAMINA_GATED  # noqa: E402
from boxing_sim.vocab import (  # noqa: E402
    DIST_TOKENS,
    RING_TOKENS,
    STAMINA_TOKENS,
    STATUS_TOKENS,
    HP_TOKENS,
    CLOCK_TOKENS,
)

CSHARP_SERIALIZER = REPO_ROOT / "Assets" / "Scripts" / "Boxing" / "RingStateSerializer.cs"
CSHARP_VOCAB = REPO_ROOT / "Assets" / "Scripts" / "Boxing" / "BoxingVocab.cs"

HAS_MODEL = bool(available_models())


# --------------------------------------------------------------------------- unit
def _cs_const(source: str, name: str) -> float:
    match = re.search(r"const\s+float\s+" + re.escape(name) + r"\s*=\s*([-0-9.]+)f", source)
    assert match, f"{name} not found in RingStateSerializer.cs"
    return float(match.group(1))


def test_csharp_geometry_constants_match_python():
    source = CSHARP_SERIALIZER.read_text(encoding="utf-8")
    assert _cs_const(source, "RingHalf") == geometry.RING_HALF
    assert _cs_const(source, "ClinchRange") == geometry.CLINCH_RANGE
    assert _cs_const(source, "CloseRange") == geometry.CLOSE_RANGE
    assert _cs_const(source, "MidRange") == geometry.MID_RANGE
    assert _cs_const(source, "RopeBand") == geometry.ROPE_BAND
    assert _cs_const(source, "CornerBand") == geometry.CORNER_BAND
    assert _cs_const(source, "BodyClamp") == geometry.CLAMP


def test_csharp_vocab_matches_python():
    source = CSHARP_VOCAB.read_text(encoding="utf-8")
    for group in (MOVE_TOKENS, DIST_TOKENS, RING_TOKENS, STAMINA_TOKENS, STATUS_TOKENS,
                  HP_TOKENS, CLOCK_TOKENS):
        for token in group:
            assert f'"{token}"' in source, token
    assert "63" in source
    assert "<unused" in source


def test_cadence_and_round_layout():
    source = CSHARP_SERIALIZER.read_text(encoding="utf-8")
    assert _cs_const(source, "Cadence") == 0.45
    assert _cs_const(source, "RoundSeconds") == 90.0
    assert re.search(r"const\s+int\s+Rounds\s*=\s*3", source)
    assert re.search(r"const\s+int\s+TicksPerRound\s*=\s*200", source)


# ----------------------------------------------------------------------- TCP test
def _connect(port: int) -> socket.socket:
    sock = socket.create_connection(("127.0.0.1", port), timeout=10)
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
def test_unity_payloads_50_ticks():
    from ai_training.inference.server import build_server

    server = build_server(
        model="Q4_K_M", host="127.0.0.1", port=0, warmup_turns=12,
        session_warmup_turns=2, quiet=True,
    )
    thread = server.serve_in_thread()
    port = server.server_address[1]
    buffer = bytearray()
    try:
        sock = _connect(port)
        try:
            health = _roundtrip(sock, {"cmd": "health"}, buffer)
            assert health["ok"] is True, health
            # The shared, pre-warmed engine may still hold a header; the window
            # itself must never exceed 380 tokens.
            assert health.get("ctx_len", 0) <= 380

            reset = _roundtrip(sock, {"cmd": "reset", "red_style": "STYLE_ADAPTIVE"}, buffer)
            assert reset["ok"] is True, reset

            rtts = []
            errors = 0
            illegal = 0
            prev_blue = None
            peak_ctx = 0

            for turn in range(50):
                # The 7 obs tokens, with the exact field order of protocol.py:
                # dist, ring, angle, stamina, status, hp_diff, clock.
                stamina = "RS_LOW" if turn >= 30 else "RS_MID"
                status = "ST_BLUE_WINDUP" if turn % 7 == 3 else "ST_NEUTRAL"
                obs = [
                    DIST_TOKENS[turn % len(DIST_TOKENS)],
                    RING_TOKENS[turn % len(RING_TOKENS)],
                    "ANG_ALIGNED",
                    stamina,
                    status,
                    HP_TOKENS[turn % len(HP_TOKENS)],
                    CLOCK_TOKENS[min(3, turn // 13)],
                ]
                payload = {
                    "cmd": "step",
                    "prev_blue_act": prev_blue,
                    "obs": obs,
                    "red_stam": stamina,
                    "temperature": 0.3,
                }
                t0 = time.perf_counter()
                reply = _roundtrip(sock, payload, buffer)
                rtts.append((time.perf_counter() - t0) * 1000.0)

                if not reply.get("ok"):
                    errors += 1
                    continue
                action = reply.get("action")
                assert action in MOVE_TOKENS, action
                if stamina == "RS_LOW" and action in STAMINA_GATED:
                    illegal += 1
                peak_ctx = max(peak_ctx, int(reply.get("ctx_len", 0)))
                prev_blue = action

                # 50 turns must force the 380-token window to evict, not grow.
                assert reply.get("ctx_len", 0) <= 380

            sock.close()
        finally:
            pass
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    rtts.sort()
    p95 = rtts[int(round(0.95 * (len(rtts) - 1)))]
    print(
        f"\nphase4 bridge: 50 turns, errors={errors}, illegal={illegal}, "
        f"rtt mean={statistics.mean(rtts):.2f} ms, p95={p95:.2f} ms, peak_ctx={peak_ctx}"
    )
    assert errors == 0
    assert illegal == 0
    assert peak_ctx > 380 - 9  # eviction path was exercised
