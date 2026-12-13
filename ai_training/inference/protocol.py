"""Newline-delimited JSON protocol for the Unity IPC server.

Every message is one JSON object on one line (``\\n`` terminated), so Unity C#
can talk to the server with a ``TcpClient`` + ``StreamReader``/``StreamWriter``
and no external dependency.

Request (client -> server)
--------------------------
``{"cmd": "reset", "red_style": "STYLE_ADAPTIVE"}``
``{"cmd": "step", "prev_blue_act": "A_JAB", "obs": ["D_MID", ...7 tokens...],
   "red_stam": "RS_HIGH", "temperature": 0.3}``
``{"cmd": "health"}``
``{"cmd": "unload"}`` - free the GGUF model + context from CUDA VRAM
``{"cmd": "reload", "model_path": "D:\\...\\adapted_q4_k_m.gguf"}`` - load a GGUF
``{"cmd": "adapt", "bout_path": "C:\\...\\bout_20261212_101500.json"}`` -
   run the whole post-battle pipeline (relabel -> QLoRA -> merge -> Q4_K_M
   -> reload)

Response (server -> client)
---------------------------
``{"ok": true, "latency_ms": 0.42, "ctx_len": 371, ...}``
``{"ok": false, "error": "...", "latency_ms": 0.1}``
``{"ok": false, "error": "adapting"}`` - a step arrived while the model was
   being swapped.

The 7 observation tokens may be given as symbols or as boxing ids ``0..62``.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Sequence, Tuple

CMD_RESET = "reset"
CMD_STEP = "step"
CMD_HEALTH = "health"
CMD_PING = "ping"
CMD_SHUTDOWN = "shutdown"
CMD_UNLOAD = "unload"
CMD_RELOAD = "reload"
CMD_ADAPT = "adapt"

KNOWN_COMMANDS = (
    CMD_RESET,
    CMD_STEP,
    CMD_HEALTH,
    CMD_PING,
    CMD_SHUTDOWN,
    CMD_UNLOAD,
    CMD_RELOAD,
    CMD_ADAPT,
)

#: Number of observation tokens in a turn.
OBS_TOKENS = 7

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 5055


class ProtocolError(ValueError):
    """A malformed request line."""


def encode(message: Dict[str, Any]) -> bytes:
    """Serialise one message as a newline-terminated UTF-8 line."""
    return (json.dumps(message, separators=(",", ":")) + "\n").encode("utf-8")


def decode(line: bytes | str) -> Dict[str, Any]:
    """Parse one newline-delimited message."""
    text = line.decode("utf-8") if isinstance(line, (bytes, bytearray)) else line
    text = text.strip()
    if not text:
        raise ProtocolError("empty request")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ProtocolError(f"invalid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise ProtocolError("a request must be a JSON object")
    return payload


def parse_reset(request: Dict[str, Any]) -> str:
    style = request.get("red_style", "STYLE_ADAPTIVE")
    if not isinstance(style, str):
        raise ProtocolError("red_style must be a string")
    return style


def parse_step(request: Dict[str, Any]) -> Tuple[Optional[str | int], List[str | int], str, float]:
    """Validate a ``step`` request -> ``(prev_blue_act, obs, red_stam, temperature)``."""
    obs = request.get("obs")
    if not isinstance(obs, (list, tuple)) or len(obs) != OBS_TOKENS:
        raise ProtocolError(f"obs must be a list of {OBS_TOKENS} tokens")
    for token in obs:
        if not isinstance(token, (str, int)):
            raise ProtocolError("each obs token must be a symbol or an integer id")
    stamp = request.get("red_stam", obs[3])
    if not isinstance(stamp, (str, int)):
        raise ProtocolError("red_stam must be a symbol or an integer id")
    temperature = request.get("temperature", 0.3)
    if not isinstance(temperature, (int, float)):
        raise ProtocolError("temperature must be a number")
    prev_blue = request.get("prev_blue_act")
    if prev_blue is not None and not isinstance(prev_blue, (str, int)):
        raise ProtocolError("prev_blue_act must be a symbol, an integer id or null")
    return prev_blue, list(obs), stamp, float(temperature)


def parse_reload(request: Dict[str, Any]) -> Optional[str]:
    """Validate a ``reload`` request -> the GGUF path (``None`` = the default).

    An empty string is rejected: ``""`` would resolve to the current working
    directory rather than to a model.
    """
    path = request.get("model_path")
    if path is None:
        return None
    if not isinstance(path, str):
        raise ProtocolError("model_path must be a string")
    if not path.strip():
        raise ProtocolError("model_path must not be empty")
    return path


def parse_adapt(request: Dict[str, Any]) -> str:
    """Validate an ``adapt`` request -> the bout JSON path."""
    path = request.get("bout_path")
    if not isinstance(path, str) or not path.strip():
        raise ProtocolError("bout_path must be a non-empty string")
    return path


def ok(**fields: Any) -> Dict[str, Any]:
    payload: Dict[str, Any] = {"ok": True}
    payload.update(fields)
    return payload


def error(message: str, **fields: Any) -> Dict[str, Any]:
    payload: Dict[str, Any] = {"ok": False, "error": message}
    payload.update(fields)
    return payload


def read_line(reader, limit: int = 1 << 20) -> Optional[bytes]:
    """Read one line from a buffered socket file, or ``None`` on EOF."""
    line = reader.readline(limit)
    if not line:
        return None
    return line
