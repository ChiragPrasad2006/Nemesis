"""Low-latency localhost IPC server for Unity (Phase 4).

Transport
---------
TCP on ``127.0.0.1`` with ``TCP_NODELAY`` set, one newline-delimited JSON
message per line - so Unity C# needs only ``System.Net.Sockets.TcpClient`` and
``StreamReader``/``StreamWriter``.

Commands
--------
``{"cmd": "health"}``
``{"cmd": "reset", "red_style": "STYLE_ADAPTIVE"}``
``{"cmd": "step", "prev_blue_act": "A_JAB", "obs": [...7 tokens...],
   "red_stam": "RS_HIGH", "temperature": 0.3}``

Every connection gets its own bout session (its own KV cache). The model
weights are loaded **once** and shared by all sessions, and the server warms
the first session at startup, so the first real fight tick has no cold-start
spike.

Run::

    D:\\MLops\\.venv\\Scripts\\python.exe -m ai_training.inference.server --model Q4_K_M
"""
from __future__ import annotations

import argparse
import socket
import socketserver
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from . import protocol
from .engine import (
    DEFAULT_N_CTX,
    Gemma3GGUFEngine,
    resolve_model_path,
)


class EngineServer(socketserver.ThreadingTCPServer):
    """Threaded TCP server that hands one engine session to each connection."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        address,
        engine_factory: Callable[[], Gemma3GGUFEngine],
        primed: Optional[Gemma3GGUFEngine] = None,
        verbose: bool = False,
        session_warmup_turns: int = 6,
    ):
        self.engine_factory = engine_factory
        self.verbose = verbose
        self._primed = primed
        self._primed_lock = threading.Lock()
        self.started_at = time.time()
        self.requests = 0
        self.steps = 0
        super().__init__(address, _Handler, bind_and_activate=True)
        # TCP_NODELAY is set per accepted connection in _Handler.setup().
        # A session is warmed *inside its own handler thread*: the first few
        # decodes of a new thread pay a one-off ~50-90 ms kernel/CUDA setup, so
        # warming in the main thread does not remove the spike.
        self.session_warmup_turns = int(session_warmup_turns)

    # ------------------------------------------------------------------ engine
    def new_engine(self) -> Gemma3GGUFEngine:
        with self._primed_lock:
            if self._primed is not None:
                engine, self._primed = self._primed, None
                return engine
        return self.engine_factory()

    def handle_request(self, engine: Gemma3GGUFEngine, request: Dict[str, Any]) -> Dict[str, Any]:
        """Execute one decoded request and return the response payload."""
        command = request.get("cmd")
        self.requests += 1
        if command == protocol.CMD_HEALTH:
            payload = engine.health()
            payload.update(
                {
                    "uptime_seconds": round(time.time() - self.started_at, 1),
                    "requests": self.requests,
                    "steps": self.steps,
                    "port": self.server_address[1],
                }
            )
            return protocol.ok(**payload)
        if command == protocol.CMD_PING:
            return protocol.ok(pong=True)
        if command == protocol.CMD_RESET:
            style = protocol.parse_reset(request)
            result = engine.reset(style)
            return protocol.ok(**result)
        if command == protocol.CMD_STEP:
            prev_blue, obs, red_stam, temperature = protocol.parse_step(request)
            result = engine.step(
                prev_blue_act=prev_blue, obs=obs, red_stam=red_stam,
                temperature=temperature,
            )
            self.steps += 1
            payload = result.as_dict()
            payload["masked"] = list(result.masked)
            return protocol.ok(**payload)
        if command == protocol.CMD_SHUTDOWN:
            threading.Thread(target=self.shutdown, daemon=True).start()
            return protocol.ok(shutdown=True)
        return protocol.error(
            f"unknown cmd {command!r}", known=list(protocol.KNOWN_COMMANDS)
        )

    # ------------------------------------------------------------------- serve
    def serve_in_thread(self) -> threading.Thread:
        thread = threading.Thread(target=self.serve_forever, daemon=True)
        thread.start()
        return thread


class _Handler(socketserver.StreamRequestHandler):
    """One bare TCP connection = one bout session."""

    def setup(self) -> None:
        super().setup()
        self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def handle(self) -> None:
        server: EngineServer = self.server  # type: ignore[assignment]
        engine: Optional[Gemma3GGUFEngine] = None
        try:
            for line in self.rfile:
                t0 = time.perf_counter()
                try:
                    request = protocol.decode(line)
                    if engine is None:
                        engine = server.new_engine()
                        if server.session_warmup_turns > 0:
                            engine.warmup(server.session_warmup_turns)
                    response = server.handle_request(engine, request)
                except protocol.ProtocolError as exc:
                    response = protocol.error(str(exc))
                except Exception as exc:  # keep the server alive on engine errors
                    response = protocol.error(f"{type(exc).__name__}: {exc}")
                    if server.verbose:
                        import traceback

                        traceback.print_exc()
                response.setdefault(
                    "latency_ms", round((time.perf_counter() - t0) * 1000.0, 4)
                )
                self.wfile.write(protocol.encode(response))
                self.wfile.flush()
        except (ConnectionResetError, BrokenPipeError):
            pass
        finally:
            if engine is not None:
                engine.close()


def build_server(
    model: str = "Q4_K_M",
    host: str = protocol.DEFAULT_HOST,
    port: int = protocol.DEFAULT_PORT,
    temperature: float = 0.3,
    seed: Optional[int] = None,
    n_ctx: int = DEFAULT_N_CTX,
    n_gpu_layers: int = -1,
    flash_attn: bool = True,
    lib_dir: Optional[str] = None,
    warmup_turns: int = 24,
    session_warmup_turns: int = 6,
    verbose: bool = False,
    quiet: bool = False,
) -> EngineServer:
    """Load the model, warm it, and return an un-served :class:`EngineServer`."""
    path = resolve_model_path(model)

    def factory() -> Gemma3GGUFEngine:
        return Gemma3GGUFEngine(
            path, n_ctx=n_ctx, n_gpu_layers=n_gpu_layers, flash_attn=flash_attn,
            temperature=temperature, seed=seed, lib_dir=lib_dir, verbose=verbose,
        )

    primed = factory()
    if warmup_turns > 0:
        info = primed.warmup(warmup_turns)
        if not quiet:
            print(
                f"warmup: {info['turns']} turns (last step {info['last_latency_ms']:.2f} ms)",
                flush=True,
            )
    if not quiet:
        print(
            f"serving {path.name} ({primed.quantization}) on {host}:{port} "
            f"[{primed.model_desc}]",
            flush=True,
        )
    return EngineServer(
        (host, port), engine_factory=factory, primed=primed, verbose=verbose,
        session_warmup_turns=session_warmup_turns,
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="Q4_K_M", help="Q4_K_M | Q8_0 | a .gguf path")
    p.add_argument("--host", default=protocol.DEFAULT_HOST)
    p.add_argument("--port", type=int, default=protocol.DEFAULT_PORT)
    p.add_argument("--temperature", type=float, default=0.3)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--n-ctx", type=int, default=DEFAULT_N_CTX)
    p.add_argument("--n-gpu-layers", type=int, default=-1)
    p.add_argument("--no-flash-attn", action="store_true")
    p.add_argument("--lib-dir", default=None, help="directory that holds llama.dll")
    p.add_argument("--warmup-turns", type=int, default=24)
    p.add_argument("--session-warmup-turns", type=int, default=6,
                   help="warmup turns replayed in each connection's thread")
    p.add_argument("--verbose", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    server = build_server(
        model=args.model, host=args.host, port=args.port,
        temperature=args.temperature, seed=args.seed, n_ctx=args.n_ctx,
        n_gpu_layers=args.n_gpu_layers, flash_attn=not args.no_flash_attn,
        lib_dir=args.lib_dir, warmup_turns=args.warmup_turns, verbose=args.verbose,
        session_warmup_turns=args.session_warmup_turns,
    )
    print("ready - Ctrl+C to stop", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
