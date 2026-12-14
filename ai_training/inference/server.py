"""Low-latency localhost IPC server for Unity (Phase 4) + Phase 5 hot-reload.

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
``{"cmd": "unload"}`` - free the GGUF model + context from CUDA VRAM
``{"cmd": "reload", "model_path": "..."}`` - load a GGUF and warm it up
``{"cmd": "adapt", "bout_path": "..."}`` - the full post-battle pipeline

Every connection gets its own bout session (its own KV cache). The model
weights are loaded **once** and shared by all sessions, and the server warms
the first session at startup, so the first real fight tick has no cold-start
spike.

Phase 5 VRAM handshake
----------------------
On an 8 GB card the GGUF and the QLoRA update cannot both live on the GPU.
The ``adapt`` command therefore

1. unloads the GGUF (freeing the CUDA VRAM),
2. runs ``relabel_bout.py`` + ``adapt_model.py`` as subprocesses,
3. reloads the freshly exported ``Q4_K_M`` and warms it up.

Any ``step`` request that arrives while the swap is in flight is answered
with ``{"ok": false, "error": "adapting"}`` instead of blocking or crashing.

Run::

    D:\\MLops\\.venv\\Scripts\\python.exe -m ai_training.inference.server --model Q4_K_M
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import socketserver
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from ..paths import REPO_ROOT, adapted_dir, user_data_root
from . import protocol
from .engine import (
    DEFAULT_N_CTX,
    Gemma3GGUFEngine,
    release_gpu_memory,
    resolve_model_path,
)

#: Where the Phase 5 pipeline writes its artefacts.
ADAPTED_ROOT = adapted_dir()
ADAPTED_GGUF = ADAPTED_ROOT / "nemesis_gemma3_1b_adapted_q4_k_m.gguf"
REPLAY_MIX = ADAPTED_ROOT / "replay_mix.jsonl"
RELABEL_SUMMARY = ADAPTED_ROOT / "relabel_summary.json"


def _resolve_training_python() -> str:
    """Return a Python interpreter that can run the Phase 5 adaptation stages."""
    if not getattr(sys, "frozen", False):
        return sys.executable
    candidates = [
        REPO_ROOT / ".venv" / "Scripts" / "python.exe",
        user_data_root() / ".venv" / "Scripts" / "python.exe",
    ]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    found = shutil.which("python")
    if found:
        return found
    raise RuntimeError(
        "Adapt AI requires a local Python training environment (.venv); "
        "run NemesisSetup.exe setup first."
    )


class EngineServer(socketserver.ThreadingTCPServer):
    """Threaded TCP server that hands one engine session to each connection."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        address,
        engine_factory: Callable[[Optional[Path]], Gemma3GGUFEngine],
        primed: Optional[Gemma3GGUFEngine] = None,
        verbose: bool = False,
        session_warmup_turns: int = 6,
        model_path: Optional[Path] = None,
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

        #: The GGUF the server currently serves.
        self._model_path = Path(model_path) if model_path else None
        #: Bumped on every unload/reload so stale sessions rebuild themselves.
        self._generation = 0
        #: Serialises the engine operations (a step vs. a model swap).
        self._engine_lock = threading.RLock()
        #: The engines the open connections currently hold.
        self._live_engines: List[Gemma3GGUFEngine] = []
        #: True while an adaptation is running.
        self._adapting = False
        #: The version counter of the adapted models (1 = the first adaptation).
        self._version = 0

    # ------------------------------------------------------------------ engine
    @property
    def model_path(self) -> Optional[Path]:
        return self._model_path

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def adapting(self) -> bool:
        return self._adapting

    def new_engine(self) -> Gemma3GGUFEngine:
        """Build an engine for the currently served model."""
        with self._primed_lock:
            if self._primed is not None:
                engine, self._primed = self._primed, None
                return engine
        return self.engine_factory(self._model_path)

    def track_engine(self, engine: Gemma3GGUFEngine) -> None:
        """Remember a session engine so a model swap can close it."""
        with self._engine_lock:
            self._live_engines = [e for e in self._live_engines if e is not engine]
            self._live_engines.append(engine)

    def untrack_engine(self, engine: Gemma3GGUFEngine) -> None:
        with self._engine_lock:
            self._live_engines = [e for e in self._live_engines if e is not engine]

    # ----------------------------------------------------------------- unload
    def unload(self) -> Dict[str, Any]:
        """Free every engine context and the GGUF model from CUDA VRAM.

        The sessions rebuild their engine on their next request, so an open
        Unity connection survives the swap.
        """
        with self._engine_lock:
            primed = self._primed
            self._primed = None
            if primed is not None:
                primed.close()
            for engine in list(self._live_engines):
                engine.close()
            self._live_engines.clear()
            freed = release_gpu_memory()
            self._generation += 1
        return {
            "ok": True,
            "loaded": False,
            "models_freed": freed,
            "generation": self._generation,
        }

    # ----------------------------------------------------------------- reload
    def reload(self, model_path: Optional[str] = None) -> Dict[str, Any]:
        """Load a GGUF (the adapted one by default) and warm it up."""
        target = self._resolve_reload_target(model_path)
        with self._engine_lock:
            primed = self._primed
            self._primed = None
            if primed is not None:
                primed.close()
            for engine in list(self._live_engines):
                engine.close()
            self._live_engines.clear()
            release_gpu_memory()
            self._generation += 1

            t0 = time.perf_counter()
            engine = self.engine_factory(target)
            self._model_path = target
            try:
                engine.warmup(8)
            except Exception:
                engine.close()
                raise
            warmup_ms = (time.perf_counter() - t0) * 1000.0
            self._primed = engine
        return {
            "ok": True,
            "loaded": True,
            "model_path": str(target),
            "warmup_ms": round(warmup_ms, 2),
            "generation": self._generation,
        }

    def _resolve_reload_target(self, model_path: Optional[str]) -> Path:
        """The GGUF a ``reload`` should load."""
        if model_path:
            target = Path(model_path)
            if not target.exists():
                raise FileNotFoundError(f"model not found: {target}")
            return target
        # Default: the adapted model when it exists, else the served one.
        if ADAPTED_GGUF.exists():
            return ADAPTED_GGUF
        if self._model_path is not None and Path(self._model_path).exists():
            return Path(self._model_path)
        raise FileNotFoundError(
            f"no model to reload - neither {ADAPTED_GGUF} nor the served model exists"
        )

    # ------------------------------------------------------------------ adapt
    def adapt(self, bout_path: str) -> Dict[str, Any]:
        """Run the whole post-battle pipeline and reload the new model.

        The GGUF is unloaded first (the 8 GB card cannot hold the GGUF and the
        QLoRA update at the same time), then the two Python stages run as
        subprocesses, then the freshly exported ``Q4_K_M`` is loaded back.
        """
        bout = Path(bout_path)
        if not bout.exists():
            raise FileNotFoundError(f"bout not found: {bout}")

        t0 = time.time()
        with self._engine_lock:
            if self._adapting:
                return {"ok": False, "error": "adapting"}
            self._adapting = True

        try:
            train_py = _resolve_training_python()

            # 1. Free the VRAM.
            self.unload()

            # 2. Relabel the bout into the replay mix.
            relabel_seconds = self._run_stage(
                [
                    train_py,
                    "-m",
                    "ai_training.adaptive.relabel_bout",
                    "--bout",
                    str(bout),
                    "--out",
                    str(REPLAY_MIX),
                    "--summary",
                    str(RELABEL_SUMMARY),
                ],
                "relabel",
            )

            # 3. The bounded QLoRA update. It runs in its own process so the
            #    torch training state is released before the export stage
            #    merges the 2 GB BF16 checkpoint on the CPU.
            train_seconds = self._run_stage(
                [
                    train_py,
                    "-m",
                    "ai_training.adaptive.adapt_model",
                    "--stage",
                    "train",
                    "--replay",
                    str(REPLAY_MIX),
                    "--out-adapter",
                    str(ADAPTED_ROOT / "latest_adapter"),
                    "--out-gguf",
                    str(ADAPTED_GGUF),
                ],
                "adapt/train",
            )

            # 4. Merge + Q4_K_M export, in a fresh process.
            export_seconds = self._run_stage(
                [
                    train_py,
                    "-m",
                    "ai_training.adaptive.adapt_model",
                    "--stage",
                    "export",
                    "--out-adapter",
                    str(ADAPTED_ROOT / "latest_adapter"),
                    "--out-gguf",
                    str(ADAPTED_GGUF),
                ],
                "adapt/export",
            )

            # 5. Load the new model back into the GPU.
            reload_result = self.reload(str(ADAPTED_GGUF))

            self._version += 1
            total_s = round(time.time() - t0, 1)

            turns_relabeled = 0
            turns_total = 0
            if RELABEL_SUMMARY.exists():
                try:
                    summary = json.loads(RELABEL_SUMMARY.read_text(encoding="utf-8"))
                    turns_relabeled = int(summary.get("turns_relabeled", 0))
                    turns_total = int(summary.get("turns_total", 0))
                except (OSError, json.JSONDecodeError):
                    pass

            return {
                "ok": True,
                "version": self._version,
                "turns_relabeled": turns_relabeled,
                "turns_total": turns_total,
                "total_s": total_s,
                "relabel_s": relabel_seconds,
                "train_s": train_seconds,
                "export_s": export_seconds,
                "model_path": str(ADAPTED_GGUF),
                "warmup_ms": reload_result.get("warmup_ms", 0.0),
                "loaded": True,
            }
        except Exception as exc:
            return {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "total_s": round(time.time() - t0, 1),
            }
        finally:
            with self._engine_lock:
                self._adapting = False

    def _run_stage(self, command: List[str], name: str) -> float:
        """Run one pipeline stage as a subprocess and return its wall time."""
        print(f"[adapt] $ {' '.join(command)}", flush=True)
        t0 = time.time()
        env = dict(os.environ)
        py_paths = [str(REPO_ROOT), str(REPO_ROOT / "boxing_sim")]
        existing_pp = env.get("PYTHONPATH", "")
        if existing_pp:
            py_paths.append(existing_pp)
        env["PYTHONPATH"] = os.pathsep.join(py_paths)
        result = subprocess.run(
            command,
            cwd=str(REPO_ROOT) if REPO_ROOT.exists() else None,
            env=env,
            capture_output=True,
            text=True,
        )
        seconds = round(time.time() - t0, 1)
        if result.stdout:
            print(result.stdout, flush=True)
        if result.returncode != 0:
            print(result.stderr, flush=True)
            raise RuntimeError(
                f"the {name} stage failed with exit code {result.returncode}"
            )
        if result.stderr:
            print(result.stderr, flush=True)
        return seconds

    def handle_request(
        self,
        engine: Optional[Gemma3GGUFEngine],
        request: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Execute one decoded request and return the response payload."""
        command = request.get("cmd")
        self.requests += 1
        if command == protocol.CMD_HEALTH:
            payload = engine.health() if engine is not None else {}
            payload.update(
                {
                    "uptime_seconds": round(time.time() - self.started_at, 1),
                    "requests": self.requests,
                    "steps": self.steps,
                    "port": self.server_address[1],
                    "loaded": self._model_path is not None and not self._adapting,
                    "model_path": str(self._model_path) if self._model_path else "",
                    "adapting": self._adapting,
                    "version": self._version,
                }
            )
            return protocol.ok(**payload)
        if command == protocol.CMD_PING:
            return protocol.ok(pong=True)
        if command == protocol.CMD_UNLOAD:
            return protocol.ok(**self.unload())
        if command == protocol.CMD_RELOAD:
            path = protocol.parse_reload(request)
            return protocol.ok(**self.reload(path))
        if command == protocol.CMD_ADAPT:
            bout_path = protocol.parse_adapt(request)
            return self.adapt(bout_path)
        if command == protocol.CMD_RESET:
            if engine is None:
                raise RuntimeError("no engine for this connection")
            style = protocol.parse_reset(request)
            result = engine.reset(style)
            return protocol.ok(**result)
        if command == protocol.CMD_STEP:
            if self._adapting:
                # The model is being swapped: say so instead of blocking.
                return protocol.error("adapting")
            if engine is None:
                raise RuntimeError("no engine for this connection")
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

                    # A model swap invalidates the session engine: rebuild it.
                    if engine is not None and engine.generation != server.generation:
                        engine.close()
                        server.untrack_engine(engine)
                        engine = None

                    if engine is None and request.get("cmd") not in (
                        protocol.CMD_PING,
                        protocol.CMD_UNLOAD,
                        protocol.CMD_RELOAD,
                        protocol.CMD_ADAPT,
                        protocol.CMD_SHUTDOWN,
                    ):
                        engine = server.new_engine()
                        engine.generation = server.generation
                        server.track_engine(engine)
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
                server.untrack_engine(engine)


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

    def factory(target: Optional[Path] = None) -> Gemma3GGUFEngine:
        return Gemma3GGUFEngine(
            target if target is not None else path,
            n_ctx=n_ctx, n_gpu_layers=n_gpu_layers, flash_attn=flash_attn,
            temperature=temperature, seed=seed, lib_dir=lib_dir, verbose=verbose,
        )

    primed = factory(path)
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
        session_warmup_turns=session_warmup_turns, model_path=path,
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="Q4_K_M", help="Q4_K_M | Q8_0 | a .gguf path")
    p.add_argument("--host", default=os.environ.get("NEMESIS_HOST", protocol.DEFAULT_HOST))
    p.add_argument("--port", type=int, default=int(os.environ.get("NEMESIS_PORT", str(protocol.DEFAULT_PORT))))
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
