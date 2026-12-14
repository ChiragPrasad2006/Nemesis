"""All-in-one portable setup & game launcher for Nemesis.

When run on a fresh computer (directly via Python or compiled into
``NemesisSetup.exe`` / ``Nemesis-Full-Setup.exe``):

1. Detects hardware (NVIDIA CUDA / Vulkan GPU / CPU).
2. Ensures the Unity Windows player ``Nemesis.exe`` is present (unpacking,
   downloading from release mirror, or building via Unity if installed).
3. Downloads the Gemma 3 1B GGUF weights, vocab map, and QLoRA adapter from
   ``https://huggingface.co/Kami0867/nemesis-gemma3-1b-boxing``.
4. Downloads the matching ``llama.cpp`` ``b13075`` runtime DLLs (+ converter).
5. Sets up the local ``.venv`` with PyTorch + QLoRA packages so in-game
   **Adapt AI (Phase 5)** works out of the box.
6. Starts the local Gemma 3 1B TCP inference server, waits until warm, and
   launches the game comfortably, shutting down the server cleanly on exit.
"""
from __future__ import annotations

import argparse
import atexit
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai_training.paths import (  # noqa: E402
    DEFAULT_HF_REPO,
    REPO_ROOT as RESOLVED_REPO_ROOT,
    adapted_dir,
    gguf_dir,
    models_root,
    user_data_root,
)
from ai_training.setup_runtime import (  # noqa: E402
    detect_hardware,
    ensure_base_model_for_adapt,
    ensure_hf_models,
    ensure_llama_runtime,
    ensure_python_env,
    ensure_unity_player,
    ensure_workspace_sources,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Nemesis Setup & Launcher")
    p.add_argument("--smoke", action="store_true", help="Run automated Phase 7 smoke playtest")
    p.add_argument("--setup-only", action="store_true", help="Complete all setup/downloads and exit")
    p.add_argument("--quant", choices=("q4_k_m", "q8_0"), default="q4_k_m")
    p.add_argument("--repo", default=DEFAULT_HF_REPO)
    p.add_argument("--port", type=int, default=0, help="TCP port (default: 5055 or free port)")
    p.add_argument("--skip-adapt-setup", action="store_true", help="Skip PyTorch/QLoRA .venv install")
    p.add_argument("--non-interactive", action="store_true", help="Do not prompt for input")
    return p.parse_args()


def _tcp_request(host: str, port: int, cmd: str, timeout: float = 2.0) -> Optional[dict]:
    try:
        with socket.create_connection((host, port), timeout=timeout) as sock:
            sock.settimeout(timeout)
            sock.sendall((json.dumps({"cmd": cmd}) + "\n").encode("utf-8"))
            buf = bytearray()
            while b"\n" not in buf:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                buf.extend(chunk)
            if not buf:
                return None
            return json.loads(buf.split(b"\n", 1)[0].decode("utf-8"))
    except Exception:
        return None


def _is_port_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        try:
            probe.bind((host, port))
            return True
        except OSError:
            return False


def _pick_port(preferred: int = 5055) -> tuple[int, bool]:
    """Return ``(port, already_running_nemesis_server)``."""
    health = _tcp_request("127.0.0.1", preferred, "health", timeout=0.5)
    if health and health.get("ok") and health.get("loaded"):
        return preferred, True
    if _is_port_free("127.0.0.1", preferred):
        return preferred, False
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1]), False


def _choose_model_path(downloaded: dict, quant: str) -> Path:
    adapted_gguf = adapted_dir() / "nemesis_gemma3_1b_adapted_q4_k_m.gguf"
    if quant == "q4_k_m" and adapted_gguf.exists():
        return adapted_gguf
    return Path(downloaded[quant])


def _resolve_logs_dir() -> Path:
    candidate = RESOLVED_REPO_ROOT / "Logs"
    try:
        candidate.mkdir(parents=True, exist_ok=True)
        return candidate
    except OSError:
        fallback = user_data_root() / "Logs"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


def _launch_server_subprocess(
    python_exe: Path,
    model_path: Path,
    llama_dir: Path,
    port: int,
    logs_dir: Path,
) -> subprocess.Popen:
    env = dict(os.environ)
    env["NEMESIS_LLAMA_DIR"] = str(llama_dir)
    env["NEMESIS_MODELS_DIR"] = str(models_root())
    env["NEMESIS_GGUF_DIR"] = str(gguf_dir())
    env["NEMESIS_ADAPTED_DIR"] = str(adapted_dir())
    env["NEMESIS_REPO_ROOT"] = str(RESOLVED_REPO_ROOT)

    stdout_log = (logs_dir / "nemesis-server.log").open("w", encoding="utf-8")
    stderr_log = (logs_dir / "nemesis-server.err").open("w", encoding="utf-8")
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    cmd = [
        str(python_exe),
        "-m",
        "ai_training.inference.server",
        "--model",
        str(model_path),
        "--port",
        str(port),
        "--lib-dir",
        str(llama_dir),
    ]
    return subprocess.Popen(
        cmd,
        cwd=str(RESOLVED_REPO_ROOT),
        env=env,
        stdout=stdout_log,
        stderr=stderr_log,
        creationflags=flags,
    )


def main() -> int:
    args = parse_args()
    print("=" * 60, flush=True)
    print("  NEMESIS - AI Boxing Arena Setup & Launcher", flush=True)
    print("=" * 60, flush=True)

    hw = detect_hardware()
    print(
        f"[hw] CPU threads={hw.cpu_count} | RAM={hw.ram_gb:.1f} GB | "
        f"Accelerator={hw.gpu_name} | llama.cpp={hw.llama_variant}",
        flush=True,
    )

    ensure_workspace_sources()
    player_exe = ensure_unity_player()
    llama_dir = ensure_llama_runtime(hw=hw, include_converter=not args.skip_adapt_setup)
    downloaded = ensure_hf_models(
        repo_id=args.repo,
        quant=args.quant,
        include_adapter=not args.skip_adapt_setup,
    )
    venv_py = ensure_python_env(
        hw=hw,
        install_adapt_deps=not args.skip_adapt_setup,
    )
    if not args.skip_adapt_setup:
        ensure_base_model_for_adapt(venv_py, non_interactive=args.non_interactive)

    model_path = _choose_model_path(downloaded, args.quant)
    print(f"[ready] model={model_path.name}", flush=True)

    if args.setup_only:
        print("[setup] All setup tasks completed successfully.", flush=True)
        return 0

    preferred_port = args.port or int(os.environ.get("NEMESIS_PORT", "5055"))
    port, already_up = _pick_port(preferred_port)
    logs_dir = _resolve_logs_dir()
    server_proc: Optional[subprocess.Popen] = None
    in_proc_server = None

    def _cleanup() -> None:
        if server_proc is not None and server_proc.poll() is None:
            _tcp_request("127.0.0.1", port, "shutdown", timeout=2.0)
            try:
                server_proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                server_proc.kill()
            print("[launcher] Stopped AI inference server.", flush=True)
        if in_proc_server is not None:
            try:
                in_proc_server.shutdown()
                in_proc_server.server_close()
            except Exception:
                pass

    atexit.register(_cleanup)
    for sig_name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            signal.signal(sig, lambda *_: sys.exit(0))

    if already_up:
        print(f"[server] Reusing healthy AI server on 127.0.0.1:{port}", flush=True)
    else:
        print(f"[server] Starting Gemma 3 1B server on 127.0.0.1:{port}...", flush=True)
        if venv_py is not None and (RESOLVED_REPO_ROOT / "ai_training").exists():
            server_proc = _launch_server_subprocess(venv_py, model_path, llama_dir, port, logs_dir)
            deadline = time.monotonic() + 90.0
            health = None
            while time.monotonic() < deadline:
                if server_proc.poll() is not None:
                    err_path = logs_dir / "nemesis-server.err"
                    err_tail = err_path.read_text(encoding="utf-8", errors="replace")[-1200:] if err_path.exists() else ""
                    raise RuntimeError(f"AI server exited early (code {server_proc.returncode}).\n{err_tail}")
                health = _tcp_request("127.0.0.1", port, "health", timeout=2.0)
                if health and health.get("ok") and health.get("loaded"):
                    break
                time.sleep(0.3)
            if not (health and health.get("ok") and health.get("loaded")):
                raise RuntimeError(f"AI health check timed out on 127.0.0.1:{port}")
        else:
            from ai_training.inference.server import build_server

            in_proc_server = build_server(
                model=str(model_path),
                host="127.0.0.1",
                port=port,
                lib_dir=str(llama_dir),
            )
            in_proc_server.serve_in_thread()
            health = _tcp_request("127.0.0.1", port, "health", timeout=2.0)

        print(f"[server] AI ready ({health.get('quantization', args.quant)}, devices={health.get('devices', [])})", flush=True)

    timeout_ms = "120" if hw.llama_variant.startswith("cuda") else "240"
    game_cmd = [
        str(player_exe),
        "-nemesisHost",
        "127.0.0.1",
        "-nemesisPort",
        str(port),
        "-nemesisTimeoutMs",
        timeout_ms,
    ]
    smoke_log = logs_dir / "phase7-player.log"
    if args.smoke:
        game_cmd.extend([
            "-nemesisSmoke",
            "-screen-fullscreen",
            "0",
            "-screen-width",
            "1280",
            "-screen-height",
            "720",
            "-logFile",
            str(smoke_log),
        ])

    print(f"[game] Launching {player_exe.name}...", flush=True)
    player_proc = subprocess.run(game_cmd, cwd=str(player_exe.parent), check=False)
    if player_proc.returncode != 0:
        raise RuntimeError(f"Player exited with code {player_proc.returncode}")

    if args.smoke:
        text = smoke_log.read_text(encoding="utf-8", errors="replace") if smoke_log.exists() else ""
        lines = [line for line in text.splitlines() if "NEMESIS_SMOKE PASS" in line]
        if not lines:
            raise RuntimeError(f"Smoke test failed. Inspect {smoke_log}")
        print(lines[-1], flush=True)

    return 0


if __name__ == "__main__":
    exit_code = 0
    try:
        exit_code = main()
    except KeyboardInterrupt:
        exit_code = 130
    except Exception as exc:
        print(f"\n[error] {exc}", file=sys.stderr, flush=True)
        exit_code = 1
        if "--non-interactive" not in sys.argv and "--smoke" not in sys.argv and sys.stdin and sys.stdin.isatty():
            try:
                input("\nPress Enter to close...")
            except EOFError:
                pass
    sys.exit(exit_code)
