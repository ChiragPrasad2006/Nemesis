"""Part D - real latency + closed-loop quality benchmarks for Phase 3.

Run with::

    D:\\MLops\\.venv\\Scripts\\python.exe -m ai_training.inference.bench_phase3

Sections
--------
1. **Engine latency** (Unity closed): warmed-up single-decision latency - mean,
   p50, p95, p99 over 500 consecutive incremental turns, including the
   header-preserving chunk evictions, for ``Q4_K_M`` and ``Q8_0``. Peak VRAM is
   sampled with ``nvidia-smi`` during the run.
2. **TCP round trip**: the same measurement end-to-end through the localhost
   server (``client -> server -> client``) over 200 turns, so the network +
   inference budget Unity will see is known exactly.
3. **Closed loop**: the quantised engine plugged into ``boxing_sim`` over the
   Phase 1/2 grid (10 Blue archetypes x 4 Red styles, seed 20240, 160 bouts).

Results go to ``ai_training/results/phase3_benchmarks.json`` and
``ai_training/results/phase3_report.md``.
"""
from __future__ import annotations

import argparse
import json
import socket
import statistics
import subprocess
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from ..gemma3_qlora.config import EvalConfig
from ..paths import RESULTS_DIR, ensure_boxing_sim_on_path

ensure_boxing_sim_on_path()

from boxing_sim.actions import STAMINA_GATED  # noqa: E402
from boxing_sim.policies.blue import ARCHETYPES  # noqa: E402
from boxing_sim.policies.red import RED_STYLES  # noqa: E402
from boxing_sim.sim import Bout, TICKS_PER_ROUND, TurnRecord  # noqa: E402
from boxing_sim.vocab import ID_TO_SYMBOL  # noqa: E402

from . import protocol  # noqa: E402
from .engine import (  # noqa: E402
    DEFAULT_N_CTX,
    Gemma3GGUFEngine,
    available_models,
    resolve_model_path,
)

RESULT_JSON = RESULTS_DIR / "phase3_benchmarks.json"
RESULT_MD = RESULTS_DIR / "phase3_report.md"
PHASE2_JSON = RESULTS_DIR / "phase2_comparison.json"

DIST = ("D_CLINCH", "D_CLOSE", "D_MID", "D_FAR")
RING = ("R_CENTER", "R_RED_ROPE", "R_BLUE_ROPE", "R_RED_CORNER")
ANGLE = ("ANG_ALIGNED", "ANG_B_FLANK_L", "ANG_B_FLANK_R", "ANG_CUT_L")
STAM = ("RS_HIGH", "RS_MID", "RS_LOW")
STATUS = ("ST_NEUTRAL", "ST_RED_CHAIN", "ST_BLUE_GASSED", "ST_BLUE_WINDUP")
HP = ("HP_EVEN", "HP_RED_LEAD", "HP_BLUE_LEAD", "HP_RED_CRIT")
CLOCK = ("CLK_EARLY", "CLK_MID", "CLK_LATE", "CLK_FINAL_LATE")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quants", nargs="*", default=["Q4_K_M", "Q8_0"])
    p.add_argument("--turns", type=int, default=500)
    p.add_argument("--tcp-turns", type=int, default=200)
    p.add_argument("--bouts", type=int, default=160)
    p.add_argument("--temperature", type=float, default=0.3)
    p.add_argument("--seed", type=int, default=20240)
    p.add_argument("--n-ctx", type=int, default=DEFAULT_N_CTX)
    p.add_argument("--skip-latency", action="store_true")
    p.add_argument("--skip-tcp", action="store_true")
    p.add_argument("--skip-closed-loop", action="store_true")
    p.add_argument("--out", default=str(RESULT_JSON))
    p.add_argument("--report", default=str(RESULT_MD))
    return p.parse_args()


# --------------------------------------------------------------------- helpers
def _gpu_memory_used_mb() -> Optional[float]:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout.strip().splitlines()
        return float(out[0].strip())
    except Exception:  # pragma: no cover - nvidia-smi missing
        return None


class VramSampler(threading.Thread):
    """Sample ``nvidia-smi`` in the background and keep the peak."""

    def __init__(self, interval: float = 0.1, baseline_mb: Optional[float] = None):
        super().__init__(daemon=True)
        self.interval = interval
        self.peak_mb: Optional[float] = None
        self.baseline_mb: Optional[float] = baseline_mb
        self._stop_event = threading.Event()

    def run(self) -> None:
        if self.baseline_mb is None:
            self.baseline_mb = _gpu_memory_used_mb()
        while not self._stop_event.is_set():
            used = _gpu_memory_used_mb()
            if used is not None:
                self.peak_mb = used if self.peak_mb is None else max(self.peak_mb, used)
            self._stop_event.wait(self.interval)

    def stop(self) -> Dict[str, Optional[float]]:
        self._stop_event.set()
        self.join(timeout=5)
        return {
            "baseline_mb": self.baseline_mb,
            "peak_mb": self.peak_mb,
            "delta_mb": (
                None if self.peak_mb is None or self.baseline_mb is None
                else round(self.peak_mb - self.baseline_mb, 1)
            ),
        }


def percentiles(values: Sequence[float]) -> Dict[str, float]:
    if not values:
        return {}
    ordered = sorted(values)

    def pick(fraction: float) -> float:
        index = min(len(ordered) - 1, max(0, int(round(fraction * (len(ordered) - 1)))))
        return ordered[index]

    return {
        "count": len(ordered),
        "mean": round(statistics.fmean(ordered), 4),
        "std": round(statistics.pstdev(ordered), 4) if len(ordered) > 1 else 0.0,
        "min": round(ordered[0], 4),
        "p50": round(pick(0.50), 4),
        "p95": round(pick(0.95), 4),
        "p99": round(pick(0.99), 4),
        "max": round(ordered[-1], 4),
    }


def synth_obs(index: int) -> List[str]:
    return [
        DIST[index % len(DIST)],
        RING[index % len(RING)],
        ANGLE[index % len(ANGLE)],
        STAM[index % len(STAM)],
        STATUS[index % len(STATUS)],
        HP[index % len(HP)],
        CLOCK[index % len(CLOCK)],
    ]


# --------------------------------------------------------------- 1. latency
def bench_engine_latency(
    engine: Gemma3GGUFEngine,
    turns: int,
    temperature: float,
    idle_vram_mb: Optional[float] = None,
) -> Dict[str, object]:
    """Warmed-up single-decision latency over ``turns`` incremental turns."""
    engine.temperature = temperature
    warm = engine.warmup(12)
    engine.reset("STYLE_ADAPTIVE")

    sampler = VramSampler(baseline_mb=idle_vram_mb)
    sampler.start()
    latencies: List[float] = []
    ctx_lengths: List[int] = []
    previous_blue = "N_IDL"
    evictions_before = engine.health()["evictions"]
    t0 = time.perf_counter()
    for index in range(turns):
        result = engine.step(prev_blue_act=previous_blue, obs=synth_obs(index))
        latencies.append(result.latency_ms)
        ctx_lengths.append(result.ctx_len)
        previous_blue = result.action
    wall = time.perf_counter() - t0
    vram = sampler.stop()
    health = engine.health()

    return {
        "quantization": engine.quantization,
        "model_path": str(engine.model_path),
        "turns": turns,
        "temperature": temperature,
        "latency_ms": percentiles(latencies),
        "wall_seconds": round(wall, 2),
        "ctx_min": min(ctx_lengths),
        "ctx_max": max(ctx_lengths),
        "ctx_peak": health["ctx_peak"],
        "evictions": health["evictions"] - evictions_before,
        "vram": vram,
        "warmup": warm,
        "model_desc": engine.model_desc,
    }


# ------------------------------------------------------------------- 2. TCP
def _free_port(host: str = protocol.DEFAULT_HOST) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def bench_tcp_roundtrip(
    quant: str, turns: int, temperature: float, n_ctx: int
) -> Dict[str, object]:
    """End-to-end ``client -> server -> client`` latency over ``turns`` steps."""
    from .server import build_server

    port = _free_port()
    server = build_server(
        model=quant, port=port, temperature=temperature, n_ctx=n_ctx, seed=7,
        warmup_turns=8, quiet=True,
    )
    server.serve_in_thread()
    host, bound_port = server.server_address[0], server.server_address[1]
    latencies: List[float] = []
    steps = 0
    health: Dict[str, object] = {}
    try:
        with socket.create_connection((host, bound_port), timeout=10) as sock:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            stream = sock.makefile("rwb")

            def call(payload: Dict[str, object]) -> Dict[str, object]:
                stream.write(protocol.encode(payload))
                stream.flush()
                line = stream.readline()
                if not line:
                    raise RuntimeError("server closed the connection")
                return protocol.decode(line)

            health = call({"cmd": "health"})
            call({"cmd": "reset", "red_style": "STYLE_ADAPTIVE"})
            previous_blue = "N_IDL"
            for index in range(turns):
                request = {
                    "cmd": "step",
                    "prev_blue_act": previous_blue,
                    "obs": synth_obs(index),
                    "red_stam": synth_obs(index)[3],
                    "temperature": temperature,
                }
                t0 = time.perf_counter()
                response = call(request)
                latencies.append((time.perf_counter() - t0) * 1000.0)
                if not response.get("ok"):
                    raise RuntimeError(f"step failed: {response}")
                previous_blue = response["action"]
                steps += 1
    finally:
        server.shutdown()
        server.server_close()

    return {
        "quantization": quant,
        "port": bound_port,
        "turns": steps,
        "roundtrip_ms": percentiles(latencies),
        "server_health": {
            key: health.get(key) for key in
            ("model_path", "quantization", "warm", "n_ctx", "backend")
        },
    }


# ----------------------------------------------------------- 3. closed loop
def summarise_closed_loop(
    results: List[Dict[str, object]],
    illegal_proposed: int,
    rs_low_decisions: int,
    temperature: float,
    t0: float,
) -> Dict[str, object]:
    """The Phase 2 closed-loop metrics, without importing torch.

    This mirrors ``ai_training.eval_gemma3._summarise_closed_loop`` exactly, but
    keeps the benchmark process free of torch: llama.cpp links ``libomp.dll``
    and torch links ``libiomp5md.dll``, and loading both OpenMP runtimes aborts
    the process with ``OMP: Error #15``.
    """
    from boxing_sim.actions import CLEAN_BEATS

    wins = sum(1 for r in results if r["red_win"])
    by_style: Dict[str, Dict[str, float]] = {}
    for style in RED_STYLES:
        subset = [r for r in results if r["red_style"] == style]
        by_style[style] = {
            "bouts": len(subset),
            "red_win_rate": sum(1 for r in subset if r["red_win"]) / max(1, len(subset)),
        }

    def counter_accuracy(records, low: int, high: int) -> Tuple[float, int]:
        turns = hits = 0
        for rec in records:
            if not (low <= rec.turn <= high):
                continue
            turns += 1
            if rec.red_action in CLEAN_BEATS.get(rec.blue_action, set()):
                hits += 1
        return (hits / turns if turns else 0.0), turns

    adaptive_records = []
    for entry in results:
        if entry["red_style"] == "STYLE_ADAPTIVE":
            adaptive_records.extend(entry["records"])
    early_acc, early_turns = counter_accuracy(adaptive_records, 0, 10)
    late_acc, late_turns = counter_accuracy(adaptive_records, 20, 41)

    illegal_committed = 0
    rs_low_turns = 0
    for entry in results:
        for rec in entry["records"]:
            if rec.obs_tokens[3] == "RS_LOW":
                rs_low_turns += 1
                if rec.red_action in STAMINA_GATED:
                    illegal_committed += 1

    return {
        "bouts": len(results),
        "red_win_rate": wins / len(results) if results else 0.0,
        "red_wins": wins,
        "ko_bouts": sum(1 for r in results if r["ko"]),
        "avg_turns": sum(r["turns"] for r in results) / max(1, len(results)),
        "by_style": by_style,
        "adaptive_counter_accuracy_turns_0_10": early_acc,
        "adaptive_counter_accuracy_turns_20_41": late_acc,
        "adaptive_counter_accuracy_lift": late_acc - early_acc,
        "adaptive_turns_0_10": early_turns,
        "adaptive_turns_20_41": late_turns,
        "illegal_gated_committed": illegal_committed,
        "rs_low_turns": rs_low_turns,
        "illegal_gated_committed_rate": illegal_committed / max(1, rs_low_turns),
        "illegal_gated_proposed": illegal_proposed,
        "rs_low_decisions": rs_low_decisions,
        "illegal_gated_proposed_rate": illegal_proposed / max(1, rs_low_decisions),
        "temperature": temperature,
        "wall_seconds": round(time.time() - t0, 1),
    }


def run_closed_loop(
    engine: Gemma3GGUFEngine, bouts: int, temperature: float, seed: int
) -> Dict[str, object]:
    """The quantised engine as a live Red policy over the Phase 1/2 bout grid."""
    engine.temperature = temperature
    results: List[Dict[str, object]] = []
    illegal_proposed = 0
    rs_low_decisions = 0
    t0 = time.time()

    for index in range(bouts):
        archetype = ARCHETYPES[index % len(ARCHETYPES)]
        style = RED_STYLES[(index // len(ARCHETYPES)) % len(RED_STYLES)]
        bout_seed = seed + index * 17
        bout = Bout(index, archetype, style, bout_seed)
        engine.reset(style)
        bout.red_policy = engine

        ko = False
        winner_red = False
        for round_no in range(1, 4):
            if ko:
                break
            bout.blue.round_reset(-0.8)
            bout.red.round_reset(0.8)
            if round_no > 1:
                engine.new_round(style)
            for tick in range(TICKS_PER_ROUND):
                ticks_left = TICKS_PER_ROUND - tick
                turn = len(bout.turns)
                obs = bout.observation(round_no, turn, ticks_left)
                previous_blue = bout.blue_history[-1] if bout.blue_history else "N_IDL"

                b_was_windup = bout.blue.windup is not None
                r_was_windup = bout.red.windup is not None
                result = engine.step(
                    prev_blue_act=previous_blue,
                    obs=[
                        obs.dist, obs.ring, obs.angle, obs.red_stamina,
                        obs.status, obs.hp_diff, obs.clock,
                    ],
                    temperature=temperature,
                )
                blue_action = bout.blue_policy.decide(obs)
                red_action = result.action

                if obs.red_stamina == "RS_LOW":
                    rs_low_decisions += 1
                    if red_action in STAMINA_GATED:
                        illegal_proposed += 1

                bout._face_off()
                from boxing_sim.resolution import resolve_turn

                events = resolve_turn(bout.blue, bout.red, blue_action, red_action, bout.rng)
                resolved_blue = "N_IDL" if b_was_windup else events.resolved_blue
                resolved_red = "N_IDL" if r_was_windup else events.resolved_red

                bout.turns.append(
                    TurnRecord(
                        obs_tokens=(
                            obs.dist, obs.ring, obs.angle, obs.red_stamina,
                            obs.status, obs.hp_diff, obs.clock,
                        ),
                        red_action=resolved_red,
                        blue_action=resolved_blue,
                        round_no=round_no,
                        turn=turn,
                        red_stamina_before=bout.red.stamina,
                        blue_stamina_before=bout.blue.stamina,
                        red_prediction=None,
                    )
                )
                bout.blue_history.append(resolved_blue)
                bout.red_history.append(resolved_red)

                if bout.blue.hp <= 0.0:
                    ko, winner_red = True, True
                    break
                if bout.red.hp <= 0.0:
                    ko, winner_red = True, False
                    break
        if not ko:
            winner_red = bout.red.hp > bout.blue.hp

        results.append(
            {
                "bout_id": index,
                "blue_archetype": archetype,
                "red_style": style,
                "red_win": bool(winner_red),
                "ko": ko,
                "turns": len(bout.turns),
                "red_hp": bout.red.hp,
                "blue_hp": bout.blue.hp,
                "records": bout.turns,
            }
        )
        if (index + 1) % 20 == 0:
            wins = sum(1 for r in results if r["red_win"])
            print(
                f"    bout {index + 1}/{bouts} | win rate {wins / len(results):.4f} "
                f"| {time.time() - t0:.0f}s",
                flush=True,
            )

    summary = summarise_closed_loop(
        results, illegal_proposed, rs_low_decisions, temperature, t0
    )
    summary["quantization"] = engine.quantization
    return summary


# ------------------------------------------------------------------- report
def _fmt(value, digits: int = 2) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, (int, float)):
        return f"{value:.{digits}f}"
    return str(value)


def _reference() -> Dict[str, object]:
    try:
        payload = json.loads(PHASE2_JSON.read_text(encoding="utf-8"))
        return payload.get("closed_loop", {}) or {}
    except (OSError, json.JSONDecodeError):
        return {}


def write_report(results: Dict[str, object], path: Path) -> None:
    cfg = EvalConfig()
    reference = results.get("reference_phase2_closed_loop", {}) or {}
    latency = results.get("engine_latency", {}) or {}
    tcp = results.get("tcp_roundtrip", {}) or {}
    closed = results.get("closed_loop", {}) or {}

    lines = [
        "# Phase 3 - merged GGUF Gemma 3 1B: latency and closed-loop quality",
        "",
        f"Device: {results.get('device', 'n/a')}.  Backend: "
        f"{results.get('backend', 'llama.dll (ctypes)')}.  "
        f"Context: {results.get('n_ctx', 'n/a')} tokens, 380-token window, "
        "header-preserving 9-token chunk eviction.",
        "",
        "## Merge parity gate (Part A)",
        "",
    ]
    parity = results.get("merge_parity", {}) or {}
    if parity:
        lines += [
            "| Check | Value | Pass |",
            "|---|---|---|",
            f"| `<unused0..62>` embedding rows changed | "
            f"{parity.get('unused_rows_changed')}/{parity.get('unused_rows_total')} | "
            f"{parity.get('unused_rows_changed') == parity.get('unused_rows_total')} |",
            "| Control text tokens L2 delta | "
            + ", ".join(
                f"{name} {value}"
                for name, value in (parity.get("control_token_l2") or {}).items()
            )
            + f" | {parity.get('control_tokens_unchanged')} |",
            f"| Top-1 RED_ACT agreement (unmerged vs merged BF16) | "
            f"{_fmt(parity.get('top1_agreement'), 4)} | "
            f"{_fmt(parity.get('top1_agreement'), 4) >= '0.9950'} |",
            f"| Max abs logit diff | {_fmt(parity.get('max_abs_logit_diff'), 5)} | - |",
            "",
        ]
    else:
        lines += ["_not available - run `ai_training.export.merge_gemma3`_", ""]

    lines += ["## Pure engine latency (warmed, Unity closed)", ""]
    if latency:
        lines += [
            "| Quant | mean | p50 | p95 | p99 | max | turns | evictions | ctx range "
            "| peak VRAM |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        rows = []
        for quant, block in latency.items():
            stats = block.get("latency_ms", {})
            vram = block.get("vram", {}) or {}
            rows.append(
                f"| {quant} | {_fmt(stats.get('mean'))} | {_fmt(stats.get('p50'))} | "
                f"{_fmt(stats.get('p95'))} | {_fmt(stats.get('p99'))} | "
                f"{_fmt(stats.get('max'))} | {block.get('turns')} | "
                f"{block.get('evictions')} | {block.get('ctx_min')}-{block.get('ctx_max')} | "
                f"{_fmt(vram.get('peak_mb'), 0)} MB "
                f"({'+' if (vram.get('delta_mb') or 0) >= 0 else ''}"
                f"{_fmt(vram.get('delta_mb'), 0)} vs idle) |"
            )
        lines += rows + [""]
    else:
        lines += ["_skipped_", ""]

    lines += ["## End-to-end TCP round trip (client -> server -> client)", ""]
    if tcp:
        lines += [
            "| Quant | turns | mean | p50 | p95 | p99 | max |",
            "|---|---|---|---|---|---|---|",
        ]
        for quant, block in tcp.items():
            stats = block.get("roundtrip_ms", {})
            lines.append(
                f"| {quant} | {block.get('turns')} | {_fmt(stats.get('mean'))} | "
                f"{_fmt(stats.get('p50'))} | {_fmt(stats.get('p95'))} | "
                f"{_fmt(stats.get('p99'))} | {_fmt(stats.get('max'))} |"
            )
        lines.append("")
    else:
        lines += ["_skipped_", ""]

    lines += [
        "## Closed-loop `boxing_sim` (160 stratified bouts, seed "
        f"{cfg.seed})",
        "",
        "| Metric | Full-Epoch BF16/4-bit PEFT | GGUF Q8_0 | GGUF Q4_K_M |",
        "|---|---|---|---|",
    ]
    q8 = closed.get("Q8_0", {}) or {}
    q4 = closed.get("Q4_K_M", {}) or {}

    def row(name: str, key: str, digits: int = 4) -> str:
        return (
            f"| {name} | {_fmt(reference.get(key), digits)} | "
            f"{_fmt(q8.get(key), digits)} | {_fmt(q4.get(key), digits)} |"
        )

    lines += [
        row("Red win rate (160 bouts)", "red_win_rate"),
        row("KO bouts", "ko_bouts", 0),
        row("Avg turns", "avg_turns", 1),
        row("Adaptive counter acc. (turns 0-10)", "adaptive_counter_accuracy_turns_0_10"),
        row("Adaptive counter acc. (turns 20-41)", "adaptive_counter_accuracy_turns_20_41"),
        row("Adaptive counter lift", "adaptive_counter_accuracy_lift"),
        row("Illegal stamina-gated moves committed", "illegal_gated_committed", 0),
        row("Illegal stamina-gated moves proposed (RS_LOW)", "illegal_gated_proposed", 0),
        "",
        "### Per-style Red win rate",
        "",
        "| Style | Full-Epoch BF16/4-bit PEFT | GGUF Q8_0 | GGUF Q4_K_M |",
        "|---|---|---|---|",
    ]
    for style in ("STYLE_SWARMER", "STYLE_ADAPTIVE", "STYLE_OUTBOXER", "STYLE_COUNTER"):
        def style_rate(block):
            return ((block.get("by_style", {}) or {}).get(style, {}) or {}).get("red_win_rate")

        lines.append(
            f"| {style} | {_fmt(style_rate(reference))} | {_fmt(style_rate(q8))} | "
            f"{_fmt(style_rate(q4))} |"
        )
    lines.append("")

    gguf = results.get("gguf_build", {}) or {}
    if gguf:
        lines += ["## GGUF artefacts", "", "| Quant | File | Size | `<unusedN>` map |",
                  "|---|---|---|---|"]
        for quant, block in (gguf.get("verified", {}) or {}).items():
            lines.append(
                f"| {quant} | {Path(block.get('gguf', '')).name} | "
                f"{_fmt(block.get('size_mb'), 1)} MB | "
                f"{'ok' if block.get('matches_vocab_map') else 'MISMATCH'} |"
            )
        lines.append("")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------- main
def main() -> None:
    args = parse_args()
    models = available_models()
    quants = [q for q in args.quants if q in models]
    if not quants:
        raise SystemExit(
            f"no quantised GGUF found in {models or 'the export dir'} - run "
            "ai_training.export.quantize_gguf first"
        )

    device = subprocess.run(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
        capture_output=True, text=True,
    ).stdout.strip()
    out = Path(args.out)
    previous: Dict[str, object] = {}
    if out.exists():
        try:
            previous = json.loads(out.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            previous = {}

    results: Dict[str, object] = {
        "device": device,
        "backend": "llama.dll (ctypes, CUDA)",
        "n_ctx": args.n_ctx,
        "temperature": args.temperature,
        "seed": args.seed,
        "models": {k: str(v) for k, v in models.items()},
        "reference_phase2_closed_loop": _reference(),
    }
    for key in ("engine_latency", "tcp_roundtrip", "closed_loop"):
        if key in previous:
            results[key] = previous[key]
    parity_path = RESULTS_DIR / "phase3_merge_parity.json"
    if parity_path.exists():
        results["merge_parity"] = json.loads(parity_path.read_text(encoding="utf-8"))
    gguf_path = RESULTS_DIR / "phase3_gguf_build.json"
    if gguf_path.exists():
        results["gguf_build"] = json.loads(gguf_path.read_text(encoding="utf-8"))

    engines: Dict[str, Gemma3GGUFEngine] = {}
    try:
        if not args.skip_latency:
            results["engine_latency"] = {}
            for quant in quants:
                idle_vram = _gpu_memory_used_mb()
                print(f"[latency] {quant}: loading {resolve_model_path(quant)}", flush=True)
                engine = Gemma3GGUFEngine(quant, n_ctx=args.n_ctx, seed=1234)
                engines[quant] = engine
                print(f"  {engine.model_desc}", flush=True)
                block = bench_engine_latency(
                    engine, args.turns, args.temperature, idle_vram_mb=idle_vram
                )
                print(
                    f"  mean {block['latency_ms']['mean']:.3f} ms | "
                    f"p95 {block['latency_ms']['p95']:.3f} | "
                    f"p99 {block['latency_ms']['p99']:.3f} | "
                    f"evictions {block['evictions']} | "
                    f"peak VRAM {block['vram']['peak_mb']} MB",
                    flush=True,
                )
                results["engine_latency"][quant] = block
                engine.close()
                engines.pop(quant, None)

        if not args.skip_tcp:
            results["tcp_roundtrip"] = {}
            for quant in quants:
                print(f"[tcp] {quant}: starting localhost server", flush=True)
                block = bench_tcp_roundtrip(
                    quant, args.tcp_turns, args.temperature, args.n_ctx
                )
                print(
                    f"  round trip mean {block['roundtrip_ms']['mean']:.3f} ms | "
                    f"p95 {block['roundtrip_ms']['p95']:.3f} | "
                    f"p99 {block['roundtrip_ms']['p99']:.3f}",
                    flush=True,
                )
                results["tcp_roundtrip"][quant] = block

        if not args.skip_closed_loop:
            results["closed_loop"] = {}
            for quant in quants:
                print(f"[closed loop] {quant}: {args.bouts} bouts", flush=True)
                engine = engines.get(quant) or Gemma3GGUFEngine(
                    quant, n_ctx=args.n_ctx, seed=args.seed
                )
                engines[quant] = engine
                block = run_closed_loop(engine, args.bouts, args.temperature, args.seed)
                print(
                    f"  win rate {block['red_win_rate']:.4f} | "
                    f"adaptive lift {block['adaptive_counter_accuracy_lift']:+.4f} | "
                    f"illegal committed {block['illegal_gated_committed']} | "
                    f"proposed {block['illegal_gated_proposed']}",
                    flush=True,
                )
                results["closed_loop"][quant] = block
    finally:
        for engine in engines.values():
            engine.close()

    results["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    print(f"wrote {out}", flush=True)
    write_report(results, Path(args.report))
    print(f"wrote {args.report}", flush=True)


if __name__ == "__main__":
    main()
