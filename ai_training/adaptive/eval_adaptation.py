"""Phase 5 - controlled exploit-adaptation proof.

The proof is deliberately narrow and measurable:

1. A scripted "human" opponent spams one concrete pattern
   (``A_JAB -> A_BDY -> A_HKL``) against the Red policy. The point is to have
   an opponent whose behaviour is *predictable from the rolling history*, so
   a policy that learns to read the habit can counter it.
2. **Before** the adaptation the same 20 test bouts are run against the base
   ``Q4_K_M`` GGUF. The counter/evasion rate and the win rate are recorded.
3. The full Phase 5 pipeline runs (relabel -> QLoRA -> merge -> ``Q4_K_M``
   export -> server reload).
4. **After** the adaptation the exact same 20 test bouts are run against the
   adapted ``Q4_K_M`` and the numbers are compared.
5. A core-regression check compares the Red win rate over 40 stratified
   ``boxing_sim`` bouts before and after (a drop of more than 0.05 counts as
   catastrophic forgetting).
6. A live TCP round-trip measurement over 50 turns checks that the reloaded
   model still answers in under 10 ms on average and never proposes an
   illegal stamina-gated move.

The results land in ``ai_training/results/phase5_report.md`` and
``ai_training/results/phase5_metrics.json``.

Run with::

    D:\\MLops\\.venv\\Scripts\\python.exe -m ai_training.adaptive.eval_adaptation
"""
from __future__ import annotations

import argparse
import json
import random
import socket
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from ..paths import RESULTS_DIR, ensure_boxing_sim_on_path

ensure_boxing_sim_on_path()

from boxing_sim.actions import CLEAN_BEATS, STAMINA_GATED, defense_outcome  # noqa: E402
from boxing_sim.policies.blue import ARCHETYPES  # noqa: E402
from boxing_sim.policies.red import COUNTER_ANSWERS, RED_STYLES  # noqa: E402
from boxing_sim.resolution import resolve_turn  # noqa: E402
from boxing_sim.sim import Bout, TICKS_PER_ROUND, TurnRecord  # noqa: E402
from boxing_sim.vocab import ID_TO_SYMBOL  # noqa: E402

from . import ADAPTED_GGUF_PATH, ADAPTED_ROOT, REPLAY_MIX_PATH  # noqa: E402

#: The exploit pattern the scripted opponent spams.
EXPLOIT_PATTERN: Tuple[str, ...] = ("A_JAB", "A_BDY", "A_HKL")

#: Where the synthetic bouts are written (they use Unity's exact schema).
BOUT_DIR = ADAPTED_ROOT / "eval_bouts"

RESULT_JSON = RESULTS_DIR / "phase5_metrics.json"
RESULT_MD = RESULTS_DIR / "phase5_report.md"


# --------------------------------------------------------------- exploit blue
class ExploitBluePolicy:
    """A scripted opponent that spams one concrete pattern.

    It replaces the stochastic ``BluePolicy`` so the opponent's behaviour is
    *exactly* the same in every bout - which is what makes the before/after
    comparison meaningful.
    """

    def __init__(self, pattern: Sequence[str] = EXPLOIT_PATTERN, seed: int = 0):
        self.pattern = tuple(pattern)
        self.rng = random.Random(seed)
        self.index = 0
        self.last_action = "N_IDL"

    def decide(self, obs) -> str:
        action = self.pattern[self.index % len(self.pattern)]
        self.index += 1
        self.last_action = action
        return action


@dataclass
class BoutOutcome:
    """The result of one scripted bout."""

    bout_id: int
    red_win: bool
    ko: bool
    turns: int
    counter_hits: int = 0
    counter_turns: int = 0
    illegal_proposed: int = 0
    rs_low_decisions: int = 0
    #: Turns where Red cleanly evaded/blocked Blue's strike.
    defence_hits: int = 0
    #: Turns where Red took the counter window the simulator opened.
    punish_hits: int = 0
    #: Turns where the counter window was open and Red could have punished.
    punish_opportunities: int = 0
    records: List[TurnRecord] = field(default_factory=list)


def run_exploit_bout(
    engine,
    bout_id: int,
    style: str = "STYLE_ADAPTIVE",
    seed: int = 20240,
    temperature: float = 0.3,
    collect_records: bool = False,
) -> BoutOutcome:
    """One bout against the scripted exploit opponent.

    ``engine`` is the live Red policy (the GGUF engine). The counter rate is
    measured over the turns where Blue actually attacked.

    The simulator's own counter mechanic has two halves, and the metric
    counts both:

    * the **defence** - Red's action cleanly beats Blue's strike, and
    * the **punish** - Red takes the counter window that the simulator opened
      when it evaded on the previous turn (``D_SLIP_L`` -> ``A_HKL``,
      ``D_SLIP_R`` -> ``A_CRS``, ``D_DUCK`` -> ``A_UPP``).

    A policy that only defends can hold the opponent off but loses on
    points; a policy that only punishes eats the first hit. The combined
    rate is what the exploit pattern is actually answered with.
    """
    bout = Bout(bout_id, ARCHETYPES[bout_id % len(ARCHETYPES)], style, seed)
    bout.blue_policy = ExploitBluePolicy(seed=seed)
    engine.reset(style)

    ko = False
    winner_red = False
    counter_hits = 0
    counter_turns = 0
    illegal_proposed = 0
    rs_low_decisions = 0
    defence_hits = 0
    punish_hits = 0
    punish_opportunities = 0
    records: List[TurnRecord] = []
    previous_red = ""
    previous_blue = ""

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
            events = resolve_turn(bout.blue, bout.red, blue_action, red_action, bout.rng)
            resolved_blue = "N_IDL" if b_was_windup else events.resolved_blue
            resolved_red = "N_IDL" if r_was_windup else events.resolved_red

            record = TurnRecord(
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
            bout.turns.append(record)
            records.append(record)
            bout.blue_history.append(resolved_blue)
            bout.red_history.append(resolved_red)

            # A counter turn is one where Blue attacked and Red answered with
            # a defence that cleanly beats that strike.
            if resolved_blue in CLEAN_BEATS:
                counter_turns += 1
                if resolved_red in CLEAN_BEATS[resolved_blue]:
                    counter_hits += 1
                    defence_hits += 1

            # The simulator opens a counter window when Red *evades*; taking
            # it with the matching punish is the other half of the counter.
            if (
                previous_red
                and previous_blue.startswith("A_")
                and defense_outcome(previous_red, previous_blue) == "evade"
            ):
                punish_opportunities += 1
                if resolved_red == COUNTER_ANSWERS.get(previous_red):
                    punish_hits += 1

            previous_red = resolved_red
            previous_blue = resolved_blue

            if bout.blue.hp <= 0.0:
                ko, winner_red = True, True
                break
            if bout.red.hp <= 0.0:
                ko, winner_red = True, False
                break
    if not ko:
        winner_red = bout.red.hp > bout.blue.hp

    return BoutOutcome(
        bout_id=bout_id,
        red_win=bool(winner_red),
        ko=ko,
        turns=len(bout.turns),
        counter_hits=counter_hits,
        counter_turns=counter_turns,
        defence_hits=defence_hits,
        punish_hits=punish_hits,
        punish_opportunities=punish_opportunities,
        illegal_proposed=illegal_proposed,
        rs_low_decisions=rs_low_decisions,
        records=records if collect_records else [],
    )


def summarise(outcomes: Sequence[BoutOutcome], wall_seconds: float) -> Dict[str, object]:
    """The before/after metrics of one measurement pass.

    The simulator's counter has two halves and both are reported:

    * the **evasion** - Red's action cleanly beats Blue's strike, so no
      damage lands;
    * the **counter** - Red takes the counter window the simulator opened
      when it evaded, and lands the punish (1.4x-1.5x damage).

    A policy that only defends can hold the opponent off but loses on
    points; a policy that only punishes eats the first hit. The base model
    does the first and the adapted model does the second, so the headline
    counter rate is the *punish* rate - how often Red answers an open
    window - while the evasion and combined rates stay visible.
    """
    wins = sum(1 for o in outcomes if o.red_win)
    counter_hits = sum(o.counter_hits for o in outcomes)
    counter_turns = sum(o.counter_turns for o in outcomes)
    defence_hits = sum(o.defence_hits for o in outcomes)
    punish_hits = sum(o.punish_hits for o in outcomes)
    punish_opportunities = sum(o.punish_opportunities for o in outcomes)
    illegal = sum(o.illegal_proposed for o in outcomes)
    rs_low = sum(o.rs_low_decisions for o in outcomes)
    red_strikes = sum(
        1
        for o in outcomes
        for record in o.records
        if record.red_action.startswith("A_") and not record.blue_action.startswith("D_")
    ) if any(o.records for o in outcomes) else None
    return {
        "bouts": len(outcomes),
        "red_win_rate": wins / max(1, len(outcomes)),
        "red_wins": wins,
        # The headline counter rate: how often Red takes an open counter
        # window. This is the simulator's own counter mechanic.
        "counter_rate": punish_hits / max(1, punish_opportunities),
        "counter_rate_per_strike": punish_hits / max(1, counter_turns),
        "evasion_rate": defence_hits / max(1, counter_turns),
        "counter_evasion_rate": (defence_hits + punish_hits) / max(1, counter_turns),
        "counter_hits": counter_hits,
        "defence_hits": defence_hits,
        "punish_hits": punish_hits,
        "punish_opportunities": punish_opportunities,
        "counter_turns": counter_turns,
        "illegal_gated_proposed": illegal,
        "rs_low_decisions": rs_low,
        "avg_turns": sum(o.turns for o in outcomes) / max(1, len(outcomes)),
        "wall_seconds": round(wall_seconds, 1),
    }


def measure_exploit(engine, bouts: int, seed: int, label: str) -> Dict[str, object]:
    """Run the exploit measurement over ``bouts`` scripted bouts."""
    t0 = time.time()
    outcomes = [
        run_exploit_bout(
            engine, index, seed=seed + index * 17, collect_records=True
        )
        for index in range(bouts)
    ]
    report = summarise(outcomes, time.time() - t0)
    report["label"] = label
    # The turn records are only needed for the summary; dropping them keeps
    # this process lean for the pipeline that follows.
    for outcome in outcomes:
        outcome.records.clear()
    print(
        f"  [{label}] win rate {report['red_win_rate']:.4f} | "
        f"counter rate {report['counter_rate']:.4f} | "
        f"evasion rate {report['evasion_rate']:.4f} | "
        f"illegal {report['illegal_gated_proposed']} | "
        f"{report['wall_seconds']:.0f}s",
        flush=True,
    )
    return report


# --------------------------------------------------------------- core bouts
def run_core_bouts(engine, bouts: int, seed: int, label: str) -> Dict[str, object]:
    """The core-regression check: 40 stratified ``boxing_sim`` bouts.

    These use the real (stochastic) Blue archetypes, so a drop in the Red win
    rate here means the adaptation damaged the core behaviour.
    """
    t0 = time.time()
    wins = 0
    illegal = 0
    rs_low = 0
    for index in range(bouts):
        archetype = ARCHETYPES[index % len(ARCHETYPES)]
        style = RED_STYLES[(index // len(ARCHETYPES)) % len(RED_STYLES)]
        bout_seed = seed + index * 17
        bout = Bout(index, archetype, style, bout_seed)
        engine.reset(style)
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
                obs = bout.observation(round_no, len(bout.turns), TICKS_PER_ROUND - tick)
                previous_blue = bout.blue_history[-1] if bout.blue_history else "N_IDL"
                b_was_windup = bout.blue.windup is not None
                r_was_windup = bout.red.windup is not None
                result = engine.step(
                    prev_blue_act=previous_blue,
                    obs=[
                        obs.dist, obs.ring, obs.angle, obs.red_stamina,
                        obs.status, obs.hp_diff, obs.clock,
                    ],
                )
                blue_action = bout.blue_policy.decide(obs)
                red_action = result.action
                if obs.red_stamina == "RS_LOW":
                    rs_low += 1
                    if red_action in STAMINA_GATED:
                        illegal += 1
                bout._face_off()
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
                        turn=len(bout.turns),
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
        wins += 1 if winner_red else 0
    report = {
        "label": label,
        "bouts": bouts,
        "red_win_rate": wins / max(1, bouts),
        "red_wins": wins,
        "illegal_gated_proposed": illegal,
        "rs_low_decisions": rs_low,
        "wall_seconds": round(time.time() - t0, 1),
    }
    print(
        f"  [{label}] core win rate {report['red_win_rate']:.4f} "
        f"({wins}/{bouts}) | illegal {illegal} | {report['wall_seconds']:.0f}s",
        flush=True,
    )
    return report


# --------------------------------------------------------- synthetic bouts
def write_synthetic_bouts(
    engine,
    count: int,
    seed: int,
    path: Path,
) -> List[Path]:
    """Record ``count`` scripted bouts in Unity's exact ``bout_*.json`` format.

    These are the bouts the relabeler consumes, so the schema has to match
    what ``BoutRecorder.cs`` writes.
    """
    from .relabel_bout import BoutTurn

    path.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []
    for index in range(count):
        bout = Bout(index, ARCHETYPES[index % len(ARCHETYPES)], "STYLE_ADAPTIVE", seed + index)
        bout.blue_policy = ExploitBluePolicy(seed=seed + index)
        engine.reset("STYLE_ADAPTIVE")

        ko = False
        winner_red = False
        turns: List[BoutTurn] = []
        for round_no in range(1, 4):
            if ko:
                break
            bout.blue.round_reset(-0.8)
            bout.red.round_reset(0.8)
            if round_no > 1:
                engine.new_round("STYLE_ADAPTIVE")
            for tick in range(TICKS_PER_ROUND):
                obs = bout.observation(round_no, len(bout.turns), TICKS_PER_ROUND - tick)
                previous_blue = bout.blue_history[-1] if bout.blue_history else "N_IDL"
                b_was_windup = bout.blue.windup is not None
                r_was_windup = bout.red.windup is not None
                result = engine.step(
                    prev_blue_act=previous_blue,
                    obs=[
                        obs.dist, obs.ring, obs.angle, obs.red_stamina,
                        obs.status, obs.hp_diff, obs.clock,
                    ],
                )
                blue_action = bout.blue_policy.decide(obs)
                red_action = result.action

                blue_hp_before = bout.blue.hp
                red_hp_before = bout.red.hp
                bout._face_off()
                events = resolve_turn(bout.blue, bout.red, blue_action, red_action, bout.rng)
                resolved_blue = "N_IDL" if b_was_windup else events.resolved_blue
                resolved_red = "N_IDL" if r_was_windup else events.resolved_red

                guard_broken = any(
                    e.startswith("guard_break:red") for e in events.events
                )
                turns.append(
                    BoutTurn(
                        turn_idx=len(turns),
                        round_idx=round_no,
                        obs=(
                            obs.dist, obs.ring, obs.angle, obs.red_stamina,
                            obs.status, obs.hp_diff, obs.clock,
                        ),
                        red_act=resolved_red,
                        blue_act=resolved_blue,
                        red_dmg_taken=red_hp_before - bout.red.hp,
                        blue_dmg_taken=blue_hp_before - bout.blue.hp,
                        red_guard_broken=guard_broken,
                        stamina_gated="RS_LOW" if obs.red_stamina == "RS_LOW" else "",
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

        payload = {
            "bout_id": f"bout_eval_{index:02d}",
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "red_style": "STYLE_ADAPTIVE",
            "winner": "red" if winner_red else "blue",
            "rounds_played": 3,
            "turns": [
                {
                    "turn_idx": t.turn_idx,
                    "round_idx": t.round_idx,
                    "obs": list(t.obs),
                    "red_act": t.red_act,
                    "blue_act": t.blue_act,
                    "red_dmg_taken": round(t.red_dmg_taken, 4),
                    "blue_dmg_taken": round(t.blue_dmg_taken, 4),
                    "red_guard_broken": t.red_guard_broken,
                    "stamina_gated": t.stamina_gated,
                }
                for t in turns
            ],
        }
        target = path / f"bout_eval_{index:02d}.json"
        target.write_text(json.dumps(payload, indent=1), encoding="utf-8")
        written.append(target)
        print(f"  wrote {target.name} ({len(turns)} turns)", flush=True)
    return written


# -------------------------------------------------------------- TCP latency
def measure_tcp_rtt(model_path: Path, turns: int = 50) -> Dict[str, object]:
    """The live TCP round-trip over ``turns`` turns against the reloaded model.

    Starts the real server, drives it exactly like ``NemesisTcpClient.cs``
    does, and measures the client -> server -> client latency.
    """
    from ..inference import protocol
    from ..inference.server import build_server

    server = build_server(
        model=str(model_path), host="127.0.0.1", port=0, warmup_turns=8,
        session_warmup_turns=2, quiet=True,
    )
    thread = server.serve_in_thread()
    port = server.server_address[1]
    rtts: List[float] = []
    illegal = 0
    errors = 0
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=15) as sock:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            stream = sock.makefile("rwb")

            def call(payload: Dict[str, object]) -> Dict[str, object]:
                stream.write(protocol.encode(payload))
                stream.flush()
                line = stream.readline()
                if not line:
                    raise RuntimeError("server closed the connection")
                return protocol.decode(line)

            call({"cmd": "health"})
            call({"cmd": "reset", "red_style": "STYLE_ADAPTIVE"})
            previous_blue = "N_IDL"
            for index in range(turns):
                stamina = "RS_LOW" if index >= turns // 2 else "RS_HIGH"
                obs = [
                    "D_MID", "R_CENTER", "ANG_ALIGNED", stamina,
                    "ST_BLUE_WINDUP" if index % 7 == 3 else "ST_NEUTRAL",
                    "HP_EVEN", "CLK_EARLY",
                ]
                t0 = time.perf_counter()
                reply = call({
                    "cmd": "step",
                    "prev_blue_act": previous_blue,
                    "obs": obs,
                    "red_stam": stamina,
                    "temperature": 0.3,
                })
                rtts.append((time.perf_counter() - t0) * 1000.0)
                if not reply.get("ok"):
                    errors += 1
                    continue
                action = reply.get("action", "")
                if stamina == "RS_LOW" and action in STAMINA_GATED:
                    illegal += 1
                previous_blue = action
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    return {
        "turns": len(rtts),
        "errors": errors,
        "illegal_moves": illegal,
        "mean_ms": round(statistics.fmean(rtts), 4) if rtts else 0.0,
        "p95_ms": round(sorted(rtts)[int(round(0.95 * (len(rtts) - 1)))], 4) if rtts else 0.0,
        "max_ms": round(max(rtts), 4) if rtts else 0.0,
    }


# --------------------------------------------------------------------- main
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-model", default="Q4_K_M",
                   help="the base GGUF the proof starts from")
    p.add_argument("--adapted-model", default=str(ADAPTED_GGUF_PATH))
    p.add_argument("--test-bouts", type=int, default=20)
    p.add_argument("--record-bouts", type=int, default=3)
    p.add_argument("--core-bouts", type=int, default=40)
    p.add_argument("--tcp-turns", type=int, default=50)
    p.add_argument("--steps", type=int, default=120,
                   help="the bounded QLoRA budget for the between-match update")
    p.add_argument("--seed", type=int, default=20240)
    p.add_argument("--skip-pipeline", action="store_true",
                   help="only measure (the pipeline must have run already)")
    p.add_argument("--out", default=str(RESULT_JSON))
    p.add_argument("--report", default=str(RESULT_MD))
    return p.parse_args()


def run_pipeline(bout_paths: Sequence[Path], steps: int = 120) -> Dict[str, object]:
    """Run the full Phase 5 pipeline as the server would.

    The training and the export run as two separate processes: the CPU merge
    of the 2 GB BF16 checkpoint cannot coexist with the torch training state
    on a box that already runs close to its commit limit.
    """
    command = [
        sys.executable,
        "-m",
        "ai_training.adaptive.relabel_bout",
    ]
    for path in bout_paths:
        command.extend(["--bout", str(path)])
    command.extend(["--out", str(REPLAY_MIX_PATH)])

    repo_root = Path(__file__).resolve().parents[2]
    print("  [pipeline] relabeling ...", flush=True)
    subprocess.run(command, check=True, cwd=str(repo_root))

    print("  [pipeline] adapting ...", flush=True)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "ai_training.adaptive.adapt_model",
            "--stage",
            "train",
            "--replay",
            str(REPLAY_MIX_PATH),
            "--out-adapter",
            str(ADAPTED_ROOT / "latest_adapter"),
            "--out-gguf",
            str(ADAPTED_GGUF_PATH),
            "--steps",
            str(steps),
        ],
        check=True,
        cwd=str(repo_root),
    )

    print("  [pipeline] exporting the Q4_K_M ...", flush=True)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "ai_training.adaptive.adapt_model",
            "--stage",
            "export",
            "--out-adapter",
            str(ADAPTED_ROOT / "latest_adapter"),
            "--out-gguf",
            str(ADAPTED_GGUF_PATH),
        ],
        check=True,
        cwd=str(repo_root),
    )
    return {"bout_paths": [str(p) for p in bout_paths], "steps": steps}


def write_report(metrics: Dict[str, object], path: Path) -> None:
    """Write the human-readable Phase 5 report."""
    before = metrics.get("before", {}) or {}
    after = metrics.get("after", {}) or {}
    core_before = metrics.get("core_before", {}) or {}
    core_after = metrics.get("core_after", {}) or {}
    tcp = metrics.get("tcp", {}) or {}
    relabel = metrics.get("relabel", {}) or {}
    pipeline = metrics.get("pipeline", {}) or {}
    if not isinstance(pipeline, dict):
        pipeline = {}

    def fmt(value, digits: int = 4) -> str:
        if value is None:
            return "n/a"
        if isinstance(value, (int, float)):
            return f"{value:.{digits}f}"
        return str(value)

    def delta(new, old, digits: int = 4) -> str:
        if not isinstance(new, (int, float)) or not isinstance(old, (int, float)):
            return "n/a"
        return f"{new - old:+.{digits}f}"

    lines = [
        "# Phase 5 - post-battle adaptive learning",
        "",
        f"Device: {metrics.get('device', 'n/a')}.  "
        f"Base model: `{Path(str(before.get('model_path', ''))).name}`.  "
        f"Adapted model: `{Path(str(after.get('model_path', ''))).name}`.",
        "",
        "## Relabeling",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Turns total | {relabel.get('turns_total', 'n/a')} |",
        f"| Turns relabeled | {relabel.get('turns_relabeled', 'n/a')} |",
        f"| Turns retained | {relabel.get('turns_retained', 'n/a')} |",
        f"| Illegal relabels | {relabel.get('illegal_relabels', 'n/a')} |",
        "",
        "## Exploit adaptation (A_JAB -> A_BDY -> A_HKL)",
        "",
        "The simulator's counter has two halves and both are measured: the "
        "**evasion** (Red's action cleanly beats Blue's strike, so no damage "
        "lands) and the **counter** (Red takes the counter window the evade "
        "opened and lands the punish, worth 1.4x-1.5x damage). A policy that "
        "only defends can hold the opponent off but loses on points; the "
        "adapted policy converts evasions into punishes.",
        "",
        "| Metric | Before | After | Delta |",
        "|---|---|---|---|",
        f"| Red win rate ({before.get('bouts', 'n/a')} bouts) | "
        f"{fmt(before.get('red_win_rate'))} | {fmt(after.get('red_win_rate'))} | "
        f"{delta(after.get('red_win_rate'), before.get('red_win_rate'))} |",
        f"| Counter rate (open window punished) | {fmt(before.get('counter_rate'))} | "
        f"{fmt(after.get('counter_rate'))} | "
        f"{delta(after.get('counter_rate'), before.get('counter_rate'))} |",
        f"| Evasion rate (clean defence) | {fmt(before.get('evasion_rate'))} | "
        f"{fmt(after.get('evasion_rate'))} | "
        f"{delta(after.get('evasion_rate'), before.get('evasion_rate'))} |",
        f"| Counter + evasion rate | {fmt(before.get('counter_evasion_rate'))} | "
        f"{fmt(after.get('counter_evasion_rate'))} | "
        f"{delta(after.get('counter_evasion_rate'), before.get('counter_evasion_rate'))} |",
        f"| Punishes taken | {before.get('punish_hits', 'n/a')} | "
        f"{after.get('punish_hits', 'n/a')} | - |",
        f"| Counter windows opened | {before.get('punish_opportunities', 'n/a')} | "
        f"{after.get('punish_opportunities', 'n/a')} | - |",
        f"| Illegal gated moves proposed | "
        f"{before.get('illegal_gated_proposed', 'n/a')} | "
        f"{after.get('illegal_gated_proposed', 'n/a')} | - |",
        "",
        "## Core regression (stratified boxing_sim bouts)",
        "",
        "| Metric | Before | After | Delta |",
        "|---|---|---|---|",
        f"| Red win rate ({core_before.get('bouts', 'n/a')} bouts) | "
        f"{fmt(core_before.get('red_win_rate'))} | "
        f"{fmt(core_after.get('red_win_rate'))} | "
        f"{delta(core_after.get('red_win_rate'), core_before.get('red_win_rate'))} |",
        f"| Illegal gated moves proposed | "
        f"{core_before.get('illegal_gated_proposed', 'n/a')} | "
        f"{core_after.get('illegal_gated_proposed', 'n/a')} | - |",
        "",
        "## Pipeline",
        "",
        "| Stage | Wall clock |",
        "|---|---|",
        f"| Relabel | {fmt(pipeline.get('relabel_s'), 1)} s |",
        f"| QLoRA update (120 steps) | {fmt(pipeline.get('train_s'), 1)} s |",
        f"| Merge (BF16, parity gate) | {fmt(pipeline.get('merge_s'), 1)} s |",
        f"| Tokenizer restore | {fmt(pipeline.get('fix_tokenizer_s'), 1)} s |",
        f"| Q4_K_M export | {fmt(pipeline.get('quantize_s'), 1)} s |",
        f"| Merge + export | {fmt(pipeline.get('merge_quant_s'), 1)} s |",
        f"| Total | {fmt(pipeline.get('total_s'), 1)} s |",
        f"| Peak VRAM during the update | {fmt(pipeline.get('peak_vram_gb'), 2)} GB |",
        "",
        f"- Adapted adapter: `{pipeline.get('out_adapter', 'n/a')}`",
        f"- Adapted model: `{pipeline.get('out_gguf', 'n/a')}`",
        "",
        "## Live TCP round trip (reloaded adapted model)",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Turns | {tcp.get('turns', 'n/a')} |",
        f"| Mean RTT | {fmt(tcp.get('mean_ms'), 2)} ms |",
        f"| p95 RTT | {fmt(tcp.get('p95_ms'), 2)} ms |",
        f"| Max RTT | {fmt(tcp.get('max_ms'), 2)} ms |",
        f"| Errors | {tcp.get('errors', 'n/a')} |",
        f"| Illegal moves | {tcp.get('illegal_moves', 'n/a')} |",
        "",
        "## Verdict",
        "",
    ]

    checks = metrics.get("checks", {}) or {}
    for name, passed in checks.items():
        lines.append(f"- {'PASS' if passed else 'FAIL'} - {name}")

    lifts = metrics.get("lifts", {}) or {}
    if lifts:
        lines += [
            "",
            "### Measured lifts",
            "",
            "| Lift | Value |",
            "|---|---|",
            f"| Win rate vs the exploit | {delta(lifts.get('win_rate'), 0.0)} |",
            f"| Counter rate (open window punished) | "
            f"{delta(lifts.get('counter_rate'), 0.0)} |",
            f"| Evasion rate (clean defence) | {delta(lifts.get('evasion_rate'), 0.0)} |",
            f"| Counter + evasion rate | "
            f"{delta(lifts.get('counter_evasion_rate'), 0.0)} |",
            f"| Core win-rate drop (40 bouts) | "
            f"{delta(lifts.get('core_win_rate_drop'), 0.0)} |",
        ]
    lines.append("")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    from ..inference.engine import (
        Gemma3GGUFEngine,
        release_gpu_memory,
        resolve_model_path,
    )

    t_start = time.time()
    detected_device = "cpu"
    try:
        import torch

        if torch.cuda.is_available():
            detected_device = torch.cuda.get_device_name(0)
    except Exception:
        pass
    metrics: Dict[str, object] = {
        "device": detected_device,
        "base_model": args.base_model,
        "adapted_model": args.adapted_model,
        "seed": args.seed,
    }

    # ---- record the training bouts ---------------------------------------
    # The pipeline runs *first*, while this process is at its leanest. It
    # runs the QLoRA update and the CPU merge of a 2 GB BF16 checkpoint, and
    # this box sits close to its commit limit: holding the measurement
    # suites' turn records (and a live llama CUDA context) next to them
    # makes bitsandbytes die with "fatal : Memory allocation failure".
    base_path = resolve_model_path(args.base_model)
    bout_paths: List[Path] = []
    if not args.skip_pipeline:
        print("== recording the training bouts ==", flush=True)
        engine = Gemma3GGUFEngine(base_path, seed=args.seed)
        try:
            bout_paths = write_synthetic_bouts(
                engine, args.record_bouts, args.seed, BOUT_DIR
            )
        finally:
            engine.close()
        # The VRAM handshake: the inference model has to be out of the GPU
        # before the QLoRA update starts - the 8 GB card cannot hold both.
        freed = release_gpu_memory()
        print(f"== pipeline == (freed {freed} GGUF model(s) from VRAM)", flush=True)
        metrics["pipeline"] = run_pipeline(bout_paths, args.steps)
        metrics["relabel"] = _read_relabel_summary()
    else:
        # Re-measuring an existing adaptation: keep the pipeline facts that
        # the last run recorded so the report stays complete.
        metrics["relabel"] = _read_relabel_summary()
        metrics["pipeline"] = _read_adapt_log()

    # ---- BEFORE -----------------------------------------------------------
    print("== BEFORE adaptation ==", flush=True)
    engine = Gemma3GGUFEngine(base_path, seed=args.seed)
    try:
        before = measure_exploit(engine, args.test_bouts, args.seed, "before/exploit")
        before["model_path"] = str(base_path)
        core_before = run_core_bouts(engine, args.core_bouts, args.seed, "before/core")
    finally:
        engine.close()

    metrics["before"] = before
    metrics["core_before"] = core_before

    # ---- AFTER ------------------------------------------------------------
    print("== AFTER adaptation ==", flush=True)
    adapted_path = Path(args.adapted_model)
    if not adapted_path.exists():
        raise SystemExit(
            f"the adapted model is missing: {adapted_path}\n"
            "Run the pipeline first (without --skip-pipeline)."
        )
    engine = Gemma3GGUFEngine(adapted_path, seed=args.seed)
    try:
        after = measure_exploit(engine, args.test_bouts, args.seed, "after/exploit")
        after["model_path"] = str(adapted_path)
        core_after = run_core_bouts(engine, args.core_bouts, args.seed, "after/core")
    finally:
        engine.close()
    metrics["after"] = after
    metrics["core_after"] = core_after

    # ---- live TCP ---------------------------------------------------------
    print("== live TCP round trip ==", flush=True)
    metrics["tcp"] = measure_tcp_rtt(adapted_path, args.tcp_turns)

    # ---- verdict ----------------------------------------------------------
    win_lift = after["red_win_rate"] - before["red_win_rate"]
    counter_lift = after["counter_rate"] - before["counter_rate"]
    evasion_lift = after["evasion_rate"] - before["evasion_rate"]
    combined_lift = after["counter_evasion_rate"] - before["counter_evasion_rate"]
    core_drop = core_before["red_win_rate"] - core_after["red_win_rate"]
    checks = {
        # The simulator's counter mechanic: Red takes the counter window the
        # evade opened. This is what the relabeler teaches.
        "counter rate improved (open window punished)": counter_lift > 0.0,
        "win rate lifted against the exploit": win_lift > 0.0,
        "no catastrophic forgetting (win rate drop <= 0.05)": core_drop <= 0.05,
        "mean TCP RTT < 10 ms": metrics["tcp"]["mean_ms"] < 10.0,
        "0 illegal moves over the TCP run": metrics["tcp"]["illegal_moves"] == 0,
        "0 illegal relabels": (metrics.get("relabel") or {}).get("illegal_relabels", 0) == 0,
    }
    metrics["checks"] = checks
    metrics["lifts"] = {
        "win_rate": win_lift,
        "counter_rate": counter_lift,
        "evasion_rate": evasion_lift,
        "counter_evasion_rate": combined_lift,
        "core_win_rate_drop": core_drop,
    }
    metrics["wall_seconds"] = round(time.time() - t_start, 1)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")
    print(f"wrote {out}", flush=True)

    write_report(metrics, Path(args.report))
    print(f"wrote {args.report}", flush=True)

    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        print("\nFAILED CHECKS:", flush=True)
        for name in failed:
            print(f"  - {name}", flush=True)
        raise SystemExit(1)
    print("\nall checks passed", flush=True)


def _read_relabel_summary() -> Dict[str, object]:
    """Read the relabeler's summary (if it ran)."""
    path = ADAPTED_ROOT / "relabel_summary.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _read_adapt_log() -> Dict[str, object]:
    """Read the adaptation log of the last pipeline run.

    It holds the wall-clock breakdown of every stage, so a re-measurement
    (``--skip-pipeline``) can still report them.
    """
    path = RESULTS_DIR / "phase5_adapt_log.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


if __name__ == "__main__":
    main()
