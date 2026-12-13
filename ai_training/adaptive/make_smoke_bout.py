"""Generate a synthetic Unity-format bout for smoke-testing the relabeler.

Not part of the pipeline - it just produces a ``bout_*.json`` file with the
exact schema ``BoutRecorder.cs`` writes, so the relabeler can be exercised
without launching Unity.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai_training.paths import ensure_boxing_sim_on_path

ensure_boxing_sim_on_path()

from boxing_sim.resolution import resolve_turn  # noqa: E402
from boxing_sim.sim import Bout, TICKS_PER_ROUND  # noqa: E402


def main() -> None:
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO_ROOT / "Logs" / "Bouts"
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 4242

    rng = random.Random(seed)
    bout = Bout(0, "jab_spammer", "STYLE_ADAPTIVE", seed)
    # A scripted opponent that spams the jab so the relabeler has a habit to read.
    pattern = ["A_JAB", "A_JAB", "A_CRS", "A_JAB", "A_HKL"]
    index = 0

    turns = []
    for round_no in range(1, 4):
        bout.blue.round_reset(-0.8)
        bout.red.round_reset(0.8)
        for tick in range(TICKS_PER_ROUND):
            obs = bout.observation(round_no, len(turns), TICKS_PER_ROUND - tick)
            blue_action = pattern[index % len(pattern)]
            index += 1
            red_action = rng.choice(["N_IDL", "M_IN", "A_JAB", "A_CRS"])

            blue_hp_before = bout.blue.hp
            red_hp_before = bout.red.hp
            bout._face_off()
            events = resolve_turn(bout.blue, bout.red, blue_action, red_action, bout.rng)
            guard_broken = any(e.startswith("guard_break:red") for e in events.events)
            turns.append({
                "turn_idx": len(turns),
                "round_idx": round_no,
                "obs": [
                    obs.dist, obs.ring, obs.angle, obs.red_stamina,
                    obs.status, obs.hp_diff, obs.clock,
                ],
                "red_act": events.resolved_red,
                "blue_act": events.resolved_blue,
                "red_dmg_taken": round(red_hp_before - bout.red.hp, 4),
                "blue_dmg_taken": round(blue_hp_before - bout.blue.hp, 4),
                "red_guard_broken": guard_broken,
                "stamina_gated": "RS_LOW" if obs.red_stamina == "RS_LOW" else "",
            })
            bout.blue_history.append(events.resolved_blue)
            bout.red_history.append(events.resolved_red)
            if bout.blue.hp <= 0.0 or bout.red.hp <= 0.0:
                break
        if bout.blue.hp <= 0.0 or bout.red.hp <= 0.0:
            break

    payload = {
        "bout_id": "bout_smoke_0001",
        "timestamp": "2026-12-12T12:00:00.000Z",
        "red_style": "STYLE_ADAPTIVE",
        "winner": "red" if bout.red.hp > bout.blue.hp else "blue",
        "rounds_played": 3,
        "turns": turns,
    }
    target = out_dir / "bout_smoke_0001.json"
    target.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"wrote {target} ({len(turns)} turns)")
    damaged = sum(1 for t in turns if t["red_dmg_taken"] > 0 or t["red_guard_broken"])
    print(f"  turns with damage/guard-break: {damaged}")


if __name__ == "__main__":
    main()
