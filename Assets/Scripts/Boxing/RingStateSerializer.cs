// Turns the frozen Unity fight state into the 7-token observation the Red AI
// server expects. Every constant and priority below mirrors boxing_sim.
using UnityEngine;

namespace Nemesis.Boxing
{
    public static class RingStateSerializer
    {
        // --- Exact boxing_sim/geometry.py boundary constants ------------------
        public const float RingHalf = 4.0f;     // 8.0 m x 8.0 m floor, x/z in [-4.0, 4.0]
        public const float ClinchRange = 0.8f; // D_CLINCH: d < 0.8
        public const float CloseRange = 1.5f;  // D_CLOSE : 0.8 <= d <= 1.5
        public const float MidRange = 2.6f;    // D_MID   : 1.5 < d <= 2.6, D_FAR > 2.6
        public const float RopeBand = 1.0f;    // R_*_ROPE: within 1.0 m of one wall
        public const float CornerBand = 1.2f;  // R_*_CORNER: within 1.2 m of two walls
        public const float BodyClamp = 3.85f;  // RING_HALF - 0.15

        // --- Clock (sim.py) ---------------------------------------------------
        public const float Cadence = 0.45f;      // one decision tick
        public const float RoundSeconds = 90f;
        public const int Rounds = 3;
        public const int TicksPerRound = 200;    // round(90 / 0.45)
        public const float LateSeconds = 25f;

        public const string FallbackRedAction = "D_BLK_HI";
        public const string FallbackBlueAction = "N_IDL";

        public static string StaminaToken(float redStamina)
        {
            if (redStamina >= 60f) return "RS_HIGH";
            if (redStamina >= 30f) return "RS_MID";
            return "RS_LOW";
        }

        public static string HpDiffToken(BoxerState blue, BoxerState red)
        {
            if (blue.hp <= 30f) return "HP_BLUE_CRIT";
            if (red.hp <= 30f) return "HP_RED_CRIT";
            float diff = red.hp - blue.hp;
            if (diff >= 10f) return "HP_RED_LEAD";
            if (diff <= -10f) return "HP_BLUE_LEAD";
            return "HP_EVEN";
        }

        public static string ClockToken(int round, int ticksLeftInRound)
        {
            float remaining = ticksLeftInRound * Cadence;
            float elapsedFrac = 1f - (float)ticksLeftInRound / TicksPerRound;
            if (remaining <= LateSeconds)
            {
                return round == Rounds ? "CLK_FINAL_LATE" : "CLK_LATE";
            }
            if (elapsedFrac < 0.40f) return "CLK_EARLY";
            if (elapsedFrac < 0.75f) return "CLK_MID";
            return "CLK_LATE";
        }

        public static string StatusToken(BoxerState blue, BoxerState red)
        {
            for (int i = 0; i < BoxingVocab.StatusPriority.Length; i++)
            {
                string name = BoxingVocab.StatusPriority[i];
                bool flag;
                switch (name)
                {
                    case "ST_BLUE_WINDUP": flag = !string.IsNullOrEmpty(blue.windup); break;
                    case "ST_RED_CHAIN": flag = red.chainSeq.Count > 0 && BoxingActions.IsChainPrefix(red.chainSeq); break;
                    case "ST_BLUE_STAGGER": flag = blue.stagger > 0; break;
                    case "ST_BLUE_GUARD_LOW": flag = blue.guard < 30f; break;
                    case "ST_BLUE_GASSED": flag = blue.stamina < 25f; break;
                    case "ST_RED_HITSTUN": flag = red.hitstun > 0; break;
                    default: flag = false; break;
                }
                if (flag) return name;
            }
            return "ST_NEUTRAL";
        }

        // Soft lock-on angle: exposed flanks first, then interception cut when far.
        public static string AngleToken(BoxerState blue, BoxerState red, string distBucket)
        {
            if (!string.IsNullOrEmpty(blue.exposed))
            {
                string token = blue.exposed;
                blue.exposed = null;
                return token;
            }
            if (!string.IsNullOrEmpty(red.exposed))
            {
                string token = red.exposed;
                red.exposed = null;
                return token;
            }
            if (distBucket == "D_FAR")
            {
                Vector2 v = blue.lastVel;
                if (Mathf.Sqrt(v.x * v.x + v.y * v.y) > 0.12f)
                {
                    string side = RingGeometry.CutSide(red.pos, blue.pos, v);
                    return "ANG_CUT_" + side;
                }
            }
            return "ANG_ALIGNED";
        }

        // The 7 observation tokens, in protocol order:
        // dist, ring, angle, stamina, status, hp_diff, clock.
        public static string[] Observe(BoxerState blue, BoxerState red, int round, int ticksLeftInRound)
        {
            float dist = RingGeometry.Distance(blue.pos, red.pos);
            string bucket = RingGeometry.DistanceBucket(dist);
            return new[]
            {
                bucket,
                RingGeometry.RingToken(blue.pos, red.pos),
                AngleToken(blue, red, bucket),
                StaminaToken(red.stamina),
                StatusToken(blue, red),
                HpDiffToken(blue, red),
                ClockToken(round, ticksLeftInRound),
            };
        }

        // Dry-run serialization that does not consume the exposed flank token.
        public static string[] Peek(BoxerState blue, BoxerState red, int round, int ticksLeftInRound)
        {
            string blueExposed = blue.exposed;
            string redExposed = red.exposed;
            string[] obs = Observe(blue, red, round, ticksLeftInRound);
            blue.exposed = blueExposed;
            red.exposed = redExposed;
            return obs;
        }
    }
}
