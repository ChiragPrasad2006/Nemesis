// Simulator observation bands use the 8 m canvas. Player centers also need
// clearance from the physical ropes, just outside the canvas.
using UnityEngine;

namespace Nemesis.Boxing
{
    public static class RingGeometry
    {
        public const float RingHalf = 4.0f;
        public const float ClinchRange = 0.8f;
        public const float CloseRange = 1.5f;
        public const float MidRange = 2.6f;
        public const float RopeBand = 1.0f;
        public const float CornerBand = 1.2f;
        public const float InnerRopeHalfExtent = 4.05f;
        public const float BoxerRadius = 0.45f;
        public const float Clamp = InnerRopeHalfExtent - BoxerRadius;
        public const float ClinchSeparation = 0.55f;

        public static float Distance(Vector2 a, Vector2 b)
        {
            return Vector2.Distance(a, b);
        }

        public static Vector2 ClampPoint(Vector2 p)
        {
            return new Vector2(
                Mathf.Clamp(p.x, -Clamp, Clamp),
                Mathf.Clamp(p.y, -Clamp, Clamp));
        }

        // Distance to the -x, +x, -z and +z walls (pos.y is z, as in the simulator).
        public static float[] WallGaps(Vector2 p)
        {
            return new[]
            {
                p.x + RingHalf, RingHalf - p.x, p.y + RingHalf, RingHalf - p.y,
            };
        }

        private static bool NearRope(Vector2 p)
        {
            var gaps = WallGaps(p);
            for (int i = 0; i < gaps.Length; i++)
            {
                if (gaps[i] <= RopeBand) return true;
            }
            return false;
        }

        private static bool NearCorner(Vector2 p)
        {
            var gaps = WallGaps(p);
            int count = 0;
            for (int i = 0; i < gaps.Length; i++)
            {
                if (gaps[i] <= CornerBand) count++;
            }
            return count >= 2;
        }

        public static string DistanceBucket(float d)
        {
            if (d < ClinchRange) return "D_CLINCH";
            if (d <= CloseRange) return "D_CLOSE";
            if (d <= MidRange) return "D_MID";
            return "D_FAR";
        }

        public static string RingToken(Vector2 blue, Vector2 red)
        {
            if (NearCorner(red)) return "R_RED_CORNER";
            if (NearCorner(blue)) return "R_BLUE_CORNER";
            if (NearRope(red) && NearRope(blue)) return "R_BOTH_ROPE";
            if (NearRope(red)) return "R_RED_ROPE";
            if (NearRope(blue)) return "R_BLUE_ROPE";
            return "R_CENTER";
        }

        public static float Yaw(Vector2 origin, Vector2 target)
        {
            return Mathf.Atan2(target.y - origin.y, target.x - origin.x);
        }

        public static float WrapAngle(float a)
        {
            return Mathf.Atan2(Mathf.Sin(a), Mathf.Cos(a));
        }

        public static float AngleGap(float a, float b)
        {
            return Mathf.Abs(WrapAngle(a - b));
        }

        // 'L' if the defender sits to the attacker's left, else 'R'.
        public static string FlankSide(Vector2 attacker, Vector2 defender, float attackerYaw)
        {
            float toDef = WrapAngle(Yaw(attacker, defender) - attackerYaw);
            return toDef >= 0f ? "L" : "R";
        }

        // Which way Red should cut the ring to intercept Blue's lateral drift.
        public static string CutSide(Vector2 red, Vector2 blue, Vector2 blueVelocity)
        {
            float dx = blue.x - red.x;
            float dz = blue.y - red.y;
            float norm = Mathf.Sqrt(dx * dx + dz * dz);
            if (norm < 1e-6f) norm = 1e-6f;
            float nx = dx / norm;
            float nz = dz / norm;
            float cross = nx * blueVelocity.y - nz * blueVelocity.x;
            return cross >= 0f ? "L" : "R";
        }

        // Sim (x, z) -> Unity world (x, z). y is the floor height.
        public static Vector3 ToWorld(Vector2 p, float floorY)
        {
            return new Vector3(p.x, floorY, p.y);
        }
    }
}
