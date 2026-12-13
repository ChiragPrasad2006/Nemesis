using UnityEngine;

namespace Nemesis.Boxing
{
    // A distance-driven shuffle layered over the sampled pose, including guards.
    // Solve the two links without translating or stretching any rig bones.
    internal sealed class BoxerFootwork
    {
        private readonly Transform left, right;
        private Vector2 previous;
        private Vector3 direction;
        private float phase, weight;
        private bool initialized, adjusted;
        private readonly Transform[] bones;
        private readonly Quaternion[] sampled = new Quaternion[6];

        public BoxerFootwork(Transform leftToe, Transform rightToe)
        {
            left = leftToe.parent;
            right = rightToe.parent;
            bones = new[] { left, left.parent, left.parent.parent, right, right.parent, right.parent.parent };
        }

        // Constant channels on a held pose may not be rewritten by the Animator.
        // Restore the sampled pose before the next animation evaluation.
        public void Restore()
        {
            if (!adjusted) return;
            for (int i = 0; i < bones.Length; i++) bones[i].localRotation = sampled[i];
            adjusted = false;
        }

        public void Reset()
        {
            Restore();
            initialized = false;
            weight = phase = 0f;
            direction = Vector3.zero;
        }

        public void Sample(Vector2 position, Vector3 forward, float dt)
        {
            Vector2 delta = position - previous;
            previous = position;
            if (!initialized || delta.sqrMagnitude > .25f)
            {
                initialized = true;
                weight = 0f;
                return;
            }
            if (dt <= 0f) return;
            float distance = delta.magnitude;
            float speed = distance / dt;
            float blend = 1f - Mathf.Exp(-20f * dt);
            weight = Mathf.Lerp(weight, Mathf.Clamp01(speed / .55f), blend);
            if (distance > .0001f)
            {
                Vector3 heading = new Vector3(delta.x, 0, delta.y) / distance;
                if (weight < .08f) direction = heading;
                direction = Vector3.Lerp(direction, heading, blend);
                phase = Mathf.Repeat(phase + distance / .64f, 1f);
            }
            if (weight < .005f) return;
            for (int i = 0; i < bones.Length; i++) sampled[i] = bones[i].localRotation;
            adjusted = true;
            Step(left, phase, forward);
            Step(right, Mathf.Repeat(phase + .5f, 1f), forward);
        }

        private void Step(Transform ankle, float cycle, Vector3 forward)
        {
            Transform knee = ankle.parent;
            Transform hip = knee.parent;
            Quaternion footRotation = ankle.rotation;
            // Swing forward for half a stride, then travel back relative to the
            // hips at ground speed to keep the support foot planted.
            float swing = Mathf.Clamp01(cycle * 2f);
            float lift = Mathf.Sin(swing * Mathf.PI);
            float travel = cycle < .5f ? Mathf.SmoothStep(-.16f, .16f, swing)
                : .16f - (cycle - .5f) * .64f;
            Vector3 goal = ankle.position + weight * (direction * travel + Vector3.up * (.085f * lift * lift));
            Vector3 upper = knee.position - hip.position;
            Vector3 lower = ankle.position - knee.position;
            Vector3 axis = (goal - hip.position).normalized;
            float length = Mathf.Clamp(Vector3.Distance(goal, hip.position),
                Mathf.Abs(upper.magnitude - lower.magnitude) + .001f, upper.magnitude + lower.magnitude - .001f);
            float along = (upper.sqrMagnitude - lower.sqrMagnitude + length * length) / (2f * length);
            Vector3 pole = Vector3.ProjectOnPlane(forward, axis).normalized;
            Vector3 bend = axis * along + pole * Mathf.Sqrt(Mathf.Max(0f, upper.sqrMagnitude - along * along));
            float influence = Mathf.Clamp01(weight * 2f);
            hip.rotation = Quaternion.Slerp(Quaternion.identity, Quaternion.FromToRotation(upper, bend), influence) * hip.rotation;
            Vector3 shin = ankle.position - knee.position;
            knee.rotation = Quaternion.Slerp(Quaternion.identity,
                Quaternion.FromToRotation(shin, goal - knee.position), influence) * knee.rotation;
            ankle.rotation = footRotation;
        }
    }
}
