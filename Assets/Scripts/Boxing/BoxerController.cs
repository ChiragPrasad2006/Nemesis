using UnityEngine;

namespace Nemesis.Boxing
{
    // One fighter: owns the mirrored simulator state and drives the visuals.
    public class BoxerController : MonoBehaviour
    {
        public string tagName = "blue";
        public Vector2 startPosition = Vector2.zero;
        public MonoBehaviour visualsBehaviour; // must implement IBoxerVisuals
        public Transform opponent;

        public BoxerState State { get; private set; }
        public IBoxerVisuals Visuals { get { return visualsBehaviour as IBoxerVisuals; } }

        private void Awake()
        {
            if (State == null) State = new BoxerState(tagName, startPosition);
        }

        public void Configure(string boxerTag, Vector2 start)
        {
            tagName = boxerTag;
            startPosition = start;
            State = new BoxerState(boxerTag, start);
        }

        public void SetOpponent(Transform opponentTransform)
        {
            opponent = opponentTransform;
            if (Visuals != null) Visuals.SetOpponent(opponentTransform);
        }

        private Vector2 velocity, step;
        private float stepTime, stepDuration, unlockUntil;
        public bool FreeLook => tagName == "blue" && (Input.GetKey(KeyCode.LeftAlt)
            || Input.GetKey(KeyCode.RightAlt) || Time.time < unlockUntil);

        public void QueueStep(Vector2 origin, float duration, string action)
        {
            step = State.pos - origin;
            State.pos = origin;
            stepTime = 0f;
            stepDuration = duration;
            if (BoxingActions.PivotNames.Contains(action)) unlockUntil = Time.time + 0.27f;
        }

        public void Advance(Vector2 axes, Vector2 forward, float dt)
        {
            var right = new Vector2(forward.y, -forward.x);
            if (FreeLook)
            {
                forward = new Vector2(Mathf.Cos(State.yaw), Mathf.Sin(State.yaw));
                right = new Vector2(forward.y, -forward.x);
            }
            var desired = (forward * axes.y + right * axes.x) * 1.65f;
            velocity = Vector2.Lerp(velocity, desired, 1f - Mathf.Exp(-14f * dt));
            var motion = velocity * dt;
            if (stepTime < stepDuration)
            {
                float from = Mathf.SmoothStep(0, 1, stepTime / stepDuration);
                stepTime = Mathf.Min(stepDuration, stepTime + dt);
                motion += step * (Mathf.SmoothStep(0, 1, stepTime / stepDuration) - from);
            }
            motion.x *= RopeEase(State.pos.x, motion.x);
            motion.y *= RopeEase(State.pos.y, motion.y);
            State.pos = RingGeometry.ClampPoint(State.pos + motion);
            if (Visuals is AnimatedBoxerVisuals rig)
                rig.SetLocomotion(new Vector2(Vector2.Dot(motion, right), Vector2.Dot(motion, forward))
                    / Mathf.Max(0.001f, dt * (tagName == "blue" ? 1.65f : 0.95f)));
        }

        private static float RopeEase(float position, float delta) =>
            Mathf.Clamp01((RingGeometry.Clamp - Mathf.Sign(delta) * position) / 0.20f);

        private void LateUpdate()
        {
            if (State == null || Visuals == null) return;
            if (!FreeLook && opponent != null)
                State.yaw = RingGeometry.Yaw(State.pos, new Vector2(opponent.position.x, opponent.position.z));
            Visuals.ApplyState(State, Time.deltaTime);
        }

        public void PlayResolved(string action, bool telegraph)
        {
            if (Visuals != null) Visuals.PlayAction(action, telegraph);
        }

        public void RegisterHit(float damage, string outcome)
        {
            if (Visuals != null) Visuals.OnHit(damage, outcome);
        }

        public void ResetVisuals()
        {
            velocity = step = Vector2.zero;
            unlockUntil = stepDuration = 0f;
            if (Visuals != null) Visuals.ResetVisuals();
        }

        // World-space facing helpers for the AI camera / lock-on.
        public Vector3 WorldPosition
        {
            get { return new Vector3(State.pos.x, transform.position.y, State.pos.y); }
        }
    }
}
