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

        private void Update()
        {
            if (State == null || Visuals == null) return;
            State.yaw = opponent != null
                ? RingGeometry.Yaw(State.pos, new Vector2(opponent.position.x, opponent.position.z))
                : State.yaw;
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
            if (Visuals != null) Visuals.ResetVisuals();
        }

        // World-space facing helpers for the AI camera / lock-on.
        public Vector3 WorldPosition
        {
            get { return new Vector3(State.pos.x, transform.position.y, State.pos.y); }
        }
    }
}
