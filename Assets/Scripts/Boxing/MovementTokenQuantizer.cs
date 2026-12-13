using UnityEngine;

namespace Nemesis.Boxing
{
    // Integrate actual travel in the changing opponent frame. Red moving alone
    // must never generate a Blue action.
    public sealed class MovementTokenQuantizer
    {
        private Vector2 travel;

        public void Add(Vector2 displacement, Vector2 forward)
        {
            travel.x += Vector2.Dot(displacement, new Vector2(forward.y, -forward.x));
            travel.y += Vector2.Dot(displacement, forward);
        }

        public string Consume(string action)
        {
            var delta = travel;
            travel = Vector2.zero;
            if (action != "N_IDL") return action;
            if (delta.sqrMagnitude < 0.12f * 0.12f) return "N_IDL";
            if (Mathf.Abs(delta.y) >= Mathf.Abs(delta.x))
                return delta.y > 0f ? "M_IN" : "M_OUT";
            return delta.x > 0f ? "M_CR" : "M_CL";
        }
    }
}
