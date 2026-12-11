using UnityEngine;

namespace Nemesis.Boxing
{
    // Swap point for the final rigged Humanoid controllers: implement this on a
    // component next to the Animator and drop it on BoxerController.visuals.
    public interface IBoxerVisuals
    {
        void ApplyState(BoxerState state, float deltaTime);
        void PlayAction(string action, bool telegraph);
        void OnHit(float damage, string outcome);
        void ResetVisuals();
        void SetOpponent(Transform opponent);
    }
}
