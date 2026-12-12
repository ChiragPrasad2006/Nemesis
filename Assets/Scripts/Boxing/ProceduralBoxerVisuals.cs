// Procedural stand-in animation for the Phase 1 meshes. It shows locomotion,
// lock-on facing, punch lunge/twist, guard stance, duck/slip lean, hitstun flash
// and the one-tick heavy windup telegraph. Replace it with a Humanoid Animator
// controller that implements IBoxerVisuals when the final rigs arrive.
using UnityEngine;

namespace Nemesis.Boxing
{
    public class ProceduralBoxerVisuals : MonoBehaviour, IBoxerVisuals
    {
        public float floorY = 0f;
        public float moveSharpness = 12f;
        public float turnSharpness = 10f;
        public Color baseTint = Color.white;
        public Color telegraphTint = new Color(1f, 0.72f, 0.2f);
        public Color hitstunTint = new Color(1f, 0.35f, 0.3f);

        private Transform _modelRoot;
        private Vector3 _baseLocalPos;
        private Quaternion _baseLocalRot;
        private Transform _opponent;
        private Renderer[] _renderers;
        private MaterialPropertyBlock _block;

        private float _lunge;
        private float _lean;
        private float _twist;
        private float _duck;
        private float _guard;
        private float _telegraph;
        private float _hitFlash;

        private void Awake()
        {
            CacheModel();
        }

        private void CacheModel()
        {
            if (_modelRoot == null)
            {
                _modelRoot = transform.childCount > 0 ? transform.GetChild(0) : transform;
            }
            _baseLocalPos = _modelRoot.localPosition;
            _baseLocalRot = _modelRoot.localRotation;
            _renderers = GetComponentsInChildren<Renderer>();
            _block = new MaterialPropertyBlock();
        }

        public void SetOpponent(Transform opponent)
        {
            _opponent = opponent;
        }

        public void ApplyState(BoxerState state, float deltaTime)
        {
            if (_modelRoot == null) CacheModel();

            Vector3 target = new Vector3(state.pos.x, floorY, state.pos.y);
            transform.position = Vector3.Lerp(transform.position, target, 1f - Mathf.Exp(-moveSharpness * deltaTime));

            float yaw = state.yaw;
            if (_opponent != null)
            {
                Vector3 toOpponent = _opponent.position - transform.position;
                if (toOpponent.sqrMagnitude > 0.0001f) yaw = Mathf.Atan2(toOpponent.z, toOpponent.x);
            }
            Vector3 facing = new Vector3(Mathf.Cos(yaw), 0f, Mathf.Sin(yaw));
            if (facing.sqrMagnitude > 0.0001f)
            {
                Quaternion desired = Quaternion.LookRotation(facing, Vector3.up);
                transform.rotation = Quaternion.Slerp(transform.rotation, desired, 1f - Mathf.Exp(-turnSharpness * deltaTime));
            }

            bool guarding = state.lastAction == "D_BLK_HI" || state.lastAction == "D_BLK_LO";
            _guard = Mathf.Lerp(_guard, guarding ? 1f : 0f, 1f - Mathf.Exp(-8f * deltaTime));
            if (state.lastAction == "D_DUCK") _duck = Mathf.Lerp(_duck, 1f, 1f - Mathf.Exp(-14f * deltaTime));

            _lunge = Mathf.MoveTowards(_lunge, 0f, deltaTime * 4f);
            _lean = Mathf.MoveTowards(_lean, 0f, deltaTime * 3f);
            _twist = Mathf.MoveTowards(_twist, 0f, deltaTime * 4f);
            _duck = Mathf.MoveTowards(_duck, 0f, deltaTime * 3f);
            _hitFlash = Mathf.MoveTowards(_hitFlash, 0f, deltaTime * 3f);
            _telegraph = Mathf.MoveTowards(_telegraph, !string.IsNullOrEmpty(state.windup) ? 1f : 0f, deltaTime * 6f);

            float bob = Mathf.Sin(Time.time * 6f) * 0.01f;
            Vector3 offset = new Vector3(
                _lean * 0.28f,
                -_duck * 0.32f - _guard * 0.05f + bob,
                _lunge * 0.22f);
            _modelRoot.localPosition = _baseLocalPos + offset;
            _modelRoot.localRotation = _baseLocalRot * Quaternion.Euler(
                _lean * -18f,
                _twist * 32f,
                _lean * 22f);

            ApplyTint();
        }

        public void PlayAction(string action, bool telegraph)
        {
            switch (action)
            {
                case "A_JAB":
                case "A_CRS":
                    _lunge = 1f;
                    _twist = action == "A_CRS" ? 0.6f : 0.3f;
                    break;
                case "A_HKL":
                    _lunge = 1f;
                    _twist = -0.9f;
                    break;
                case "A_HKR":
                    _lunge = 1.2f;
                    _twist = 0.9f;
                    break;
                case "A_UPP":
                    _lunge = 1.1f;
                    _duck = -0.5f;
                    break;
                case "A_BDY":
                    _lunge = 0.9f;
                    _duck = 0.7f;
                    break;
                case "D_SLIP_L":
                    _lean = -1f;
                    break;
                case "D_SLIP_R":
                    _lean = 1f;
                    break;
                case "D_DUCK":
                    _duck = 1f;
                    break;
                case "M_PIVOT_L":
                    _lean = -0.6f;
                    break;
                case "M_PIVOT_R":
                    _lean = 0.6f;
                    break;
            }
            if (telegraph) _telegraph = 1f;
        }

        public void OnHit(float damage, string outcome)
        {
            if (outcome == "hit" || outcome == "partial") _hitFlash = 1f;
        }

        public void ResetVisuals()
        {
            _lunge = _lean = _twist = _duck = _guard = _telegraph = _hitFlash = 0f;
            if (_modelRoot != null)
            {
                _modelRoot.localPosition = _baseLocalPos;
                _modelRoot.localRotation = _baseLocalRot;
            }
            ApplyTint();
        }

        private void ApplyTint()
        {
            if (_renderers == null || _block == null) return;
            Color tint = baseTint;
            if (_hitFlash > 0.01f) tint = Color.Lerp(baseTint, hitstunTint, _hitFlash);
            else if (_telegraph > 0.01f) tint = Color.Lerp(baseTint, telegraphTint, _telegraph);
            for (int i = 0; i < _renderers.Length; i++)
            {
                Renderer r = _renderers[i];
                if (r == null) continue;
                r.GetPropertyBlock(_block);
                _block.SetColor("_Color", tint);
                _block.SetColor("_BaseColor", tint);
                r.SetPropertyBlock(_block);
            }
        }
    }
}
