// Drives a rigged boxer's AnimatorController (and optional FPP viewmodel
// Animator) from the 9-token combat loop via IBoxerVisuals.
using System.Collections.Generic;
using UnityEngine;

namespace Nemesis.Boxing
{
    public class AnimatedBoxerVisuals : MonoBehaviour, IBoxerVisuals
    {
        public Animator bodyAnimator;
        public Animator fppAnimator;
        public float floorY = 0f;
        public float moveSharpness = 12f;
        public float turnSharpness = 10f;
        public Color baseTint = Color.white;
        public Color telegraphTint = new Color(1f, 0.45f, 0.2f);
        public Color hitstunTint = new Color(1f, 0.35f, 0.3f);

        private Transform _opponent;
        private Renderer[] _renderers;
        private MaterialPropertyBlock _block;
        private float _hitFlash;
        private float _telegraph;
        private float _lungeOffset;
        private string _lastState = "Idle";

        private static readonly Dictionary<string, string> ActionToState = new Dictionary<string, string>
        {
            { "N_IDL", "Idle" },
            { "M_IN", "StepIn" },
            { "M_OUT", "StepOut" },
            { "M_CL", "CircleL" },
            { "M_CR", "CircleR" },
            { "M_DASH", "BackDash" },
            { "M_PIVOT_L", "PivotL" },
            { "M_PIVOT_R", "PivotR" },
            { "M_CUT_IN", "CutIn" },
            { "A_JAB", "Jab" },
            { "A_CRS", "Cross" },
            { "A_HKL", "HookL" },
            { "A_HKR", "HookR" },
            { "A_UPP", "Uppercut" },
            { "A_BDY", "BodyShot" },
            { "D_BLK_HI", "GuardHi" },
            { "D_BLK_LO", "GuardLo" },
            { "D_SLIP_L", "SlipL" },
            { "D_SLIP_R", "SlipR" },
            { "D_DUCK", "Duck" },
            { "F_FNT", "Feint" },
        };

        private void Awake()
        {
            CacheReferences();
        }

        private void CacheReferences()
        {
            if (bodyAnimator == null) bodyAnimator = GetComponentInChildren<Animator>();
            _renderers = GetComponentsInChildren<Renderer>(true);
            _block = new MaterialPropertyBlock();
        }

        public void SetOpponent(Transform opponent)
        {
            _opponent = opponent;
        }

        public void ApplyState(BoxerState state, float deltaTime)
        {
            if (_renderers == null || _block == null) CacheReferences();

            Vector3 target = new Vector3(state.pos.x, floorY, state.pos.y);
            Vector3 forwardOffset = transform.forward * _lungeOffset;
            transform.position = Vector3.Lerp(
                transform.position,
                target + forwardOffset,
                1f - Mathf.Exp(-moveSharpness * deltaTime));

            // Hybrid facing: smoothly face opponent when aligned, preserve angle on pivots/whiffed heavies.
            float yaw = state.yaw;
            if (_opponent != null && state.lastAction != "M_PIVOT_L" && state.lastAction != "M_PIVOT_R")
            {
                Vector3 toOpponent = _opponent.position - transform.position;
                if (toOpponent.sqrMagnitude > 0.0001f) yaw = Mathf.Atan2(toOpponent.z, toOpponent.x);
            }
            Vector3 facing = new Vector3(Mathf.Cos(yaw), 0f, Mathf.Sin(yaw));
            if (facing.sqrMagnitude > 0.0001f)
            {
                Quaternion desired = Quaternion.LookRotation(facing, Vector3.up);
                transform.rotation = Quaternion.Slerp(
                    transform.rotation,
                    desired,
                    1f - Mathf.Exp(-turnSharpness * deltaTime));
            }

            _lungeOffset = Mathf.MoveTowards(_lungeOffset, 0f, deltaTime * 1.4f);
            _hitFlash = Mathf.MoveTowards(_hitFlash, 0f, deltaTime * 3.5f);
            _telegraph = Mathf.MoveTowards(_telegraph, !string.IsNullOrEmpty(state.windup) ? 1f : 0f, deltaTime * 5f);

            if (state.IsDown && _lastState != "Knockdown")
            {
                CrossFadeAll("Knockdown", 0.08f);
            }

            ApplyTint();
        }

        public void PlayAction(string action, bool telegraph)
        {
            string stateName;
            if (telegraph && (action == "A_HKR" || action == "A_UPP"))
            {
                stateName = "Windup";
                _telegraph = 1f;
            }
            else if (!ActionToState.TryGetValue(action ?? "N_IDL", out stateName))
            {
                stateName = "Idle";
            }

            switch (action)
            {
                case "A_JAB": _lungeOffset = 0.08f; break;
                case "A_CRS": _lungeOffset = 0.14f; break;
                case "A_HKL":
                case "A_HKR": _lungeOffset = 0.12f; break;
                case "A_UPP": _lungeOffset = 0.11f; break;
                case "A_BDY": _lungeOffset = 0.10f; break;
            }

            if (telegraph) _telegraph = 1f;
            CrossFadeAll(stateName, 0.06f);
        }

        public void OnHit(float damage, string outcome)
        {
            if (outcome == "hit" || outcome == "partial")
            {
                _hitFlash = 1f;
                CrossFadeAll("Hitstun", 0.04f);
            }
        }

        public void ResetVisuals()
        {
            _hitFlash = 0f;
            _telegraph = 0f;
            _lungeOffset = 0f;
            CrossFadeAll("Idle", 0.05f);
            ApplyTint();
        }

        private void CrossFadeAll(string stateName, float fadeSeconds)
        {
            _lastState = stateName;
            int hash = Animator.StringToHash(stateName);
            if (bodyAnimator != null && bodyAnimator.isActiveAndEnabled && bodyAnimator.HasState(0, hash))
            {
                bodyAnimator.CrossFadeInFixedTime(hash, fadeSeconds, 0, 0f);
            }
            if (fppAnimator != null && fppAnimator.isActiveAndEnabled && fppAnimator.HasState(0, hash))
            {
                fppAnimator.CrossFadeInFixedTime(hash, fadeSeconds, 0, 0f);
            }
        }

        private void ApplyTint()
        {
            if (_renderers == null || _block == null) return;
            Color tint = baseTint;
            if (_hitFlash > 0.01f) tint = Color.Lerp(baseTint, hitstunTint, _hitFlash * 0.7f);
            else if (_telegraph > 0.01f) tint = Color.Lerp(baseTint, telegraphTint, _telegraph * 0.45f);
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
