// True First-Person (FPP) boxer camera with 3rd-person Ring-Side toggle (V key).
// FPP is default on Play: camera sits at Blue's brow/eye height (~1.62m) looking
// out through Blue's real rigged body, shoulders, arms, and red boxing gloves.
// Only BlueHead is on the PlayerBody layer (culled in FPP) so you see your real
// muscular arms and gloves punch without any fake capsule arms or head clipping.
using UnityEngine;

namespace Nemesis.Boxing
{
    [DefaultExecutionOrder(150)]
    [RequireComponent(typeof(Camera))]
    public class BoxerCameraController : MonoBehaviour
    {
        public BoxerController blue;
        public BoxerController red;
        public string playerBodyLayerName = "PlayerBody";
        public bool startInFpp = true;

        [Header("FPP Framing")]
        public float eyeHeight = 1.64f;
        public float lookTargetHeight = 1.28f;
        public float fppFov = 78f;
        public float fppNearClip = 0.03f;
        public float fppForwardOffset = 0.09f;

        [Header("3rd-Person Ring-Side Framing")]
        public Vector3 tppPosition = new Vector3(0.9f, 2.05f, -5.6f);
        public Vector3 tppLookAt = new Vector3(0f, 1.05f, 0f);
        public float tppFov = 46f;

        private Camera _cam;
        private bool _isFpp = true;
        private int _playerBodyLayer = -1;
        private int _baseMask;

        private float _slipOffset;
        private float _slipRoll;
        private float _duckOffset;
        private float _fovKick;
        private float _shakeAmp;
        private float _recoilPitch;
        private float _blend;

        public bool IsFpp { get { return _isFpp; } }

        private void Awake()
        {
            _cam = GetComponent<Camera>();
            _baseMask = _cam.cullingMask;
            _playerBodyLayer = LayerMask.NameToLayer(playerBodyLayerName);
        }

        private void Start()
        {
            SetMode(startInFpp, true);
        }

        private void Update()
        {
            if (Time.timeScale > 0f && Input.GetKeyDown(KeyCode.V))
            {
                SetMode(!_isFpp, false);
            }
        }

        public void SetMode(bool fpp, bool instant)
        {
            _isFpp = fpp;
            if (_cam == null) _cam = GetComponent<Camera>();
            if (_baseMask == 0 && _cam != null) _baseMask = _cam.cullingMask != 0 ? _cam.cullingMask : ~0;
            if (_playerBodyLayer < 0) _playerBodyLayer = LayerMask.NameToLayer(playerBodyLayerName);

            if (_playerBodyLayer >= 0)
            {
                int bit = 1 << _playerBodyLayer;
                _cam.cullingMask = fpp ? (_baseMask & ~bit) : (_baseMask | bit);
            }

            _cam.nearClipPlane = fpp ? fppNearClip : 0.05f;
            if (instant)
            {
                _blend = fpp ? 1f : 0f;
                ApplyCameraPose(1f);
            }
        }

        public void OnAction(string action)
        {
            switch (action)
            {
                case "D_SLIP_L":
                    _slipOffset = -0.22f;
                    _slipRoll = 8.5f;
                    break;
                case "D_SLIP_R":
                    _slipOffset = 0.22f;
                    _slipRoll = -8.5f;
                    break;
                case "D_DUCK":
                    _duckOffset = -0.34f;
                    break;
                case "M_DASH":
                    _fovKick = 5.5f;
                    break;
                case "A_HKR":
                case "A_UPP":
                    _fovKick = 3.5f;
                    break;
            }
        }

        public void ResetEffects()
        {
            _slipOffset = _slipRoll = _duckOffset = _fovKick = _shakeAmp = _recoilPitch = 0f;
        }

        public void FightKick() => _fovKick = 6f;

        public void AddShake(float amplitude)
        {
            _shakeAmp = Mathf.Max(_shakeAmp, amplitude);
        }

        public void AddRecoil(float pitchDegrees)
        {
            _recoilPitch = Mathf.Clamp(_recoilPitch + pitchDegrees, -12f, 12f);
            AddShake(0.011f * Mathf.Abs(pitchDegrees));
        }

        private void LateUpdate()
        {
            float targetBlend = _isFpp ? 1f : 0f;
            _blend = Mathf.Lerp(_blend, targetBlend, 1f - Mathf.Exp(-10f * Time.deltaTime));

            _slipOffset = Mathf.MoveTowards(_slipOffset, 0f, Time.deltaTime * 0.9f);
            _slipRoll = Mathf.MoveTowards(_slipRoll, 0f, Time.deltaTime * 32f);
            _duckOffset = Mathf.MoveTowards(_duckOffset, 0f, Time.deltaTime * 1.15f);
            _fovKick = Mathf.MoveTowards(_fovKick, 0f, Time.deltaTime * 14f);
            _shakeAmp *= Mathf.Exp(-17f * Time.deltaTime);
            _recoilPitch = Mathf.MoveTowards(_recoilPitch, 0f, Time.deltaTime * 28f);

            ApplyCameraPose(Time.deltaTime);
        }

        private void ApplyCameraPose(float dt)
        {
            if (_cam == null) return;

            Vector3 fppPos = transform.position;
            Quaternion fppRot = transform.rotation;

            if (blue != null && red != null)
            {
                Vector3 toRed = red.transform.position - blue.transform.position;
                toRed.y = 0f;
                Vector3 forward = toRed.sqrMagnitude > 0.001f ? toRed.normalized : blue.transform.forward;
                if (blue.FreeLook) forward = blue.transform.forward;
                Vector3 right = Vector3.Cross(Vector3.up, forward).normalized;

                float bobY = Mathf.Sin(Time.time * 5.2f) * 0.015f;
                float bobX = Mathf.Cos(Time.time * 2.6f) * 0.008f;

                fppPos = blue.transform.position
                    + Vector3.up * (eyeHeight + _duckOffset + bobY)
                    + forward * fppForwardOffset
                    + right * (_slipOffset + bobX);

                Vector3 lookTarget = red.transform.position + Vector3.up * (lookTargetHeight + _duckOffset * 0.25f);
                if (blue.FreeLook) lookTarget = blue.transform.position + forward * 1.8f + Vector3.up * lookTargetHeight;
                fppRot = Quaternion.LookRotation(lookTarget - fppPos, Vector3.up)
                    * Quaternion.Euler(_recoilPitch, 0f, _slipRoll);
            }

            Vector3 focus = tppLookAt;
            Vector3 ringside = tppPosition;
            if (blue != null && red != null)
            {
                Vector3 mid = (blue.transform.position + red.transform.position) * .5f;
                mid.y = 0f;
                focus += mid;
                float distance = Vector3.Distance(blue.transform.position, red.transform.position);
                ringside = focus + (tppPosition - tppLookAt).normalized * Mathf.Max(4.2f, distance * .95f + 1.6f);
            }
            Quaternion tppRot = Quaternion.LookRotation(focus - ringside, Vector3.up);

            Vector3 pos = Vector3.Lerp(ringside, fppPos, _blend);
            Quaternion rot = Quaternion.Slerp(tppRot, fppRot, _blend);

            if (_shakeAmp > 0.0005f)
            {
                float phase = Time.time * 84f;
                pos += rot * new Vector3(Mathf.Sin(phase), Mathf.Cos(phase * .76f), -.4f) * _shakeAmp;
                rot *= Quaternion.Euler(0f, 0f, Mathf.Sin(phase * .8f) * _shakeAmp * 23f);
            }

            transform.position = pos;
            transform.rotation = rot;
            _cam.fieldOfView = Mathf.Lerp(tppFov, fppFov, _blend) + _fovKick;
        }
    }
}
