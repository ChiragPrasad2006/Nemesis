// Buffered player controls and KCD-style four-zone combat rosette.
using UnityEngine;

namespace Nemesis.Boxing
{
    public class PlayerInputHandler : MonoBehaviour
    {
        public bool inputEnabled = true;
        [Min(0.01f)] public float Sensitivity = 1f;
        [Range(0.05f, 0.5f)] public float zoneMouseThreshold = 0.16f;

        private string _buffered;
        private string _zone = "UP";
        private string _chargeZone;
        private float _chargeStarted;
        private float _defenseWindowUntil;
        private float _perfectBlockUntil;
        private float _perfectDodgeUntil;
        private float _masterCounterUntil;
        private string _dodgeAction;
        private string _followUpStrike;
        private bool _perfectBlockLatched;
        private bool _perfectDodgeLatched;

        public string Peek { get { return _buffered ?? "N_IDL"; } }
        public string ActiveZone { get { return _zone; } }
        public bool IsCharging { get { return inputEnabled && Input.GetMouseButton(0); } }
        public bool PerfectWindow { get { return Time.time <= _defenseWindowUntil; } }
        public bool PerfectBlockFlash { get { return _perfectBlockLatched || Time.time <= _perfectBlockUntil; } }
        public bool PerfectDodgeFlash { get { return _perfectDodgeLatched || Time.time <= _perfectDodgeUntil; } }
        public bool PerfectBlockLatched { get { return _perfectBlockLatched; } }
        public bool PerfectDodgeLatched { get { return _perfectDodgeLatched; } }
        public bool MasterCounterFlash { get { return Time.time <= _masterCounterUntil; } }
        public string DefenseAction { get; private set; }
        public string RiposteAction { get; private set; }
        public string DodgeAction { get { return _dodgeAction; } private set { _dodgeAction = value; } }
        public string MasterCounterAction { get; private set; }
        public float Charge01 { get { return _chargeZone == null ? 0f : Mathf.Clamp01((Time.time - _chargeStarted) / 0.18f); } }

        public void Clear()
        {
            ClearCombatFlags();
            _followUpStrike = _chargeZone = null;
            _defenseWindowUntil = _perfectBlockUntil = _perfectDodgeUntil = _masterCounterUntil = -1f;
            aim = Vector3.zero;
            _zone = "UP";
            _buffered = null;
            DefenseAction = null;
            RiposteAction = null;
            DodgeAction = null;
            MasterCounterAction = null;
        }

        public void SetEnabled(bool enabled)
        {
            inputEnabled = enabled;
            if (!enabled) Clear();
        }

        /// <summary>Open the short parry/dodge timing window for an incoming strike.</summary>
        public void OpenDefense(string action, float duration)
        {
            _defenseWindowUntil = Time.time + Mathf.Max(0f, duration);
        }

        public string Consume()
        {
            string action = _buffered ?? "N_IDL";
            _buffered = null;
            if (action == "F_FNT" && !string.IsNullOrEmpty(_followUpStrike))
                _buffered = _followUpStrike;
            else if (!string.IsNullOrEmpty(_followUpStrike))
                _followUpStrike = null;
            // Defence intent is held across each simulation tick, while timed
            // counter flags are consumed by the resolver and cleared there.
            return action;
        }

        public void ClearCombatFlags()
        {
            RiposteAction = null;
            DodgeAction = null;
            MasterCounterAction = null;
            _dodgeAction = null;
            _perfectBlockLatched = false;
            _perfectDodgeLatched = false;
        }

        private void Update()
        {
            if (!inputEnabled || Time.timeScale <= 0f) return;
            ReadZone();
            ReadAttacks();
            ReadDefense();
            ReadMovementActions();
            if (Input.GetMouseButton(1)) DefenseAction = _zone == "DOWN" ? "D_BLK_LO" : "D_BLK_HI";
            else if (!Input.GetKey(KeyCode.Space)) DefenseAction = null;
        }

        private Transform leftArm, rightArm;
        private Vector3 aim;
        private void Start()
        {
            foreach (Transform bone in GetComponentsInChildren<Transform>(true))
            {
                if (bone.name == "UpperArm.L") leftArm = bone;
                if (bone.name == "UpperArm.R") rightArm = bone;
            }
        }

        private void LateUpdate()
        {
            if (!inputEnabled || leftArm == null || rightArm == null || Time.timeScale == 0f) return;
            float side = _zone == "LEFT" ? -1f : _zone == "RIGHT" ? 1f : 0f;
            float lift = _zone == "DOWN" ? 6f : _zone == "UP" ? -3f : 0f;
            bool guarding = DefenseAction != null;
            Vector3 offset = guarding ? Vector3.zero : new Vector3(lift, side * 5f, Charge01 * 12f);
            aim = Vector3.Lerp(aim, offset, 1f - Mathf.Exp(-9f * Time.deltaTime));
            // Apply the small guard offset on top of this frame's sampled skeletal pose.
            leftArm.rotation = Quaternion.AngleAxis(aim.y - aim.z, transform.up)
                * Quaternion.AngleAxis(aim.x, transform.right) * leftArm.rotation;
            rightArm.rotation = Quaternion.AngleAxis(aim.y + aim.z, transform.up)
                * Quaternion.AngleAxis(aim.x, transform.right) * rightArm.rotation;
        }

        private void ReadZone()
        {
            Vector2 delta = new Vector2(Input.GetAxisRaw("Mouse X"), Input.GetAxisRaw("Mouse Y")) * Sensitivity;
            if (Mathf.Abs(delta.x) > Mathf.Abs(delta.y)) delta.y = 0f;
            if (delta.y > zoneMouseThreshold) _zone = "UP";
            else if (delta.y < -zoneMouseThreshold) _zone = "DOWN";
            else if (delta.x < -zoneMouseThreshold) _zone = "LEFT";
            else if (delta.x > zoneMouseThreshold) _zone = "RIGHT";
        }

        private void ReadAttacks()
        {
            if (Input.GetMouseButtonDown(0))
            {
                _chargeZone = _zone;
                _chargeStarted = Time.time;
            }

            // A charge that changes angle is a feint, then the new angle is
            // queued as the next cancellable attack.
            if (Input.GetMouseButton(0) && _chargeZone != null && _zone != _chargeZone)
            {
                _buffered = "F_FNT";
                _chargeZone = _zone;
                _chargeStarted = Time.time;
            }

            if (Input.GetMouseButtonUp(0) && _chargeZone != null)
            {
                bool charged = Time.time - _chargeStarted > 0.18f;
                string action = StrikeFor(_zone, charged);
                string redHeavyZone = RedHeavyZone();
                if (!string.IsNullOrEmpty(redHeavyZone) && IsOpposite(_zone, redHeavyZone))
                {
                    MasterCounterAction = action;
                    _masterCounterUntil = Time.time + 0.32f;
                }
                else if (_buffered == "F_FNT")
                {
                    // Feint resolves this tick; follow-up strike is buffered
                    // for the next cancellation opportunity.
                    _buffered = "F_FNT";
                    _followUpStrike = action;
                }
                else _buffered = action;
                _chargeZone = null;
            }

            if (Input.GetMouseButtonDown(1))
            {
                if (PerfectWindow)
                {
                    RiposteAction = _zone == "DOWN" ? "D_BLK_LO" : "D_BLK_HI";
                    _perfectBlockLatched = true;
                    _perfectBlockUntil = Time.time + 0.24f;
                }
                else DefenseAction = _zone == "DOWN" ? "D_BLK_LO" : "D_BLK_HI";
            }
            if (Input.GetMouseButtonUp(1)) DefenseAction = null;

            // Optional direct accessibility bindings.
            if (Input.GetKeyDown(KeyCode.Alpha1)) _buffered = "A_HKL";
            if (Input.GetKeyDown(KeyCode.Alpha2)) _buffered = "A_HKR";
            if (Input.GetKeyDown(KeyCode.Alpha3)) _buffered = "A_UPP";
            if (Input.GetKeyDown(KeyCode.Alpha4)) _buffered = "A_BDY";
        }

        private void ReadDefense()
        {
            if (Input.GetKeyDown(KeyCode.Space))
            {
                string dodge = null;
                if (Input.GetKey(KeyCode.A)) dodge = "D_SLIP_L";
                else if (Input.GetKey(KeyCode.D)) dodge = "D_SLIP_R";
                else if (Input.GetKey(KeyCode.C) || Input.GetKey(KeyCode.LeftControl) || Input.GetKey(KeyCode.RightControl)) dodge = "D_DUCK";
                else if (Input.GetKey(KeyCode.S)) dodge = "M_DASH";
                if (!string.IsNullOrEmpty(dodge))
                {
                    if (PerfectWindow) { _dodgeAction = dodge; _perfectDodgeLatched = true; _perfectDodgeUntil = Time.time + 0.24f; }
                    _buffered = dodge;
                }
                else DefenseAction = "D_BLK_HI";
            }
            if ((Input.GetKeyDown(KeyCode.LeftControl) || Input.GetKeyDown(KeyCode.RightControl)) && !Input.GetKey(KeyCode.Space))
                _buffered = "D_BLK_LO";
            if (Input.GetKeyDown(KeyCode.Z)) _buffered = "D_SLIP_L";
            if (Input.GetKeyDown(KeyCode.X)) _buffered = "D_SLIP_R";
            if (Input.GetKeyDown(KeyCode.C)) _buffered = "D_DUCK";
            if (Input.GetKeyDown(KeyCode.F)) _buffered = "F_FNT";
        }

        private void ReadMovementActions()
        {
            bool shift = Input.GetKey(KeyCode.LeftShift) || Input.GetKey(KeyCode.RightShift);
            if (shift && Input.GetKeyDown(KeyCode.S)) _buffered = "M_DASH";
            if (Input.GetKeyDown(KeyCode.Q)) _buffered = "M_PIVOT_L";
            if (Input.GetKeyDown(KeyCode.E)) _buffered = "M_PIVOT_R";
            if (Input.GetKeyDown(KeyCode.G)) _buffered = "M_CUT_IN";
        }

        private static string StrikeFor(string zone, bool charged)
        {
            switch (zone)
            {
                case "LEFT": return "A_HKL";
                case "RIGHT": return "A_HKR";
                case "DOWN": return charged ? "A_UPP" : "A_BDY";
                default: return charged ? "A_CRS" : "A_JAB";
            }
        }

        private string RedHeavyZone()
        {
            MatchManager match = FindAnyObjectByType<MatchManager>();
            if (match == null || !match.RedWindup || match.red == null) return null;
            string heavy = match.red.State.windup;
            return heavy == "A_HKR" ? "RIGHT" : (heavy == "A_UPP" ? "DOWN" : null);
        }

        private static bool IsOpposite(string a, string b)
        {
            return (a == "UP" && b == "DOWN") || (a == "DOWN" && b == "UP") ||
                   (a == "LEFT" && b == "RIGHT") || (a == "RIGHT" && b == "LEFT");
        }
    }
}
