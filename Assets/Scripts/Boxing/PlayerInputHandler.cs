// Blue player controls. Input edges are buffered and consumed once per tick,
// so a press between ticks is never lost.
using UnityEngine;

namespace Nemesis.Boxing
{
    public class PlayerInputHandler : MonoBehaviour
    {
        public bool inputEnabled = true;

        private string _buffered;

        public string Peek { get { return _buffered ?? "N_IDL"; } }

        public void Clear()
        {
            _buffered = null;
        }

        public void SetEnabled(bool enabled)
        {
            inputEnabled = enabled;
            if (!enabled) Clear();
        }

        private void Update()
        {
            if (!inputEnabled) return;
            string action = ReadKeys();
            if (action != null) _buffered = action;
        }

        public string Consume()
        {
            string action = _buffered ?? "N_IDL";
            _buffered = null;
            return action;
        }

        private string ReadKeys()
        {
            bool shift = Input.GetKey(KeyCode.LeftShift) || Input.GetKey(KeyCode.RightShift);

            // Strikes (mouse + number row).
            if (Input.GetMouseButtonDown(0)) return "A_JAB";
            if (Input.GetMouseButtonDown(1)) return "A_CRS";
            if (Input.GetKeyDown(KeyCode.Alpha1)) return "A_HKL";
            if (Input.GetKeyDown(KeyCode.Alpha2)) return "A_HKR";
            if (Input.GetKeyDown(KeyCode.Alpha3)) return "A_UPP";
            if (Input.GetKeyDown(KeyCode.Alpha4)) return "A_BDY";

            // Defence.
            if (Input.GetKeyDown(KeyCode.Space)) return "D_BLK_HI";
            if (Input.GetKeyDown(KeyCode.LeftControl) || Input.GetKeyDown(KeyCode.RightControl)) return "D_BLK_LO";
            if (Input.GetKeyDown(KeyCode.Z)) return "D_SLIP_L";
            if (Input.GetKeyDown(KeyCode.X)) return "D_SLIP_R";
            if (Input.GetKeyDown(KeyCode.C)) return "D_DUCK";
            if (Input.GetKeyDown(KeyCode.F)) return "F_FNT";

            // Movement.
            if (shift && Input.GetKeyDown(KeyCode.S)) return "M_DASH";
            if (Input.GetKeyDown(KeyCode.W)) return "M_IN";
            if (Input.GetKeyDown(KeyCode.S)) return "M_OUT";
            if (Input.GetKeyDown(KeyCode.A)) return "M_CL";
            if (Input.GetKeyDown(KeyCode.D)) return "M_CR";
            if (Input.GetKeyDown(KeyCode.Q)) return "M_PIVOT_L";
            if (Input.GetKeyDown(KeyCode.E)) return "M_PIVOT_R";
            if (Input.GetKeyDown(KeyCode.G)) return "M_CUT_IN";

            return null;
        }
    }
}
