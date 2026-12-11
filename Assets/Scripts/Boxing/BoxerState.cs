// Mirror of boxing_sim/boxing_sim/boxer.py. pos.y is the simulator's z axis.
using System.Collections.Generic;
using UnityEngine;

namespace Nemesis.Boxing
{
    [System.Serializable]
    public class BoxerState
    {
        public string tag = "blue";
        public Vector2 pos = Vector2.zero;
        public float yaw;
        public float hp = 100f;
        public float stamina = 100f;
        public float guard = 100f;
        public int stagger;
        public int hitstun;
        public string windup;          // heavy strike queued for the next tick
        public int streak;
        public readonly List<string> chainSeq = new List<string>();
        public string counterKind;     // defence that earned a counter window
        public string exposed;         // pending ANG_* flank token
        public string lastAction = "N_IDL";
        public Vector2 lastVel = Vector2.zero;
        public float damageDealt;
        public float damageTaken;
        public int landed;
        public int evaded;
        public int blocked;

        public BoxerState() { }

        public BoxerState(string tag, Vector2 start)
        {
            this.tag = tag;
            pos = start;
        }

        public void ResetPosition()
        {
            pos = Vector2.zero;
            lastVel = Vector2.zero;
        }

        // Between-round recovery, same numbers as Boxer.round_reset.
        public void RoundReset(float offset)
        {
            pos = new Vector2(offset, 0f);
            lastVel = Vector2.zero;
            stamina = Mathf.Min(100f, stamina + 25f);
            guard = Mathf.Min(100f, guard + 20f);
            stagger = 0;
            hitstun = 0;
            windup = null;
            streak = 0;
            chainSeq.Clear();
            counterKind = null;
            exposed = null;
            lastAction = "N_IDL";
        }

        public void FullReset()
        {
            hp = 100f;
            stamina = 100f;
            guard = 100f;
            stagger = 0;
            hitstun = 0;
            windup = null;
            streak = 0;
            chainSeq.Clear();
            counterKind = null;
            exposed = null;
            lastAction = "N_IDL";
            lastVel = Vector2.zero;
            damageDealt = 0f;
            damageTaken = 0f;
            landed = 0;
            evaded = 0;
            blocked = 0;
        }

        public bool IsDown { get { return hp <= 0f; } }
    }
}
