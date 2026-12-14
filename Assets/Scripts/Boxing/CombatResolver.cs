// Exact mirror of boxing_sim/boxing_sim/resolution.py: simultaneous tick
// resolution, stamina cost doubling, one-tick heavy windup, chain/counter
// multipliers, guard break and stagger.
using System;
using System.Collections.Generic;
using UnityEngine;

namespace Nemesis.Boxing
{
    public class StrikeEffect
    {
        public string tag;        // "blue" | "red"
        public string action;
        public string outcome;    // hit | block | partial | evade | whiff
        public float hpLoss;
        public float guardLoss;
        public int defenderStagger;
        public string defenderCounter;
        public bool attackerExposed;
        public bool chainLanded;
    }

    public class TurnEvents
    {
        public string blueAction = "N_IDL";
        public string redAction = "N_IDL";
        public string resolvedBlue = "N_IDL";
        public string resolvedRed = "N_IDL";
        public readonly List<string> events = new List<string>();
        public bool blueStaggered;
        public bool redStaggered;
        public bool perfectBlock;
        public bool perfectDodge;
        public bool masterCounter;
    }

    public static class CombatResolver
    {
        public const float StrikeSlack = 0.10f;
        public const float BlockChip = 0.10f;
        public const float PartialFactor = 0.40f;
        public const float GuardBreakReset = 45f;
        public const float GuardChipLoss = 0.4f;
        public const float StaggerDamage = 0.55f;
        public const float HeavyStaggerDamage = 0.85f;
        public const float FootworkReachPenalty = 0.28f;
        public const float StaminaRegen = 6.5f;
        public const float IdleBonusRegen = 3.0f;
        public const int DoubleCostStreak = 4;
        public const float CounterStaminaRefund = 2.0f;

        private static float Clamp(float v)
        {
            return Mathf.Clamp(v, 0f, 100f);
        }

        private static void PayStamina(BoxerState boxer, string action)
        {
            var spec = BoxingActions.Spec(action);
            if (spec.stamina == 0f) return;
            float mult = boxer.streak >= DoubleCostStreak ? 2f : 1f;
            boxer.stamina = Mathf.Max(0f, boxer.stamina - spec.stamina * mult);
        }

        private static void ApplyMovement(BoxerState boxer, BoxerState other, string action)
        {
            float dx = other.pos.x - boxer.pos.x;
            float dz = other.pos.y - boxer.pos.y;
            float dist = Mathf.Sqrt(dx * dx + dz * dz);
            if (dist < 1e-6f) dist = 1e-6f;
            float ux = dx / dist, uz = dz / dist;
            float px = -uz, pz = ux; // left-hand perpendicular

            float vx = 0f, vz = 0f;
            switch (action)
            {
                case "M_IN": vx = ux * 0.32f; vz = uz * 0.32f; break;
                case "M_OUT": vx = -ux * 0.32f; vz = -uz * 0.32f; break;
                case "M_CL": vx = px * 0.30f; vz = pz * 0.30f; break;
                case "M_CR": vx = -px * 0.30f; vz = -pz * 0.30f; break;
                case "M_DASH": vx = -ux * 0.85f; vz = -uz * 0.85f; break;
                case "M_CUT_IN": vx = ux * 0.52f + px * 0.14f; vz = uz * 0.52f + pz * 0.14f; break;
                case "M_PIVOT_L":
                case "M_PIVOT_R":
                    float side = action.EndsWith("_L") ? 1f : -1f;
                    vx = px * 0.22f * side;
                    vz = pz * 0.22f * side;
                    string atag = boxer.tag == "blue" ? "B" : "R";
                    string flank = side > 0f ? "L" : "R";
                    boxer.exposed = "ANG_" + atag + "_FLANK_" + flank;
                    break;
            }

            Vector2 previous = boxer.pos;
            boxer.pos = RingGeometry.ClampPoint(previous + new Vector2(vx, vz));
            boxer.lastVel = boxer.pos - previous;
        }

        private static StrikeEffect StrikeEffectFor(
            BoxerState attacker, BoxerState defender, string action, string defence,
            bool defenderCanDefend, string attackerCounter, bool perfectBlock = false,
            float counterBonus = 1f, bool perfectDodge = false, string perfectDodgeAction = null)
        {
            string tag = attacker.tag;
            var spec = BoxingActions.Spec(action);

            // Footwork beats a punch: a moving defender is a lead target.
            float effectiveReach = spec.reach;
            if (BoxingActions.Spec(defence).kind == "move") effectiveReach -= FootworkReachPenalty;
            if (!perfectDodge && RingGeometry.Distance(attacker.pos, defender.pos) > effectiveReach + StrikeSlack)
            {
                return new StrikeEffect { tag = tag, action = action, outcome = "whiff", attackerExposed = spec.heavy };
            }

            string outcome = perfectBlock ? "block" : (perfectDodge ? "evade" : (defenderCanDefend ? BoxingActions.DefenseOutcome(defence, action) : "hit"));
            if (outcome == "evade")
            {
                return new StrikeEffect { tag = tag, action = action, outcome = "evade", defenderCounter = perfectDodge ? perfectDodgeAction : defence };
            }

            float dmgMult, guardMult;
            bool chainHit = BoxingActions.ChainBonus(attacker.chainSeq, action, out dmgMult, out guardMult);
            float dmg = spec.damage * dmgMult * BoxingActions.CounterMultiplier(attackerCounter, action) * counterBonus;
            float gdmg = perfectBlock ? 0f : spec.guardDamage * guardMult;
            if (defender.guard <= BoxingActions.LowStaminaGate) dmg *= 1.2f;

            if (outcome == "block")
            {
                return new StrikeEffect
                {
                    tag = tag, action = action, outcome = "block",
                    hpLoss = perfectBlock ? 0f : dmg * BlockChip, guardLoss = gdmg, chainLanded = chainHit,
                };
            }
            if (outcome == "partial")
            {
                return new StrikeEffect
                {
                    tag = tag, action = action, outcome = "partial",
                    hpLoss = dmg * PartialFactor,
                    guardLoss = gdmg * PartialFactor * 0.6f,
                    chainLanded = chainHit,
                };
            }

            int stagger = 0;
            if (dmg >= StaggerDamage) stagger = 1;
            if (dmg >= HeavyStaggerDamage) stagger = 2;
            if (defender.guard - gdmg * 0.5f <= 0f) stagger = Math.Max(stagger, 2);
            return new StrikeEffect
            {
                tag = tag, action = action, outcome = "hit",
                hpLoss = dmg, guardLoss = gdmg * 0.5f, defenderStagger = stagger, chainLanded = true,
            };
        }

        public static void Trim(List<string> seq)
        {
            while (seq.Count > 3) seq.RemoveAt(0);
        }

        public static TurnEvents Resolve(
            BoxerState blue, BoxerState red, string blueAction, string redAction, System.Random rng,
            PlayerInputHandler input = null)
        {
            var ev = new TurnEvents { blueAction = blueAction, redAction = redAction };

            // Held guard and timed responses are attached to the normal action
            // tokens so the training vocabulary and serialized schema stay fixed.
            if (input != null)
            {
                if (!string.IsNullOrEmpty(input.DefenseAction)) blueAction = input.DefenseAction;
                if (!string.IsNullOrEmpty(input.DodgeAction)) blueAction = input.DodgeAction;
                if (!string.IsNullOrEmpty(input.RiposteAction)) blueAction = input.RiposteAction;
                if (!string.IsNullOrEmpty(input.MasterCounterAction)) blueAction = input.MasterCounterAction;
            }

            bool bRelease = !string.IsNullOrEmpty(blue.windup);
            bool rRelease = !string.IsNullOrEmpty(red.windup);
            string bAct = bRelease ? blue.windup : blueAction;
            string rAct = rRelease ? red.windup : redAction;
            if (bRelease) blue.windup = null;
            if (rRelease) red.windup = null;

            // A stagger consumes the tick.
            if (blue.stagger > 0)
            {
                blue.stagger--;
                bAct = "N_IDL";
                bRelease = false;
                ev.blueStaggered = true;
            }
            if (red.stagger > 0)
            {
                red.stagger--;
                rAct = "N_IDL";
                rRelease = false;
                ev.redStaggered = true;
            }
            if (blue.hitstun > 0) blue.hitstun--;
            if (red.hitstun > 0) red.hitstun--;

            // Legality (stamina gate) and counter windows.
            if (!bRelease && !BoxingActions.IsLegal(bAct, blue.stamina)) bAct = "N_IDL";
            if (!rRelease && !BoxingActions.IsLegal(rAct, red.stamina)) rAct = "N_IDL";
            string bCounter = blue.counterKind;
            string rCounter = red.counterKind;
            var bSpec = BoxingActions.Spec(bAct);
            var rSpec = BoxingActions.Spec(rAct);
            bool canRespond = input != null && !ev.blueStaggered && !bRelease && rSpec.kind == "strike";
            bool inReach = RingGeometry.Distance(red.pos, blue.pos) <= rSpec.reach + StrikeSlack;
            bool perfectBlock = canRespond && inReach && input.PerfectBlockLatched && bAct == input.RiposteAction;
            bool perfectDodge = canRespond && inReach && input.PerfectDodgeLatched && bAct == input.DodgeAction;
            bool masterCounter = canRespond && rRelease && bAct == input.MasterCounterAction;
            blue.counterKind = null;
            red.counterKind = null;

            // Movement (simultaneous, positional opponent reading).
            bool continuousBlueMove = input != null && (bAct == "M_IN" || bAct == "M_OUT" || bAct == "M_CL" || bAct == "M_CR");
            if (bSpec.kind == "move" && !continuousBlueMove) ApplyMovement(blue, red, bAct);
            else if (!continuousBlueMove) blue.lastVel = Vector2.zero;
            if (rSpec.kind == "move") ApplyMovement(red, blue, rAct); else red.lastVel = Vector2.zero;

            if (!bRelease && !perfectBlock) PayStamina(blue, bAct);
            if (!rRelease) PayStamina(red, rAct);

            // Heavy windups. A heavy cancels instantly out of a landed chain or a counter window.
            bool bImmediate = bSpec.heavy && (bCounter != null || BoxingActions.IsChainPrefix(blue.chainSeq));
            bool rImmediate = rSpec.heavy && (rCounter != null || BoxingActions.IsChainPrefix(red.chainSeq));
            bool bPending = bSpec.heavy && !bRelease && !bImmediate;
            bool rPending = rSpec.heavy && !rRelease && !rImmediate;
            if (bPending)
            {
                blue.windup = bAct;
                ev.events.Add("blue_windup:" + bAct);
            }
            if (rPending)
            {
                red.windup = rAct;
                ev.events.Add("red_windup:" + rAct);
            }

            // Strikes, computed on the pre-damage snapshot.
            var effects = new List<StrikeEffect>(2);
            bool bStriking = bSpec.kind == "strike" && !bPending;
            bool rStriking = rSpec.kind == "strike" && !rPending;
            if (bStriking)
            {
                float blueBonus = masterCounter ? 1.5f : (bCounter == "PERFECT_BLOCK" ? 1.35f :
                    (bCounter == "PERFECT_DODGE" ? 1.45f : 1f));
                string counterToken = masterCounter || perfectDodge ? null : bCounter;
                effects.Add(StrikeEffectFor(blue, red, bAct, rAct, red.stagger == 0 && !rPending, counterToken, false, blueBonus));
            }
            if (rStriking)
            {
                effects.Add(StrikeEffectFor(red, blue, rAct, bAct, blue.stagger == 0 && !bPending, rCounter,
                    perfectBlock, 1f, perfectDodge, input != null ? input.DodgeAction : null));
            }

            // Simultaneous strike priority: A_JAB interrupts A_HKL; A_UPP crushes A_BDY.
            if (effects.Count == 2)
            {
                StrikeEffect eB = effects[0], eR = effects[1];
                if (masterCounter && eB.outcome == "hit")
                {
                    effects[1] = new StrikeEffect { tag = eR.tag, action = eR.action, outcome = "whiff" };
                    ev.events.Add("master_counter_interrupt");
                }
                else if (eB.action == "A_JAB" && eR.action == "A_HKL" && eB.outcome == "hit")
                {
                    effects[1] = new StrikeEffect { tag = eR.tag, action = eR.action, outcome = "whiff" };
                }
                else if (eR.action == "A_JAB" && eB.action == "A_HKL" && eR.outcome == "hit")
                {
                    effects[0] = new StrikeEffect { tag = eB.tag, action = eB.action, outcome = "whiff" };
                }
                else if (eB.action == "A_UPP" && eR.action == "A_BDY" && eB.outcome == "hit")
                {
                    effects[1] = new StrikeEffect { tag = eR.tag, action = eR.action, outcome = "whiff" };
                }
                else if (eR.action == "A_UPP" && eB.action == "A_BDY" && eR.outcome == "hit")
                {
                    effects[0] = new StrikeEffect { tag = eB.tag, action = eB.action, outcome = "whiff" };
                }
            }

            // Apply.
            bool blueEvaded = false, redEvaded = false;
            for (int i = 0; i < effects.Count; i++)
            {
                StrikeEffect eff = effects[i];
                BoxerState attacker = eff.tag == "blue" ? blue : red;
                BoxerState defender = eff.tag == "blue" ? red : blue;
                ev.events.Add(eff.tag + ":" + eff.outcome + ":" + eff.action);

                if (eff.outcome == "whiff")
                {
                    attacker.chainSeq.Clear();
                    if (eff.attackerExposed)
                    {
                        string tag = attacker.tag == "blue" ? "B" : "R";
                        string side = RingGeometry.FlankSide(attacker.pos, defender.pos, attacker.yaw);
                        attacker.exposed = "ANG_" + tag + "_FLANK_" + side;
                    }
                    continue;
                }
                if (eff.outcome == "evade")
                {
                    if (perfectDodge && defender.tag == "blue")
                    {
                        ev.perfectDodge = true;
                        ev.events.Add("blue:perfect_dodge");
                    }
                    defender.evaded++;
                    if (defender.tag == "blue") blueEvaded = true; else redEvaded = true;
                    defender.chainSeq.Clear();
                    if (!string.IsNullOrEmpty(eff.defenderCounter))
                    {
                        defender.chainSeq.Add(eff.defenderCounter);
                    }
                    defender.counterKind = defender.tag == "blue" && perfectDodge ? "PERFECT_DODGE" : eff.defenderCounter;
                    defender.stamina = Mathf.Min(100f, defender.stamina + CounterStaminaRefund);
                    attacker.chainSeq.Clear();
                    if (BoxingActions.Spec(eff.action).heavy)
                    {
                        string tag = attacker.tag == "blue" ? "B" : "R";
                        string side = RingGeometry.FlankSide(attacker.pos, defender.pos, attacker.yaw);
                        attacker.exposed = "ANG_" + tag + "_FLANK_" + side;
                    }
                    continue;
                }

                defender.hp = Mathf.Max(0f, defender.hp - eff.hpLoss);
                defender.guard = Mathf.Max(0f, defender.guard - eff.guardLoss);
                defender.damageTaken += eff.hpLoss;
                attacker.damageDealt += eff.hpLoss;
                if (eff.action == "A_BDY")
                {
                    float drain = eff.outcome == "hit" ? 6f : (eff.outcome == "partial" ? 3f : 0f);
                    if (drain > 0f) defender.stamina = Mathf.Max(0f, defender.stamina - drain);
                }
                if (eff.outcome == "hit")
                {
                    defender.hitstun = 1;
                    if (masterCounter && eff.tag == "blue")
                    {
                        defender.stagger = Math.Max(defender.stagger, 1);
                        ev.masterCounter = true;
                        ev.events.Add("blue:master_counter:" + bAct);
                    }
                    if ((eff.tag == "blue" ? bCounter : rCounter) != null && !masterCounter)
                        ev.events.Add(eff.tag + ":counter:" + eff.action);
                    attacker.landed++;
                    if (eff.defenderStagger > 0) defender.stagger = Mathf.Max(defender.stagger, eff.defenderStagger);
                }
                else if (eff.outcome == "block")
                {
                    defender.blocked++;
                    if (perfectBlock && defender.tag == "blue")
                    {
                        ev.perfectBlock = true;
                        ev.events.Add("blue:perfect_block");
                        defender.counterKind = "PERFECT_BLOCK";
                    }
                    if (!(perfectBlock && defender.tag == "blue"))
                    {
                        defender.stamina = Mathf.Max(0f, defender.stamina - 3f);
                        defender.guard = Mathf.Max(0f, defender.guard - GuardChipLoss);
                    }
                }
                attacker.chainSeq.Add(eff.action);
                Trim(attacker.chainSeq);
                if (defender.guard <= 0f)
                {
                    defender.guard = GuardBreakReset;
                    defender.stagger = Mathf.Max(defender.stagger, 2);
                    defender.hp = Mathf.Max(0f, defender.hp - 1.2f);
                    ev.events.Add("guard_break:" + defender.tag);
                }
            }

            // Feint bait interaction.
            if (bAct == "F_FNT" && (rAct == "D_SLIP_L" || rAct == "D_SLIP_R" || rAct == "D_DUCK") &&
                RingGeometry.Distance(blue.pos, red.pos) <= 2.2f)
            {
                red.stamina = Mathf.Max(0f, red.stamina - 3f);
                red.hitstun = 1;
            }
            if (rAct == "F_FNT" && (bAct == "D_SLIP_L" || bAct == "D_SLIP_R" || bAct == "D_DUCK") &&
                RingGeometry.Distance(blue.pos, red.pos) <= 2.2f)
            {
                blue.stamina = Mathf.Max(0f, blue.stamina - 3f);
                blue.hitstun = 1;
            }

            // Recovery / streak reset.
            ApplyRecovery(blue, bAct, blueEvaded, ev);
            ApplyRecovery(red, rAct, redEvaded, ev);

            blue.hp = Clamp(blue.hp);
            red.hp = Clamp(red.hp);
            blue.guard = Clamp(blue.guard);
            red.guard = Clamp(red.guard);
            blue.stamina = Clamp(blue.stamina);
            red.stamina = Clamp(red.stamina);

            blue.pos = RingGeometry.ClampPoint(blue.pos);
            red.pos = RingGeometry.ClampPoint(red.pos);
            ev.resolvedBlue = bAct;
            ev.resolvedRed = rAct;
            if (input != null) input.ClearCombatFlags();
            return ev;
        }

        private static void ApplyRecovery(BoxerState boxer, string action, bool evadedThisTurn, TurnEvents ev)
        {
            var spec = BoxingActions.Spec(action);
            if (spec.kind == "strike")
            {
                boxer.streak++;
                if (boxer.streak >= DoubleCostStreak) ev.events.Add(boxer.tag + "_streak:" + boxer.streak);
            }
            else
            {
                boxer.streak = 0;
                float regen = StaminaRegen + (spec.kind == "idle" ? IdleBonusRegen : 0f);
                boxer.stamina = Mathf.Min(100f, boxer.stamina + regen);
                if (spec.kind != "defend" || !evadedThisTurn) boxer.chainSeq.Clear();
            }
            boxer.lastAction = action;
        }

        // Clinch separation, mirroring Bout._face_off.
        public static void FaceOff(BoxerState blue, BoxerState red)
        {
            blue.yaw = RingGeometry.Yaw(blue.pos, red.pos);
            red.yaw = RingGeometry.Yaw(red.pos, blue.pos);
            float sep = RingGeometry.Distance(blue.pos, red.pos);
            if (sep < RingGeometry.ClinchSeparation)
            {
                float midX = (blue.pos.x + red.pos.x) * 0.5f;
                float midZ = (blue.pos.y + red.pos.y) * 0.5f;
                blue.pos = RingGeometry.ClampPoint(new Vector2(midX - 0.28f, midZ));
                red.pos = RingGeometry.ClampPoint(new Vector2(midX + 0.28f, midZ));
            }
        }
    }
}
