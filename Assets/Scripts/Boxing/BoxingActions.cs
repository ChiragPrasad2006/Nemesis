// Exact mirror of boxing_sim/boxing_sim/actions.py: action table, RPS, chains,
// stamina legality and the 21 shared action ids.
using System;
using System.Collections.Generic;

namespace Nemesis.Boxing
{
    public class ActionSpec
    {
        public string name;
        public string kind;      // move | strike | defend | feint | idle
        public string height = "high";
        public float reach;
        public float damage;
        public float guardDamage;
        public float stamina;
        public bool heavy;
    }

    public static class BoxingActions
    {
        public const float LowStaminaGate = 30f;

        public static readonly Dictionary<string, ActionSpec> Actions = BuildTable();

        public static readonly HashSet<string> StaminaGated =
            new HashSet<string> { "M_DASH", "A_HKR", "A_UPP" };

        public static readonly HashSet<string> PivotNames =
            new HashSet<string> { "M_PIVOT_L", "M_PIVOT_R" };

        // Which defensive action cleanly beats a given strike.
        public static readonly Dictionary<string, HashSet<string>> CleanBeats =
            new Dictionary<string, HashSet<string>>
            {
                { "A_JAB", Set("D_BLK_HI", "D_SLIP_R", "D_SLIP_L") },
                { "A_CRS", Set("D_BLK_HI", "D_SLIP_L") },
                { "A_HKL", Set("D_BLK_HI", "D_DUCK") },
                { "A_HKR", Set("D_BLK_HI", "D_DUCK") },
                { "A_UPP", Set("D_BLK_HI") },
                { "A_BDY", Set("D_BLK_LO") },
            };

        // Actions that only blunt the damage (partial contact).
        public static readonly Dictionary<string, HashSet<string>> PartialBeats =
            new Dictionary<string, HashSet<string>>
            {
                { "A_JAB", Set("D_DUCK") },
                { "A_CRS", Set("D_DUCK", "D_SLIP_R") },
                { "A_HKL", Set("D_SLIP_L") },
                { "A_HKR", Set("D_SLIP_R") },
                { "A_UPP", Set("D_SLIP_L", "D_SLIP_R") },
                { "A_BDY", Set() },
            };

        // pattern -> (damage mult, guard mult)
        public static readonly List<ChainPattern> Chains = new List<ChainPattern>
        {
            new ChainPattern(new[] { "A_JAB", "A_CRS" }, 1.30f, 1.00f),
            new ChainPattern(new[] { "A_JAB", "A_CRS", "A_HKL" }, 1.10f, 1.50f),
            new ChainPattern(new[] { "A_JAB", "A_BDY", "A_HKL" }, 1.10f, 1.50f),
            new ChainPattern(new[] { "D_DUCK", "A_UPP", "A_HKR" }, 1.50f, 1.00f),
            new ChainPattern(new[] { "D_SLIP_L", "A_HKL" }, 1.40f, 1.00f),
            new ChainPattern(new[] { "D_SLIP_R", "A_CRS" }, 1.40f, 1.00f),
        };

        public static readonly HashSet<string> ChainPrefixKeys =
            new HashSet<string> { "A_JAB", "A_JAB|A_CRS", "A_JAB|A_BDY", "D_DUCK", "D_DUCK|A_UPP", "D_SLIP_L", "D_SLIP_R" };

        public static readonly Dictionary<string, KeyValuePair<string, float>> CounterPairs =
            new Dictionary<string, KeyValuePair<string, float>>
            {
                { "D_DUCK", new KeyValuePair<string, float>("A_UPP", 1.50f) },
                { "D_BLK_HI", new KeyValuePair<string, float>("A_CRS", 1.15f) },
            };

        public class ChainPattern
        {
            public readonly string[] Pattern;
            public readonly float DamageMult;
            public readonly float GuardMult;

            public ChainPattern(string[] pattern, float damageMult, float guardMult)
            {
                Pattern = pattern;
                DamageMult = damageMult;
                GuardMult = guardMult;
            }
        }

        private static HashSet<string> Set(params string[] names)
        {
            return new HashSet<string>(names);
        }

        private static void Add(Dictionary<string, ActionSpec> table, ActionSpec spec)
        {
            table[spec.name] = spec;
        }

        private static Dictionary<string, ActionSpec> BuildTable()
        {
            var t = new Dictionary<string, ActionSpec>(21);

            // movement
            Add(t, new ActionSpec { name = "M_IN", kind = "move", stamina = 2f });
            Add(t, new ActionSpec { name = "M_OUT", kind = "move", stamina = 2f });
            Add(t, new ActionSpec { name = "M_CL", kind = "move", stamina = 3f });
            Add(t, new ActionSpec { name = "M_CR", kind = "move", stamina = 3f });
            Add(t, new ActionSpec { name = "M_DASH", kind = "move", stamina = 9f });
            Add(t, new ActionSpec { name = "M_PIVOT_L", kind = "move", stamina = 4f });
            Add(t, new ActionSpec { name = "M_PIVOT_R", kind = "move", stamina = 4f });
            Add(t, new ActionSpec { name = "M_CUT_IN", kind = "move", stamina = 5f });

            // strikes
            Add(t, new ActionSpec { name = "A_JAB", kind = "strike", reach = 1.65f, damage = 0.19f, guardDamage = 0.45f, stamina = 4f });
            Add(t, new ActionSpec { name = "A_CRS", kind = "strike", reach = 1.95f, damage = 0.34f, guardDamage = 0.85f, stamina = 6.5f });
            Add(t, new ActionSpec { name = "A_HKL", kind = "strike", reach = 1.95f, damage = 0.47f, guardDamage = 1.20f, stamina = 8f });
            Add(t, new ActionSpec { name = "A_HKR", kind = "strike", reach = 2.00f, damage = 0.68f, guardDamage = 1.60f, stamina = 12f, heavy = true });
            Add(t, new ActionSpec { name = "A_UPP", kind = "strike", height = "low", reach = 1.25f, damage = 0.59f, guardDamage = 0.80f, stamina = 11f, heavy = true });
            Add(t, new ActionSpec { name = "A_BDY", kind = "strike", height = "low", reach = 1.50f, damage = 0.37f, guardDamage = 0.80f, stamina = 7.5f });

            // defence
            Add(t, new ActionSpec { name = "D_BLK_HI", kind = "defend", stamina = 2f });
            Add(t, new ActionSpec { name = "D_BLK_LO", kind = "defend", stamina = 2f });
            Add(t, new ActionSpec { name = "D_SLIP_L", kind = "defend", stamina = 4f });
            Add(t, new ActionSpec { name = "D_SLIP_R", kind = "defend", stamina = 4f });
            Add(t, new ActionSpec { name = "D_DUCK", kind = "defend", stamina = 4f });

            // neutral
            Add(t, new ActionSpec { name = "F_FNT", kind = "feint", stamina = 5f });
            Add(t, new ActionSpec { name = "N_IDL", kind = "idle", stamina = 0f });

            if (t.Count != 21)
            {
                throw new InvalidOperationException("expected 21 boxing actions, got " + t.Count);
            }
            return t;
        }

        public static ActionSpec Spec(string action)
        {
            ActionSpec spec;
            if (!Actions.TryGetValue(action, out spec))
            {
                throw new ArgumentException("Unknown boxing action: " + action);
            }
            return spec;
        }

        public static bool IsLegal(string name, float stamina)
        {
            return !(StaminaGated.Contains(name) && stamina < LowStaminaGate);
        }

        public static string DefenseOutcome(string defence, string attack)
        {
            HashSet<string> beats;
            if (CleanBeats.TryGetValue(attack, out beats) && beats.Contains(defence))
            {
                return defence.StartsWith("D_BLK") ? "block" : "evade";
            }
            HashSet<string> partial;
            if (PartialBeats.TryGetValue(attack, out partial) && partial.Contains(defence))
            {
                if (defence == "D_BLK_LO" || defence == "D_BLK_HI") return "block";
                return "partial";
            }
            return "hit";
        }

        public static float CounterMultiplier(string defence, string action)
        {
            if (string.IsNullOrEmpty(defence)) return 1f;
            KeyValuePair<string, float> pair;
            if (CounterPairs.TryGetValue(defence, out pair) && pair.Key == action) return pair.Value;
            return 1f;
        }

        // Returns (damage mult, guard mult, completed?) for the tail of seq + action.
        public static bool ChainBonus(List<string> seq, string action, out float damageMult, out float guardMult)
        {
            damageMult = 1f;
            guardMult = 1f;
            for (int c = 0; c < Chains.Count; c++)
            {
                string[] pattern = Chains[c].Pattern;
                int n = pattern.Length;
                if (seq.Count + 1 < n) continue;
                bool match = pattern[n - 1] == action;
                for (int i = 0; match && i < n - 1; i++)
                {
                    int seqIndex = seq.Count - (n - 1) + i;
                    if (seqIndex < 0 || seq[seqIndex] != pattern[i]) match = false;
                }
                if (match)
                {
                    damageMult = Chains[c].DamageMult;
                    guardMult = Chains[c].GuardMult;
                    return true;
                }
            }
            return false;
        }

        public static bool IsChainPrefix(List<string> seq)
        {
            if (seq.Count == 0) return false;
            if (ChainPrefixKeys.Contains(seq[seq.Count - 1])) return true;
            if (seq.Count >= 2)
            {
                return ChainPrefixKeys.Contains(seq[seq.Count - 2] + "|" + seq[seq.Count - 1]);
            }
            return false;
        }

        public static readonly Dictionary<string, string[]> AnswersFor = new Dictionary<string, string[]>
        {
            { "A_JAB", new[] { "A_CRS", "A_HKL" } },
            { "A_CRS", new[] { "A_HKL", "A_UPP" } },
            { "A_HKL", new[] { "A_UPP", "A_HKR" } },
            { "A_HKR", new[] { "A_UPP", "A_CRS" } },
            { "A_UPP", new[] { "A_CRS", "A_HKR" } },
            { "A_BDY", new[] { "A_UPP", "A_HKL" } },
        };
    }
}
