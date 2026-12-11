// Exact mirror of boxing_sim/boxing_sim/vocab.py (63 tokens, ids 0..62).
// Symbol id n is always the Gemma token <unused{n}>.
using System;
using System.Collections.Generic;

namespace Nemesis.Boxing
{
    public static class BoxingVocab
    {
        public static readonly string[] MoveTokens =
        {
            "M_IN", "M_OUT", "M_CL", "M_CR", "M_DASH", "M_PIVOT_L", "M_PIVOT_R", "M_CUT_IN",
            "A_JAB", "A_CRS", "A_HKL", "A_HKR", "A_UPP", "A_BDY",
            "D_BLK_HI", "D_BLK_LO", "D_SLIP_L", "D_SLIP_R", "D_DUCK", "F_FNT", "N_IDL",
        };

        public static readonly string[] DistTokens = { "D_CLINCH", "D_CLOSE", "D_MID", "D_FAR" };

        public static readonly string[] RingTokens =
        {
            "R_CENTER", "R_RED_ROPE", "R_RED_CORNER", "R_BLUE_ROPE", "R_BLUE_CORNER", "R_BOTH_ROPE",
        };

        public static readonly string[] AngleTokens =
        {
            "ANG_ALIGNED", "ANG_B_FLANK_L", "ANG_B_FLANK_R", "ANG_R_FLANK_L", "ANG_R_FLANK_R",
            "ANG_CUT_L", "ANG_CUT_R",
        };

        public static readonly string[] StaminaTokens = { "RS_HIGH", "RS_MID", "RS_LOW" };

        public static readonly string[] StatusTokens =
        {
            "ST_NEUTRAL", "ST_RED_CHAIN", "ST_BLUE_GASSED", "ST_BLUE_GUARD_LOW",
            "ST_BLUE_STAGGER", "ST_RED_HITSTUN", "ST_BLUE_WINDUP",
        };

        public static readonly string[] HpTokens =
        {
            "HP_EVEN", "HP_RED_LEAD", "HP_BLUE_LEAD", "HP_RED_CRIT", "HP_BLUE_CRIT",
        };

        public static readonly string[] ClockTokens = { "CLK_EARLY", "CLK_MID", "CLK_LATE", "CLK_FINAL_LATE" };

        public static readonly string[] StyleTokens =
        {
            "STYLE_ADAPTIVE", "STYLE_COUNTER", "STYLE_SWARMER", "STYLE_OUTBOXER",
        };

        public static readonly string[] ControlTokens = { "CTRL_ROUND_START", "CTRL_KD_RESET" };

        public static readonly string[] Symbols = BuildSymbols();

        // Window layout (vocab.py).
        public const int HeaderTokens = 2;
        public const int TurnTokens = 9;
        public const int TurnsPerWindow = 42;
        public const int WindowTokens = HeaderTokens + TurnTokens * TurnsPerWindow; // 380

        // Status priority used by boxing_sim/policies (sim.py STATUS_PRIORITY).
        public static readonly string[] StatusPriority =
        {
            "ST_BLUE_WINDUP", "ST_RED_CHAIN", "ST_BLUE_STAGGER", "ST_BLUE_GUARD_LOW",
            "ST_BLUE_GASSED", "ST_RED_HITSTUN",
        };

        private static readonly Dictionary<string, int> IdOfSymbol = BuildMap();

        public static int Count { get { return Symbols.Length; } }

        private static string[] BuildSymbols()
        {
            var all = new List<string>(63);
            all.AddRange(MoveTokens);
            all.AddRange(DistTokens);
            all.AddRange(RingTokens);
            all.AddRange(AngleTokens);
            all.AddRange(StaminaTokens);
            all.AddRange(StatusTokens);
            all.AddRange(HpTokens);
            all.AddRange(ClockTokens);
            all.AddRange(StyleTokens);
            all.AddRange(ControlTokens);
            if (all.Count != 63)
            {
                throw new InvalidOperationException("Boxing vocab must hold exactly 63 tokens, got " + all.Count);
            }
            return all.ToArray();
        }

        private static Dictionary<string, int> BuildMap()
        {
            var map = new Dictionary<string, int>(63);
            for (int i = 0; i < Symbols.Length; i++)
            {
                map[Symbols[i]] = i;
            }
            return map;
        }

        public static int IdOf(string symbol)
        {
            int id;
            if (!IdOfSymbol.TryGetValue(symbol, out id))
            {
                throw new ArgumentException("Unknown boxing token: " + symbol);
            }
            return id;
        }

        public static bool TryGetId(string symbol, out int id)
        {
            return IdOfSymbol.TryGetValue(symbol, out id);
        }

        public static string SymbolOf(int id)
        {
            if (id < 0 || id >= Symbols.Length)
            {
                throw new ArgumentOutOfRangeException("id", id, "token id must be 0..62");
            }
            return Symbols[id];
        }

        public static string GemmaToken(int id)
        {
            return "<unused" + id + ">";
        }

        public static bool IsLegalMove(string move)
        {
            return IdOfSymbol.ContainsKey(move) && IdOfSymbol[move] <= 20;
        }

        // Named ids used by the bridge/protocol code.
        public const int M_IN = 0;
        public const int M_OUT = 1;
        public const int M_CL = 2;
        public const int M_CR = 3;
        public const int M_DASH = 4;
        public const int M_PIVOT_L = 5;
        public const int M_PIVOT_R = 6;
        public const int M_CUT_IN = 7;
        public const int A_JAB = 8;
        public const int A_CRS = 9;
        public const int A_HKL = 10;
        public const int A_HKR = 11;
        public const int A_UPP = 12;
        public const int A_BDY = 13;
        public const int D_BLK_HI = 14;
        public const int D_BLK_LO = 15;
        public const int D_SLIP_L = 16;
        public const int D_SLIP_R = 17;
        public const int D_DUCK = 18;
        public const int F_FNT = 19;
        public const int N_IDL = 20;
    }

    public static class BoxingStyles
    {
        public const string Adaptive = "STYLE_ADAPTIVE";
        public const string Counter = "STYLE_COUNTER";
        public const string Swarmer = "STYLE_SWARMER";
        public const string Outboxer = "STYLE_OUTBOXER";

        public static readonly string[] All = { Adaptive, Counter, Swarmer, Outboxer };
    }
}
