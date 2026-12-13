using System;
using System.Collections.Generic;
using UnityEngine;

namespace Nemesis.Boxing
{
    [Serializable]
    public class Phase7RoundScore
    {
        public float blueDamage;
        public float redDamage;
        public int blueLanded;
        public int redLanded;
        public int bluePerfectBlocks;
        public int redPerfectBlocks;
        public int blueCounters;
        public int redCounters;
    }

    /// <summary>Match scorecard data retained while moving between arena UI states.</summary>
    public static class Phase7Score
    {
        public static readonly Phase7RoundScore[] Rounds =
        {
            new Phase7RoundScore(), new Phase7RoundScore(), new Phase7RoundScore()
        };

        public static void Reset()
        {
            for (int i = 0; i < Rounds.Length; i++) Rounds[i] = new Phase7RoundScore();
        }

        public static void Record(int round, TurnEvents events, float blueDamageDealt, float redDamageDealt)
        {
            if (round < 1 || round > Rounds.Length || events == null) return;
            Phase7RoundScore score = Rounds[round - 1];
            score.blueDamage += Mathf.Max(0f, blueDamageDealt);
            score.redDamage += Mathf.Max(0f, redDamageDealt);
            for (int i = 0; i < events.events.Count; i++)
            {
                string item = events.events[i] ?? "";
                string[] parts = item.Split(':');
                if (parts.Length >= 2 && (parts[1] == "hit" || parts[1] == "partial"))
                {
                    if (parts[0] == "blue") score.blueLanded++;
                    else if (parts[0] == "red") score.redLanded++;
                }

                // Keep the scorecard compatible with both concise and detailed combat event names.
                if (item.IndexOf("perfect_block", StringComparison.OrdinalIgnoreCase) >= 0 ||
                    item.IndexOf("perfectblock", StringComparison.OrdinalIgnoreCase) >= 0)
                {
                    if (item.StartsWith("blue", StringComparison.OrdinalIgnoreCase)) score.bluePerfectBlocks++;
                    else if (item.StartsWith("red", StringComparison.OrdinalIgnoreCase)) score.redPerfectBlocks++;
                }
                if (item.IndexOf("counter", StringComparison.OrdinalIgnoreCase) >= 0)
                {
                    if (item.StartsWith("blue", StringComparison.OrdinalIgnoreCase)) score.blueCounters++;
                    else if (item.StartsWith("red", StringComparison.OrdinalIgnoreCase)) score.redCounters++;
                }
            }
        }
    }
}
