// Records one live bout in the exact layout the Phase 5 relabeler expects.
//
// The per-turn block mirrors boxing_sim's window layout:
//
//   [dist, ring, angle, stamina, status, hp_diff, clock, RED_ACT, BLUE_ACT]
//
// RED_ACT is written *before* BLUE_ACT, so the recorded history keeps the
// simulator's strict no-leak order: the relabeler may never use the Blue
// action of the turn it is relabelling.
//
// The file is written to <project>/Logs/Bouts/bout_<timestamp>.json.
// "Logs/" stays git-ignored (see .gitignore).
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using UnityEngine;

namespace Nemesis.Boxing
{
    [Serializable]
    public class BoutTurnRecord
    {
        public int turn_idx;
        public int round_idx;
        public string[] obs;              // the 7 observation tokens
        public string red_act;
        public string blue_act;
        public float red_dmg_taken;
        public float blue_dmg_taken;
        public bool red_guard_broken;
        public string stamina_gated;      // "RS_LOW" when the stamina gate applied, else ""
    }

    [Serializable]
    public class BoutRecord
    {
        public string bout_id;
        public string timestamp;          // ISO-8601 UTC
        public string red_style;
        public string winner;             // "blue" | "red" | "draw"
        public int rounds_played;
        public List<BoutTurnRecord> turns = new List<BoutTurnRecord>();
    }

    /// <summary>
    /// Accumulates the turns of one bout and writes the JSON record.
    /// Owned by <see cref="MatchManager"/>; it is a plain class so it needs no
    /// scene wiring.
    /// </summary>
    public class BoutRecorder
    {
        public const string LogFolder = "Logs/Bouts";

        private readonly List<BoutTurnRecord> _turns = new List<BoutTurnRecord>();
        private string _redStyle = BoxingStyles.Adaptive;
        private string _boutId = "";

        public int TurnCount { get { return _turns.Count; } }
        public string BoutId { get { return _boutId; } }

        /// <summary>Start a new bout (clears any previous turns).</summary>
        public void Begin(string redStyle)
        {
            _turns.Clear();
            _redStyle = string.IsNullOrEmpty(redStyle) ? BoxingStyles.Adaptive : redStyle;
            _boutId = "bout_" + TimestampTag();
        }

        /// <summary>Append one resolved turn.</summary>
        public void RecordTurn(
            int turnIdx,
            int roundIdx,
            string[] obs,
            string redAct,
            string blueAct,
            float redDmgTaken,
            float blueDmgTaken,
            bool redGuardBroken,
            string staminaGated)
        {
            if (obs == null || obs.Length != 7)
            {
                Debug.LogError("BoutRecorder needs exactly 7 observation tokens");
                return;
            }
            var record = new BoutTurnRecord
            {
                turn_idx = turnIdx,
                round_idx = roundIdx,
                obs = (string[])obs.Clone(),
                red_act = redAct ?? "N_IDL",
                blue_act = blueAct ?? "N_IDL",
                red_dmg_taken = Mathf.Max(0f, redDmgTaken),
                blue_dmg_taken = Mathf.Max(0f, blueDmgTaken),
                red_guard_broken = redGuardBroken,
                stamina_gated = staminaGated ?? "",
            };
            _turns.Add(record);
        }

        /// <summary>
        /// Write the bout to disk and return the absolute path (empty when the
        /// bout had no turns).
        /// </summary>
        public string Write(string winner, int roundsPlayed)
        {
            if (_turns.Count == 0) return "";

            var record = new BoutRecord
            {
                bout_id = _boutId,
                timestamp = DateTime.UtcNow.ToString("o", CultureInfo.InvariantCulture),
                red_style = _redStyle,
                winner = winner ?? "draw",
                rounds_played = roundsPlayed,
            };
            record.turns.AddRange(_turns);

            string folder = Path.Combine(ProjectRoot(), LogFolder);
            string path = Path.Combine(folder, _boutId + ".json");
            string payload = JsonUtility.ToJson(record, true);
            try
            {
                Directory.CreateDirectory(folder);
                File.WriteAllText(path, payload);
            }
            catch (Exception)
            {
                folder = Path.Combine(Application.persistentDataPath, LogFolder);
                Directory.CreateDirectory(folder);
                path = Path.Combine(folder, _boutId + ".json");
                File.WriteAllText(path, payload);
            }
            Debug.Log("[BoutRecorder] wrote " + path + " (" + _turns.Count + " turns)");
            return path;
        }

        public static string ProjectRoot()
        {
            return Path.GetFullPath(Path.Combine(Application.dataPath, ".."));
        }

        private static string TimestampTag()
        {
            return DateTime.UtcNow.ToString("yyyyMMdd_HHmmss_fff", CultureInfo.InvariantCulture);
        }
    }
}
