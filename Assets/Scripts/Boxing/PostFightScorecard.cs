using UnityEngine;
using UnityEngine.SceneManagement;

namespace Nemesis.Boxing
{
    /// <summary>Displays the three-round result after MatchManager ends the bout.</summary>
    public class PostFightScorecard : MonoBehaviour
    {
        private MatchManager _match;
        private GUIStyle _heading, _button, _cell;
        private float columnUnit;

        private void Start()
        {
            _match = Object.FindAnyObjectByType<MatchManager>();
        }

        private void Update()
        {
            if (_match == null) _match = Object.FindAnyObjectByType<MatchManager>();
        }

        private void OnGUI()
        {
            if (_match == null || !_match.IsMatchOver) return;
            EnsureStyles();
            float w = Mathf.Min(820f, Screen.width - 30f);
            columnUnit = (w - 48f) / 4.9f;
            GUILayout.BeginArea(new Rect((Screen.width - w) * 0.5f, Screen.height * 0.08f, w, Screen.height * 0.84f), GUI.skin.box);
            GUILayout.Space(8);
            GUILayout.Label(_match.WinnerText, _heading);
            GUILayout.Label("ROUND WINS    BLUE " + _match.BlueRoundsWon + "   /   RED " + _match.RedRoundsWon, _cell);
            GUILayout.Space(10);
            GUILayout.BeginHorizontal();
            Cell("ROUND", 0.7f); Cell("BLUE DMG / HITS", 1.2f); Cell("RED DMG / HITS", 1.2f);
            Cell("PERFECT BLOCKS", 1f); Cell("COUNTERS", 0.8f);
            GUILayout.EndHorizontal();
            float blueDamage = 0f, redDamage = 0f;
            int blueHits = 0, redHits = 0, blueBlocks = 0, redBlocks = 0, blueCounters = 0, redCounters = 0;
            for (int i = 0; i < _match.Round; i++)
            {
                Phase7RoundScore s = Phase7Score.Rounds[i];
                GUILayout.BeginHorizontal();
                Cell("R" + (i + 1), 0.7f);
                Cell(s.blueDamage.ToString("F1") + " / " + s.blueLanded, 1.2f);
                Cell(s.redDamage.ToString("F1") + " / " + s.redLanded, 1.2f);
                Cell(s.bluePerfectBlocks + " / " + s.redPerfectBlocks, 1f);
                Cell(s.blueCounters + " / " + s.redCounters, 0.8f);
                GUILayout.EndHorizontal();
                blueDamage += s.blueDamage; redDamage += s.redDamage;
                blueHits += s.blueLanded; redHits += s.redLanded;
                blueBlocks += s.bluePerfectBlocks; redBlocks += s.redPerfectBlocks;
                blueCounters += s.blueCounters; redCounters += s.redCounters;
            }
            GUILayout.BeginHorizontal();
            Cell("TOTAL", 0.7f); Cell(blueDamage.ToString("F1") + " / " + blueHits, 1.2f);
            Cell(redDamage.ToString("F1") + " / " + redHits, 1.2f);
            Cell(blueBlocks + " / " + redBlocks, 1f); Cell(blueCounters + " / " + redCounters, 0.8f);
            GUILayout.EndHorizontal();
            GUILayout.Space(12);
            GUILayout.Label("Adapt AI  " + _match.AdaptStatus, _cell);
            Rect progress = GUILayoutUtility.GetRect(10f, 18f, GUILayout.ExpandWidth(true));
            GUI.Box(progress, GUIContent.none);
            float width = progress.width - 4;
            bool complete = _match.AdaptStatus.StartsWith("Adapted");
            float span = _match.AdaptRunning ? width * 0.25f : complete ? width : 0f;
            float offset = _match.AdaptRunning ? Mathf.PingPong(Time.unscaledTime * 220, width - span) : 0f;
            GUI.color = new Color(.35f, .85f, .68f);
            GUI.DrawTexture(new Rect(progress.x + 2 + offset, progress.y + 2, span, progress.height - 4), Texture2D.whiteTexture);
            GUI.color = Color.white;
            GUILayout.BeginHorizontal();
            GUI.enabled = !_match.AdaptRunning;
            if (GUILayout.Button("ADAPT AI (PHASE 5)", _button, GUILayout.Height(46))) _match.TriggerAdapt();

            if (GUILayout.Button("REMATCH", _button, GUILayout.Height(46)))
            {
                Phase7Score.Reset();
                _match.BeginMatch();
            }
            if (GUILayout.Button("MAIN MENU", _button, GUILayout.Height(46))) SceneManager.LoadScene("MainMenu");
            GUILayout.EndHorizontal();
            GUI.enabled = true;
            GUILayout.EndArea();
        }

        private void Cell(string value, float widthWeight)
        {
            GUILayout.Label(value, _cell, GUILayout.Width(columnUnit * widthWeight));
        }
        private void EnsureStyles()
        {
            if (_heading != null) return;
            _heading = new GUIStyle(GUI.skin.label) { alignment = TextAnchor.MiddleCenter, fontSize = 32, fontStyle = FontStyle.Bold };
            _button = new GUIStyle(GUI.skin.button) { fontSize = 15, fontStyle = FontStyle.Bold };
            _cell = new GUIStyle(GUI.skin.label) { alignment = TextAnchor.MiddleCenter, fontSize = 14 };
        }
    }
}
