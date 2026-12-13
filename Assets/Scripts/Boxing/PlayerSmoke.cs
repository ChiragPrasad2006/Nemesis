using System;
using System.Collections;
using System.IO;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace Nemesis.Boxing
{
    // Opt-in standalone acceptance run. Samples the real local server and renderer.
    public sealed class PlayerSmoke : MonoBehaviour
    {
        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
        private static void Begin()
        {
            if (Array.IndexOf(Environment.GetCommandLineArgs(), "-nemesisSmoke") < 0) return;
            var runner = new GameObject("Player smoke");
            DontDestroyOnLoad(runner);
            runner.AddComponent<PlayerSmoke>();
        }

        internal static bool Orbit { get; private set; }
        internal static bool Hook { get; private set; }

        private static void Capture(string name)
        {
            string folder = Path.Combine(Directory.GetCurrentDirectory(), "Assets", "Screenshots");
            Directory.CreateDirectory(folder);
            ScreenCapture.CaptureScreenshot(Path.Combine(folder, "phase7_" + name + ".png"));
        }

        private IEnumerator Start()
        {
            Application.runInBackground = true;
            yield return new WaitForSecondsRealtime(2f);
            Capture("menu");
            yield return new WaitForSecondsRealtime(0.5f);
            SceneManager.LoadScene("Phase6_NemesisArena");
            yield return null;
            yield return null;
            var match = FindAnyObjectByType<MatchManager>();
            if (match == null) { Application.Quit(2); yield break; }
            match.cameraController.SetMode(true, true);
            float start = Time.realtimeSinceStartup;
            int frame = Time.frameCount, ticks = match.TicksLeft, samples = 0;
            float total = 0f;
            float minGap = float.MaxValue;
            bool moved = false;
            bool fpp = false, tpp = false;
            while (Time.realtimeSinceStartup - start < 24f && !match.IsMatchOver)
            {
                yield return null;
                float elapsed = Time.realtimeSinceStartup - start;
                minGap = Mathf.Min(minGap, Vector2.Distance(match.blue.State.pos, match.red.State.pos));
                if (Orbit && Mathf.Abs(match.blue.State.pos.y) > .12f) moved = true;
                if (ticks == match.TicksLeft) continue;
                ticks = match.TicksLeft;
                if (match.ServerUp && match.StatusLine.StartsWith("AI ") && match.StatusLine.EndsWith(" ms"))
                {
                    samples++;
                    total += match.aiClient.LastRttMs;
                }
                if (!fpp && ((match.LastRedAction.StartsWith("A_") && !match.RedWindup) || elapsed > 12f))
                {
                    yield return new WaitForSeconds(0.16f);
                    Capture("fpp_kcd2");
                    fpp = true;
                    yield return new WaitForSeconds(0.4f);
                    match.cameraController.SetMode(false, true);
                    Orbit = true;
                }
                else if (fpp && !tpp && !Hook) Hook = true;
                else if (fpp && !tpp && match.LastBlueAction == "A_HKL")
                {
                    yield return new WaitForSeconds(0.18f);
                    Capture("tpp_kcd2");
                    tpp = true;
                    Orbit = Hook = false;
                }
                if (tpp && samples >= 20) break;
            }
            yield return new WaitForSecondsRealtime(0.5f);
            float fps = (Time.frameCount - frame) / (Time.realtimeSinceStartup - start);
            bool pass = samples >= 5 && fpp && tpp && moved && minGap >= .6499f;
            Debug.Log($"NEMESIS_SMOKE {(pass ? "PASS" : "FAIL")} replies={samples} meanRTT={total / Mathf.Max(1, samples):F2}ms FPS={fps:F1} minGap={minGap:F2}m moved={moved}");
            Application.Quit(pass ? 0 : 1);
        }
    }
}
