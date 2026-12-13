using System.Collections;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace Nemesis.Boxing
{
    /// <summary>Installs Phase 7 UI without requiring serialized edits to the arena scene.</summary>
    public class Phase7MenuRuntime : MonoBehaviour
    {
        private static bool _subscribed;

        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.BeforeSceneLoad)]
        private static void Subscribe()
        {
            if (_subscribed) return;
            _subscribed = true;
            SceneManager.sceneLoaded += OnSceneLoaded;
        }

        private static void OnSceneLoaded(Scene scene, LoadSceneMode mode)
        {
            if (scene.name != "Phase6_NemesisArena") return;
            // Reserve GPU time for the policy when both processes share one device.
            QualitySettings.vSyncCount = 0;
            Application.targetFrameRate = 60;
            // The original three spots clipped the canvas and detached the contact shadows.
            foreach (Light light in FindObjectsByType<Light>())
            {
                if (light.name == "MainRingSpot")
                {
                    light.intensity = 2.75f;
                    light.shadowBias = 0.018f;
                    light.shadowNormalBias = 0.08f;
                    light.shadowStrength = 0.78f;
                    light.shadowResolution = UnityEngine.Rendering.LightShadowResolution.High;
                }
                else if (light.name == "BlueCornerRim" || light.name == "RedCornerRim")
                    light.intensity *= 0.68f;
            }
            var match = FindAnyObjectByType<MatchManager>();
            if (match != null && match.red.visualsBehaviour is AnimatedBoxerVisuals red && red.bodyAnimator != null)
                red.bodyAnimator.transform.localScale *= 1.17f;
            var root = new GameObject("Phase 7 Menus");
            Phase7MenuRuntime runtime = root.AddComponent<Phase7MenuRuntime>();
            root.AddComponent<PauseMenu>();
            root.AddComponent<PostFightScorecard>();
            runtime.StartCoroutine(runtime.ApplySettingsNextFrame());
        }

        private IEnumerator ApplySettingsNextFrame() { yield return null; MenuSettings.ApplyToArena(); }
    }
}
