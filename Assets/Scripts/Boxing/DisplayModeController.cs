using UnityEngine;

namespace Nemesis.Boxing
{
    /// <summary>
    /// Applies the player's saved fullscreen/windowed preference on startup
    /// and handles the global F11 fullscreen toggle across all scenes.
    /// </summary>
    public sealed class DisplayModeController : MonoBehaviour
    {
        private static bool _initialized;

        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
        private static void Initialize()
        {
            if (_initialized) return;
            _initialized = true;
            if (!MenuSettings.IsDisplayOverriddenByCli())
            {
                MenuSettings.ApplyDisplayMode(MenuSettings.Fullscreen);
            }
            var host = new GameObject("Nemesis Display Controller");
            DontDestroyOnLoad(host);
            host.AddComponent<DisplayModeController>();
        }

        private void Update()
        {
            if (Input.GetKeyDown(KeyCode.F11))
            {
                MenuSettings.ToggleFullscreen();
            }
        }
    }
}
