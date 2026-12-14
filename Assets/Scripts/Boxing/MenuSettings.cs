using System;
using UnityEngine;

namespace Nemesis.Boxing
{
    /// <summary>Player preferences shared by the menu and arena.</summary>
    public static class MenuSettings
    {
        private const string StyleKey = "nemesis.redStyle";
        private const string CameraKey = "nemesis.fpp";
        private const string SensitivityKey = "nemesis.sensitivity";
        private const string FullscreenKey = "nemesis.fullscreen";

        public static string RedStyle
        {
            get { return PlayerPrefs.GetString(StyleKey, BoxingStyles.Adaptive); }
            set
            {
                if (!IsStyle(value)) value = BoxingStyles.Adaptive;
                PlayerPrefs.SetString(StyleKey, value);
                PlayerPrefs.Save();
            }
        }
        public static bool Fpp
        {
            get { return PlayerPrefs.GetInt(CameraKey, 1) != 0; }
            set { PlayerPrefs.SetInt(CameraKey, value ? 1 : 0); PlayerPrefs.Save(); }
        }
        public static float Sensitivity
        {
            get { return PlayerPrefs.GetFloat(SensitivityKey, 1f); }
            set { PlayerPrefs.SetFloat(SensitivityKey, Mathf.Clamp(value, 0.2f, 3f)); PlayerPrefs.Save(); }
        }
        public static bool Fullscreen
        {
            get { return PlayerPrefs.GetInt(FullscreenKey, 1) != 0; }
            set
            {
                PlayerPrefs.SetInt(FullscreenKey, value ? 1 : 0);
                PlayerPrefs.Save();
                ApplyDisplayMode(value);
            }
        }

        public static bool IsDisplayOverriddenByCli()
        {
            string[] args = Environment.GetCommandLineArgs();
            for (int i = 0; i < args.Length; i++)
            {
                if (string.Equals(args[i], "-nemesisSmoke", StringComparison.OrdinalIgnoreCase) ||
                    string.Equals(args[i], "-screen-fullscreen", StringComparison.OrdinalIgnoreCase))
                {
                    return true;
                }
            }
            return false;
        }

        public static void ApplyDisplayMode(bool fullscreen)
        {
            if (Application.isEditor || IsDisplayOverriddenByCli()) return;
            if (fullscreen)
            {
                Resolution native = Screen.currentResolution;
                int w = native.width > 0 ? native.width : Display.main.systemWidth;
                int h = native.height > 0 ? native.height : Display.main.systemHeight;
                Screen.SetResolution(w, h, FullScreenMode.FullScreenWindow);
            }
            else
            {
                int maxW = Display.main.systemWidth > 0 ? Display.main.systemWidth : Screen.currentResolution.width;
                int maxH = Display.main.systemHeight > 0 ? Display.main.systemHeight : Screen.currentResolution.height;
                int w = Mathf.Clamp(maxW - 160, 960, 1280);
                int h = Mathf.Clamp(maxH - 140, 540, 720);
                Screen.SetResolution(w, h, FullScreenMode.Windowed);
            }
        }

        public static void ToggleFullscreen()
        {
            bool next = !Screen.fullScreen;
            Fullscreen = next;
        }

        public static bool IsStyle(string value)
        {
            return value == BoxingStyles.Adaptive || value == BoxingStyles.Counter ||
                value == BoxingStyles.Swarmer || value == BoxingStyles.Outboxer;
        }

        public static void ApplyToArena()
        {
            MatchManager match = UnityEngine.Object.FindAnyObjectByType<MatchManager>();
            if (match != null) match.SetStyle(RedStyle);
            PlayerInputHandler input = UnityEngine.Object.FindAnyObjectByType<PlayerInputHandler>();
            if (input != null) input.Sensitivity = Sensitivity;
            BoxerCameraController camera = UnityEngine.Object.FindAnyObjectByType<BoxerCameraController>();
            if (camera != null)
            {
                camera.startInFpp = Fpp;
                camera.SetMode(Fpp, true);
            }
        }
    }
}
