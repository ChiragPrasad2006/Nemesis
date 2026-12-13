using UnityEngine;

namespace Nemesis.Boxing
{
    /// <summary>Player preferences shared by the menu and arena.</summary>
    public static class MenuSettings
    {
        private const string StyleKey = "nemesis.redStyle";
        private const string CameraKey = "nemesis.fpp";
        private const string SensitivityKey = "nemesis.sensitivity";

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
        public static bool IsStyle(string value)
        {
            return value == BoxingStyles.Adaptive || value == BoxingStyles.Counter ||
                value == BoxingStyles.Swarmer || value == BoxingStyles.Outboxer;
        }

        public static void ApplyToArena()
        {
            MatchManager match = Object.FindAnyObjectByType<MatchManager>();
            if (match != null) match.SetStyle(RedStyle);
            PlayerInputHandler input = Object.FindAnyObjectByType<PlayerInputHandler>();
            if (input != null) input.Sensitivity = Sensitivity;
            BoxerCameraController camera = Object.FindAnyObjectByType<BoxerCameraController>();
            if (camera != null)
            {
                camera.startInFpp = Fpp;
                camera.SetMode(Fpp, true);
            }
        }
    }
}
