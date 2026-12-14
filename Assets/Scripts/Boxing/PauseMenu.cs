using UnityEngine;
using UnityEngine.SceneManagement;

namespace Nemesis.Boxing
{
    public class PauseMenu : MonoBehaviour
    {
        private bool _paused;
        private bool _showControls;
        private GUIStyle _heading, _button;
        private MatchManager match;
        private void Start()
        {
            match = FindAnyObjectByType<MatchManager>();
            SetPaused(false);
        }
        private void Update()
        {

            if (match != null && match.IsMatchOver)
            {
                if (_paused) SetPaused(false);
                Cursor.visible = true;
                Cursor.lockState = CursorLockMode.None;
                return;
            }

            if (Input.GetKeyDown(KeyCode.Escape)) SetPaused(!_paused);
        }
        private void OnDisable() { SetPaused(false); }
        private void SetPaused(bool paused)
        {
            _paused = paused;
            Time.timeScale = paused ? 0f : 1f;
            Cursor.visible = paused;
            Cursor.lockState = paused ? CursorLockMode.None : CursorLockMode.Locked;
        }
        private void OnGUI()
        {
            if (!_paused) return;
            EnsureStyles();
            float w = Mathf.Min(480f, Screen.width - 32f);
            GUILayout.BeginArea(new Rect((Screen.width - w) / 2, Screen.height * 0.1f, w, Screen.height * 0.8f), GUI.skin.box);
            GUILayout.Space(12);
            GUILayout.Label(_showControls ? "CONTROLS" : "PAUSED", _heading);
            if (_showControls)
            {
                GUILayout.Label("WASD   Move / orbit\nMouse   Aim the 4-zone rosette\nLMB   Strike / hold to charge\nRMB   Guard or perfect block\nSpace + A/D/Ctrl/S   Dodge / dash\nV   Toggle FPP / 3PP\nF11   Toggle fullscreen / windowed\nEsc   Resume", GUI.skin.label);
                if (GUILayout.Button("BACK", _button, GUILayout.Height(44))) _showControls = false;
            }
            else
            {
                if (GUILayout.Button("RESUME", _button, GUILayout.Height(46))) SetPaused(false);
                GUILayout.Space(8);
                GUILayout.Label("Camera", GUI.skin.label);
                GUILayout.BeginHorizontal();
                if (GUILayout.Button("FPP", _button, GUILayout.Height(36))) SetCamera(true);
                if (GUILayout.Button("3PP", _button, GUILayout.Height(36))) SetCamera(false);
                GUILayout.EndHorizontal();
                GUILayout.Label("Display  (" + (Screen.fullScreen ? "Fullscreen" : "Windowed") + " — F11)", GUI.skin.label);
                GUILayout.BeginHorizontal();
                if (GUILayout.Button("FULLSCREEN", _button, GUILayout.Height(36))) MenuSettings.Fullscreen = true;
                if (GUILayout.Button("WINDOWED", _button, GUILayout.Height(36))) MenuSettings.Fullscreen = false;
                GUILayout.EndHorizontal();
                GUILayout.Label("Mouse sensitivity  " + MenuSettings.Sensitivity.ToString("F1"), GUI.skin.label);
                float sensitivity = GUILayout.HorizontalSlider(MenuSettings.Sensitivity, 0.2f, 3f);
                if (sensitivity != MenuSettings.Sensitivity)
                {
                    MenuSettings.Sensitivity = sensitivity;
                    match.blueInput.Sensitivity = sensitivity;
                }
                if (GUILayout.Button("CONTROLS / ROSETTE", _button, GUILayout.Height(42))) _showControls = true;
                if (GUILayout.Button("RESTART", _button, GUILayout.Height(42)))
                {
                    Time.timeScale = 1f;
                    Phase7Score.Reset();
                    SceneManager.LoadScene("Phase6_NemesisArena");
                }
                if (GUILayout.Button("MAIN MENU", _button, GUILayout.Height(42)))
                {
                    Time.timeScale = 1f;
                    SceneManager.LoadScene("MainMenu");
                }
            }
            GUILayout.EndArea();
        }
        private static void SetCamera(bool fpp)
        {
            MenuSettings.Fpp = fpp;
            BoxerCameraController camera = Object.FindAnyObjectByType<BoxerCameraController>();
            if (camera != null)
            {
                camera.startInFpp = fpp;
                camera.SetMode(fpp, false);
            }
        }
        private void EnsureStyles()
        {
            if (_heading != null) return;
            _heading = new GUIStyle(GUI.skin.label) { alignment = TextAnchor.MiddleCenter, fontSize = 30, fontStyle = FontStyle.Bold };
            _button = new GUIStyle(GUI.skin.button) { fontSize = 16, fontStyle = FontStyle.Bold };
        }
    }
}
