using System;
using System.IO;
using System.Net.Sockets;
using System.Text;
using System.Threading.Tasks;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace Nemesis.Boxing
{
    /// <summary>Lightweight, scene-independent front end for the Nemesis arena.</summary>
    public class MainMenu : MonoBehaviour
    {
        private static readonly string[] Styles =
        {
            BoxingStyles.Adaptive, BoxingStyles.Counter, BoxingStyles.Swarmer, BoxingStyles.Outboxer
        };
        private string _serverStatus = "Checking AI server…";
        private bool _alive;
        private GUIStyle _title, _button, _label;

        private void Start()
        {
            Cursor.visible = true;
            Cursor.lockState = CursorLockMode.None;
            _alive = true;
            ProbeServerLoop();
        }
        private void OnDisable() { _alive = false; }

        private async void ProbeServerLoop()
        {
            while (_alive)
            {
                _serverStatus = await Task.Run(CheckHealth);
                if (!_alive) break;
                await Task.Delay(2500);
            }
        }

        private static string CheckHealth()
        {
            try
            {
                using (var client = new TcpClient())
                {
                    var connect = client.ConnectAsync(NemesisLaunchConfig.Host, NemesisLaunchConfig.Port);
                    if (!connect.Wait(350)) return "AI server: offline";
                    using (NetworkStream stream = client.GetStream())
                    {
                        stream.ReadTimeout = 350;
                        stream.WriteTimeout = 350;
                        byte[] request = Encoding.UTF8.GetBytes("{\"cmd\":\"health\"}\n");
                        stream.Write(request, 0, request.Length);
                        using (var reader = new StreamReader(stream, Encoding.UTF8, false, 1024, true))
                        {
                            string reply = reader.ReadLine();
                            return !string.IsNullOrEmpty(reply) && reply.IndexOf("\"ok\":true", StringComparison.OrdinalIgnoreCase) >= 0
                                ? "AI server: ready" : "AI server: responding";
                        }
                    }
                }
            }
            catch { return "AI server: offline"; }
        }

        static readonly Color Gold = new Color(1f, .71f, .24f);
        static readonly Color Ink = new Color(.045f, .06f, .09f);

        private static void Fill(Rect rect, Color color)
        {
            GUI.color = color;
            GUI.DrawTexture(rect, Texture2D.whiteTexture);
            GUI.color = Color.white;
        }

        private bool Choice(Rect rect, string label, bool selected)
        {
            bool hover = rect.Contains(Event.current.mousePosition);
            Fill(rect, selected ? Gold : hover ? new Color(.23f,.28f,.36f) : new Color(.10f,.13f,.18f));
            _button.normal.textColor = selected ? Ink : Color.white;
            _button.hover.textColor = _button.active.textColor = _button.normal.textColor;
            return GUI.Button(rect, label, _button);
        }

        private void OnGUI()
        {
            if (_title == null)
            {
                _title = new GUIStyle(GUI.skin.label) { fontSize = 88, fontStyle = FontStyle.Bold };
                _button = new GUIStyle(GUIStyle.none) { fontSize = 15, fontStyle = FontStyle.Bold, alignment = TextAnchor.MiddleCenter };
                _label = new GUIStyle(GUI.skin.label) { fontSize = 14, fontStyle = FontStyle.Bold };
            }
            Matrix4x4 saved = GUI.matrix;
            float scale = Mathf.Min(Screen.width / 1152f, Screen.height / 720f);
            GUI.matrix = Matrix4x4.TRS(new Vector3(Screen.width * .065f, (Screen.height - 720 * scale) / 2, 0),
                Quaternion.identity, Vector3.one * scale);
            Fill(new Rect(4, 89, 48, 4), Gold);
            _label.normal.textColor = Gold;
            GUI.Label(new Rect(64, 80, 400, 26), "BOXING    /    THREE ROUNDS", _label);
            GUI.Label(new Rect(-2, 103, 530, 115), "NEMESIS", _title);
            _label.normal.textColor = new Color(.69f,.75f,.83f);
            GUI.Label(new Rect(0, 252, 460, 24), "OPPONENT STYLE", _label);
            for (int i = 0; i < Styles.Length; i++)
                if (Choice(new Rect(3 + i * 125, 286, 119, 47), Styles[i].Replace("STYLE_", ""), MenuSettings.RedStyle == Styles[i]))
                    MenuSettings.RedStyle = Styles[i];
            GUI.Label(new Rect(0, 355, 400, 24), "CAMERA", _label);
            if (Choice(new Rect(3, 384, 244, 44), "FIRST PERSON", MenuSettings.Fpp)) MenuSettings.Fpp = true;
            if (Choice(new Rect(253, 384, 244, 44), "THIRD PERSON", !MenuSettings.Fpp)) MenuSettings.Fpp = false;
            GUI.Label(new Rect(0, 442, 400, 24), "DISPLAY   [F11]", _label);
            bool isFs = MenuSettings.IsDisplayOverriddenByCli() ? Screen.fullScreen : MenuSettings.Fullscreen;
            if (Choice(new Rect(3, 471, 244, 44), "FULLSCREEN", isFs)) MenuSettings.Fullscreen = true;
            if (Choice(new Rect(253, 471, 244, 44), "WINDOWED", !isFs)) MenuSettings.Fullscreen = false;
            if (Choice(new Rect(3, 539, 368, 60), "PLAY", true))
                SceneManager.LoadScene("Phase6_NemesisArena");
            if (Choice(new Rect(377, 539, 120, 60), "QUIT", false)) Application.Quit();
            Fill(new Rect(4, 626, 8, 8), _serverStatus.EndsWith("ready") ? new Color(.32f,.92f,.67f) : Gold);
            GUI.Label(new Rect(22, 617, 470, 26), _serverStatus + "     /     GEMMA 3  1B", _label);
            GUI.matrix = saved;
        }
    }
}
