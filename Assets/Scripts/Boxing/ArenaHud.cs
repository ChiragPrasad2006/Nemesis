// Lightweight Canvas HUD: HP / stamina / guard bars, round and 90 s clock,
// Red style, last action tokens, live AI RTT and a keybind cheat sheet.
// The widget tree is built at runtime so the scene only needs one Canvas.
using UnityEngine;
using UnityEngine.UI;

namespace Nemesis.Boxing
{
    public class ArenaHud : MonoBehaviour
    {
        private MatchManager _match;

        private RectTransform _blueHp, _blueStam, _blueGuard;
        private RectTransform _redHp, _redStam, _redGuard;
        private Text _roundText, _clockText, _styleText, _tokensText, _netText, _winnerText;
        private Text _adaptText, _adaptStatusText;

        private Font _font;
        private static readonly Color PanelColor = new Color(0.04f, 0.05f, 0.07f, 0.78f);
        private static readonly Color BlueColor = new Color(0.25f, 0.55f, 1f);
        private static readonly Color RedColor = new Color(1f, 0.35f, 0.3f);
        private static readonly Color StaminaColor = new Color(1f, 0.82f, 0.25f);
        private static readonly Color GuardColor = new Color(0.4f, 0.95f, 0.7f);

        public void Bind(MatchManager match)
        {
            _match = match;
            Build();
        }

        private void Start()
        {
            if (_match == null)
            {
                _match = FindAnyObjectByType<MatchManager>();
                if (_match != null && _roundText == null) Build();
            }
        }

        private void Build()
        {
            if (_roundText != null) return;
            // Clear any saved/preview HUD children so repeated Bind() or Play Mode entry never stacks duplicates.
            for (int i = transform.childCount - 1; i >= 0; i--)
            {
                GameObject child = transform.GetChild(i).gameObject;
                if (Application.isPlaying) Destroy(child);
                else DestroyImmediate(child);
            }
            _font = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");

            Canvas canvas = GetComponent<Canvas>();
            if (canvas == null) canvas = gameObject.AddComponent<Canvas>();
            if (Camera.main != null)
            {
                canvas.renderMode = RenderMode.ScreenSpaceCamera;
                canvas.worldCamera = Camera.main;
                canvas.planeDistance = 0.5f;
            }
            else
            {
                canvas.renderMode = RenderMode.ScreenSpaceOverlay;
            }
            if (GetComponent<CanvasScaler>() == null)
            {
                CanvasScaler scaler = gameObject.AddComponent<CanvasScaler>();
                scaler.uiScaleMode = CanvasScaler.ScaleMode.ScaleWithScreenSize;
                scaler.referenceResolution = new Vector2(1920, 1080);
                scaler.matchWidthOrHeight = 0.5f;
            }

            RectTransform root = GetComponent<RectTransform>();
            if (root == null) root = gameObject.AddComponent<RectTransform>();

            // Blue panel (top-left).
            RectTransform bluePanel = Panel(root, "BluePanel", new Vector2(0, 1), new Vector2(20, -20), new Vector2(470, 160));
            Label(bluePanel, "Name", "BLUE  (YOU)", 20, TextAnchor.UpperLeft, new Vector2(14, -10), new Vector2(440, 28), BlueColor);
            _blueHp = CreateBar(bluePanel, "HP", 14, -44, 442, 22, BlueColor);
            _blueStam = CreateBar(bluePanel, "STAM", 14, -80, 442, 22, StaminaColor);
            _blueGuard = CreateBar(bluePanel, "GUARD", 14, -116, 442, 22, GuardColor);

            // Red panel (top-right).
            RectTransform redPanel = Panel(root, "RedPanel", new Vector2(1, 1), new Vector2(-20, -20), new Vector2(470, 160));
            Label(redPanel, "Name", "RED  (GEMMA 3 1B)", 20, TextAnchor.UpperRight, new Vector2(14, -10), new Vector2(440, 28), RedColor);
            _redHp = CreateBar(redPanel, "HP", 14, -44, 442, 22, RedColor);
            _redStam = CreateBar(redPanel, "STAM", 14, -80, 442, 22, StaminaColor);
            _redGuard = CreateBar(redPanel, "GUARD", 14, -116, 442, 22, GuardColor);

            // Centre clock.
            RectTransform clockPanel = Panel(root, "ClockPanel", new Vector2(0.5f, 1), new Vector2(0, -20), new Vector2(420, 90));
            _roundText = Label(clockPanel, "Round", "ROUND 1 / 3", 24, TextAnchor.UpperCenter, new Vector2(10, -8), new Vector2(400, 30), Color.white);
            _clockText = Label(clockPanel, "Clock", "1:30", 34, TextAnchor.UpperCenter, new Vector2(10, -36), new Vector2(400, 48), Color.white);

            // Bottom-left: tokens + live link.
            RectTransform infoPanel = Panel(root, "InfoPanel", new Vector2(0, 0), new Vector2(20, 20), new Vector2(680, 210));
            _tokensText = Label(infoPanel, "Tokens", "", 16, TextAnchor.UpperLeft, new Vector2(16, -12), new Vector2(650, 100), Color.white);
            _netText = Label(infoPanel, "Net", "", 16, TextAnchor.UpperLeft, new Vector2(16, -112), new Vector2(650, 46), Color.Lerp(Color.white, BlueColor, 0.5f));

            // Bottom-centre: the post-battle adaptation trigger + live status.
            RectTransform adaptPanel = Panel(root, "AdaptPanel", new Vector2(0.5f, 0), new Vector2(0, 20), new Vector2(460, 64));
            _adaptText = Label(adaptPanel, "Adapt", "ADAPT AI (F9)", 18, TextAnchor.UpperCenter,
                new Vector2(10, -8), new Vector2(440, 26), new Color(1f, 0.85f, 0.45f));
            _adaptStatusText = Label(adaptPanel, "AdaptStatus", "", 15, TextAnchor.UpperCenter,
                new Vector2(10, -36), new Vector2(440, 24), new Color(0.85f, 0.88f, 0.95f));

            // Bottom-right: style + keybinds.
            RectTransform keysPanel = Panel(root, "KeysPanel", new Vector2(1, 0), new Vector2(-20, 20), new Vector2(640, 230));
            _styleText = Label(keysPanel, "Style", "RED STYLE: ADAPTIVE (F1-F4)", 16, TextAnchor.UpperRight, new Vector2(16, -10), new Vector2(608, 24), Color.white);
            Label(keysPanel, "Cheat",
                "W/S in-out  A/D circle  Shift+S dash  Q/E pivot\n" +
                "LMB jab  RMB cross  1 hookL  2 hookR  3 uppercut  4 body\n" +
                "Space high guard  Ctrl low guard  Z/X slip  C duck  F feint\n" +
                "F1-F4 red style   F9 adapt AI   R restart",
                14, TextAnchor.UpperRight, new Vector2(16, -40), new Vector2(608, 150),
                new Color(0.85f, 0.88f, 0.95f));

            // Winner overlay (hidden until the bout ends).
            _winnerText = Label(root, "Winner", "", 56, TextAnchor.MiddleCenter,
                new Vector2(0, 0), new Vector2(0, 0), Color.white);
            RectTransform winRect = _winnerText.rectTransform;
            winRect.anchorMin = new Vector2(0.5f, 0.5f);
            winRect.anchorMax = new Vector2(0.5f, 0.5f);
            winRect.sizeDelta = new Vector2(1100, 100);
            winRect.anchoredPosition = Vector2.zero;
            _winnerText.gameObject.SetActive(false);
        }

        private RectTransform Panel(RectTransform parent, string name, Vector2 anchor, Vector2 position, Vector2 size)
        {
            var go = new GameObject(name, typeof(RectTransform), typeof(Image));
            var rect = (RectTransform)go.transform;
            rect.SetParent(parent, false);
            rect.anchorMin = anchor;
            rect.anchorMax = anchor;
            rect.pivot = anchor;
            rect.sizeDelta = size;
            rect.anchoredPosition = position;
            go.GetComponent<Image>().color = PanelColor;
            return rect;
        }

        private Text Label(RectTransform parent, string name, string text, int size, TextAnchor alignment,
            Vector2 position, Vector2 boxSize, Color color)
        {
            var go = new GameObject(name, typeof(RectTransform), typeof(Text));
            var rect = (RectTransform)go.transform;
            rect.SetParent(parent, false);
            rect.anchorMin = new Vector2(0, 1);
            rect.anchorMax = new Vector2(0, 1);
            rect.pivot = new Vector2(0, 1);
            rect.anchoredPosition = position;
            rect.sizeDelta = boxSize;
            var label = go.GetComponent<Text>();
            label.font = _font;
            label.text = text;
            label.fontSize = size;
            label.alignment = alignment;
            label.color = color;
            label.horizontalOverflow = HorizontalWrapMode.Wrap;
            label.verticalOverflow = VerticalWrapMode.Overflow;
            return label;
        }

        private RectTransform CreateBar(RectTransform parent, string name, float x, float y, float width, float height, Color color)
        {
            var bg = new GameObject(name + "BG", typeof(RectTransform), typeof(Image));
            var bgRect = (RectTransform)bg.transform;
            bgRect.SetParent(parent, false);
            bgRect.anchorMin = new Vector2(0, 1);
            bgRect.anchorMax = new Vector2(0, 1);
            bgRect.pivot = new Vector2(0, 1);
            bgRect.anchoredPosition = new Vector2(x, y);
            bgRect.sizeDelta = new Vector2(width, height);
            bg.GetComponent<Image>().color = new Color(0, 0, 0, 0.55f);

            var fill = new GameObject(name + "Fill", typeof(RectTransform), typeof(Image));
            var fillRect = (RectTransform)fill.transform;
            fillRect.SetParent(bgRect, false);
            fillRect.anchorMin = new Vector2(0, 0);
            fillRect.anchorMax = new Vector2(1, 1);
            fillRect.pivot = new Vector2(0, 0.5f);
            fillRect.offsetMin = new Vector2(2, 2);
            fillRect.offsetMax = new Vector2(-2, -2);
            fill.GetComponent<Image>().color = color;
            return fillRect;
        }

        private static void SetBar(RectTransform fill, float value01)
        {
            if (fill == null) return;
            float v = Mathf.Clamp01(value01);
            fill.anchorMax = new Vector2(v, 1f);
        }

        // Fills the HUD with a representative snapshot. Used by the editor
        // screenshot pass, where no play-mode Update runs.
        public void ApplyPreviewValues()
        {
            if (_roundText == null) return;
            _roundText.text = "ROUND 1 / 3";
            _clockText.text = "1:27";
            _styleText.text = "RED STYLE: ADAPTIVE   (F1-F4)";
            _tokensText.text =
                "OBS  D_MID R_CENTER ANG_ALIGNED RS_HIGH ST_NEUTRAL HP_EVEN CLK_EARLY\n" +
                "BLUE A_JAB   RED D_BLK_HI";
            _netText.text = "AI LINK ONLINE   RTT 6.4 ms   ctx 371/380   |   AI ready";
            SetBar(_blueHp, 0.82f);
            SetBar(_blueStam, 0.64f);
            SetBar(_blueGuard, 0.9f);
            SetBar(_redHp, 0.74f);
            SetBar(_redStam, 0.71f);
            SetBar(_redGuard, 0.88f);
        }

        private void Update()
        {
            if (_match == null || _roundText == null) return;

            SetBar(_blueHp, _match.BlueHp / 100f);
            SetBar(_blueStam, _match.BlueStamina / 100f);
            SetBar(_blueGuard, _match.BlueGuard / 100f);
            SetBar(_redHp, _match.RedHp / 100f);
            SetBar(_redStam, _match.RedStamina / 100f);
            SetBar(_redGuard, _match.RedGuard / 100f);

            _roundText.text = "ROUND " + _match.Round + " / " + _match.Rounds;
            int totalSeconds = Mathf.CeilToInt(Mathf.Max(0f, _match.SecondsLeft));
            _clockText.text = (totalSeconds / 60) + ":" + (totalSeconds % 60).ToString("00");
            _clockText.color = totalSeconds <= RingStateSerializer.LateSeconds ? new Color(1f, 0.4f, 0.35f) : Color.white;
            _styleText.text = "RED STYLE: " + _match.RedStyle.Replace("STYLE_", "") + "   (F1-F4)";

            string[] obs = _match.LastObs;
            string obsLine = (obs != null && obs.Length == 7 && !string.IsNullOrEmpty(obs[0]))
                ? string.Join(" ", obs)
                : "waiting for first tick";
            _tokensText.text =
                "OBS  " + obsLine + "\n" +
                "BLUE " + _match.LastBlueAction + "   RED " + _match.LastRedAction +
                (_match.RedWindup ? "   [RED WINDUP]" : "");

            float rtt = _match.aiClient != null ? _match.aiClient.LastRttMs : 0f;
            int ctx = _match.aiClient != null ? _match.aiClient.CtxLen : 0;
            bool up = _match.ServerUp;
            _netText.text =
                "AI LINK " + (up ? "ONLINE" : "OFFLINE / FALLBACK") +
                "   RTT " + rtt.ToString("F1") + " ms" +
                "   ctx " + ctx + "/380" +
                "   |   " + _match.StatusLine;
            _netText.color = up ? Color.Lerp(Color.white, BlueColor, 0.6f) : new Color(1f, 0.5f, 0.45f);

            bool over = _match.IsMatchOver;
            if (_winnerText.gameObject.activeSelf != over) _winnerText.gameObject.SetActive(over);
            if (over) _winnerText.text = _match.WinnerText + "\n(press R to restart)";

            // Phase 5: adaptation trigger + live status.
            var adaptStatus = _match.AdaptStatus;
            if (string.IsNullOrEmpty(adaptStatus))
            {
                adaptStatus = _match.AdaptRunning ? "Adapting..." : "ready";
            }
            if (_adaptStatusText != null) _adaptStatusText.text = adaptStatus;
            _adaptText.color = adaptStatus.StartsWith("Adapt failed")
                ? new Color(1f, 0.45f, 0.4f)
                : (adaptStatus.StartsWith("Adapted") ? new Color(0.45f, 0.95f, 0.7f) : new Color(1f, 0.85f, 0.45f));
        }
    }
}
