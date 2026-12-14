// Lightweight Canvas HUD: HP / stamina / guard bars, round and 90 s clock,
// Red style, compact token/network strip, toggleable keybind cheat-sheet (H),
// camera mode badge (FPP / 3PP [V]), FPP ring/corner/flank danger overlays,
// and red screen-edge damage vignette flash.
using UnityEngine;
using UnityEngine.UI;

namespace Nemesis.Boxing
{
    public class ArenaHud : MonoBehaviour
    {
        private MatchManager _match;

        private RectTransform _blueHp, _blueStam, _blueGuard;
        private RectTransform _redHp, _redStam, _redGuard;
        private Text _roundText, _clockText, _styleText, _tokensText, _netText;
        private Text _adaptText, _adaptStatusText, _camBadgeText, _controlsHintText;
        private GameObject _cheatSheetGo;
        private Image _damageFlashImg;
        private Image _ropeDangerBottom, _flankLeft, _flankRight;
        private Text _ropeDangerText, _flankLeftText, _flankRightText;
        private CombatRosette _rosette;
        private PlayerInputHandler _playerInput;

        private bool _showControls;
        private Font _font;

        private static readonly Color PanelColor = new Color(0.04f, 0.05f, 0.08f, 0.72f);
        private static readonly Color BlueColor = new Color(0.28f, 0.60f, 1f);
        private static readonly Color RedColor = new Color(1f, 0.34f, 0.28f);
        private static readonly Color StaminaColor = new Color(1f, 0.82f, 0.25f);
        private static readonly Color GuardColor = new Color(0.38f, 0.94f, 0.72f);
        private static readonly Color DangerColor = new Color(1f, 0.24f, 0.18f, 0.75f);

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
            for (int i = transform.childCount - 1; i >= 0; i--)
            {
                GameObject child = transform.GetChild(i).gameObject;
                if (Application.isPlaying) Destroy(child);
                else DestroyImmediate(child);
            }
            _font = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");

            Canvas canvas = GetComponent<Canvas>();
            if (canvas == null) canvas = gameObject.AddComponent<Canvas>();
            canvas.renderMode = RenderMode.ScreenSpaceOverlay;
            if (GetComponent<CanvasScaler>() == null)
            {
                CanvasScaler scaler = gameObject.AddComponent<CanvasScaler>();
                scaler.uiScaleMode = CanvasScaler.ScaleMode.ScaleWithScreenSize;
                scaler.referenceResolution = new Vector2(1920, 1080);
                scaler.matchWidthOrHeight = 0.5f;
            }

            RectTransform root = GetComponent<RectTransform>();
            if (root == null) root = gameObject.AddComponent<RectTransform>();

            // Full-screen damage flash overlay (behind HUD panels).
            _damageFlashImg = FullEdgeOverlay(root, "DamageFlash", new Color(0.95f, 0.12f, 0.08f, 0f));

            BuildRosette(root);

            // FPP Ring / Corner / Flank awareness indicators.
            _ropeDangerBottom = EdgeStrip(root, "RopeDanger", new Vector2(0.5f, 0f), new Vector2(0, 6), new Vector2(720, 26), new Color(1f, 0.28f, 0.14f, 0.85f));
            _ropeDangerText = Label(_ropeDangerBottom.rectTransform, "Txt", "BACK AGAINST ROPES", 15, TextAnchor.MiddleCenter, Vector2.zero, new Vector2(720, 26), Color.white);
            _ropeDangerBottom.gameObject.SetActive(false);

            _flankLeft = EdgeStrip(root, "FlankLeft", new Vector2(0f, 0.5f), new Vector2(18, 0), new Vector2(44, 180), DangerColor);
            _flankLeftText = Label(_flankLeft.rectTransform, "Txt", "<\nF\nL\nA\nN\nK", 16, TextAnchor.MiddleCenter, Vector2.zero, new Vector2(44, 180), Color.white);
            _flankLeft.gameObject.SetActive(false);

            _flankRight = EdgeStrip(root, "FlankRight", new Vector2(1f, 0.5f), new Vector2(-18, 0), new Vector2(44, 180), DangerColor);
            _flankRightText = Label(_flankRight.rectTransform, "Txt", ">\nF\nL\nA\nN\nK", 16, TextAnchor.MiddleCenter, Vector2.zero, new Vector2(44, 180), Color.white);
            _flankRight.gameObject.SetActive(false);

            // Blue panel (top-left, compact).
            RectTransform bluePanel = Panel(root, "BluePanel", new Vector2(0, 1), new Vector2(20, -18), new Vector2(440, 134));
            Label(bluePanel, "Name", "BLUE  (YOU)", 18, TextAnchor.UpperLeft, new Vector2(14, -8), new Vector2(412, 24), BlueColor);
            _blueHp = CreateBar(bluePanel, "HP", 14, -36, 412, 20, BlueColor);
            _blueStam = CreateBar(bluePanel, "STAM", 14, -66, 412, 18, StaminaColor);
            _blueGuard = CreateBar(bluePanel, "GUARD", 14, -94, 412, 18, GuardColor);

            // Red panel (top-right, compact).
            RectTransform redPanel = Panel(root, "RedPanel", new Vector2(1, 1), new Vector2(-20, -18), new Vector2(440, 134));
            Label(redPanel, "Name", "RED  (GEMMA 3 1B)", 18, TextAnchor.UpperRight, new Vector2(14, -8), new Vector2(412, 24), RedColor);
            _redHp = CreateBar(redPanel, "HP", 14, -36, 412, 20, RedColor);
            _redStam = CreateBar(redPanel, "STAM", 14, -66, 412, 18, StaminaColor);
            _redGuard = CreateBar(redPanel, "GUARD", 14, -94, 412, 18, GuardColor);

            // Centre clock + camera badge.
            RectTransform clockPanel = Panel(root, "ClockPanel", new Vector2(0.5f, 1), new Vector2(0, -18), new Vector2(360, 102));
            _roundText = Label(clockPanel, "Round", "ROUND 1 / 3", 20, TextAnchor.UpperCenter, new Vector2(10, -6), new Vector2(340, 24), Color.white);
            _clockText = Label(clockPanel, "Clock", "1:30", 32, TextAnchor.UpperCenter, new Vector2(10, -30), new Vector2(340, 40), Color.white);
            _camBadgeText = Label(clockPanel, "CamBadge", "CAM: FPP   [V] Toggle", 14, TextAnchor.UpperCenter, new Vector2(10, -72), new Vector2(340, 22), new Color(0.75f, 0.88f, 1f));

            // Bottom-left: compact tokens + live link (slim height, doesn't block ring corners).
            RectTransform infoPanel = Panel(root, "InfoPanel", new Vector2(0, 0), new Vector2(20, 18), new Vector2(730, 82));
            _tokensText = Label(infoPanel, "Tokens", "", 13, TextAnchor.UpperLeft, new Vector2(12, -8), new Vector2(706, 40), Color.white);
            _netText = Label(infoPanel, "Net", "", 13, TextAnchor.UpperLeft, new Vector2(12, -52), new Vector2(706, 22), Color.Lerp(Color.white, BlueColor, 0.55f));

            // Bottom-centre: compact post-battle adaptation badge.
            RectTransform adaptPanel = Panel(root, "AdaptPanel", new Vector2(0.5f, 0), new Vector2(0, 18), new Vector2(380, 52));
            _adaptText = Label(adaptPanel, "Adapt", "ADAPT AI (F9)", 15, TextAnchor.UpperCenter,
                new Vector2(10, -6), new Vector2(360, 20), new Color(1f, 0.85f, 0.45f));
            _adaptStatusText = Label(adaptPanel, "AdaptStatus", "ready", 12, TextAnchor.UpperCenter,
                new Vector2(10, -28), new Vector2(360, 18), new Color(0.85f, 0.88f, 0.95f));

            // Bottom-right: compact style/controls bar (cheat-sheet toggles via H).
            RectTransform keysBar = Panel(root, "KeysBar", new Vector2(1, 0), new Vector2(-20, 18), new Vector2(440, 52));
            _styleText = Label(keysBar, "Style", "RED STYLE: ADAPTIVE (F1-F4)", 14, TextAnchor.UpperRight, new Vector2(12, -6), new Vector2(416, 20), Color.white);
            _controlsHintText = Label(keysBar, "Hint", "[H] Controls   [V] Cam   [F11] Fullscreen   [Esc] Pause", 12, TextAnchor.UpperRight, new Vector2(12, -28), new Vector2(416, 18), new Color(0.78f, 0.84f, 0.94f));

            // Collapsible cheat sheet (above bottom-right bar, hidden by default in FPP).
            RectTransform cheatPanel = Panel(root, "CheatPanel", new Vector2(1, 0), new Vector2(-20, 78), new Vector2(480, 118));
            Label(cheatPanel, "Cheat",
                "W/S in-out  A/D circle  Shift+S dash  Q/E pivot\n" +
                "LMB aim / hold for power  RMB guard  1 hookL  2 hookR  3 uppercut  4 body\n" +
                "Space + A/D slip, S dash, Ctrl duck   F feint\n" +
                "F1-F4 style  F9 adapt  V camera  F11 fullscreen  H toggle help  R restart",
                13, TextAnchor.MiddleRight, new Vector2(12, -8), new Vector2(456, 102),
                new Color(0.88f, 0.91f, 0.97f));
            _cheatSheetGo = cheatPanel.gameObject;
            _cheatSheetGo.SetActive(false);


        }

        private void BuildRosette(RectTransform root)
        {
            var go = new GameObject("Combat Rosette", typeof(RectTransform), typeof(CanvasRenderer), typeof(CombatRosette));
            _rosette = go.GetComponent<CombatRosette>();
            _rosette.raycastTarget = false;
            _rosette.rectTransform.SetParent(root, false);
            _rosette.rectTransform.sizeDelta = Vector2.one * 200;
        }

        private Image FullEdgeOverlay(RectTransform parent, string name, Color color)
        {
            var go = new GameObject(name, typeof(RectTransform), typeof(Image));
            var rect = (RectTransform)go.transform;
            rect.SetParent(parent, false);
            rect.anchorMin = Vector2.zero;
            rect.anchorMax = Vector2.one;
            rect.offsetMin = Vector2.zero;
            rect.offsetMax = Vector2.zero;
            var img = go.GetComponent<Image>();
            img.color = color;
            img.raycastTarget = false;
            return img;
        }

        private Image EdgeStrip(RectTransform parent, string name, Vector2 anchor, Vector2 pos, Vector2 size, Color color)
        {
            var go = new GameObject(name, typeof(RectTransform), typeof(Image));
            var rect = (RectTransform)go.transform;
            rect.SetParent(parent, false);
            rect.anchorMin = anchor;
            rect.anchorMax = anchor;
            rect.pivot = anchor;
            rect.anchoredPosition = pos;
            rect.sizeDelta = size;
            var img = go.GetComponent<Image>();
            img.color = color;
            img.raycastTarget = false;
            return img;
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
            var img = go.GetComponent<Image>();
            img.color = PanelColor;
            img.raycastTarget = false;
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
            label.raycastTarget = false;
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

        public void ApplyPreviewValues()
        {
            if (_roundText == null) return;
            _roundText.text = "ROUND 1 / 3";
            _clockText.text = "1:27";
            _styleText.text = "RED STYLE: ADAPTIVE (F1-F4)";
            bool isFpp = _match != null && _match.cameraController != null && _match.cameraController.IsFpp;
            if (_camBadgeText != null) _camBadgeText.text = "CAM: " + (isFpp ? "FPP" : "3PP") + "   [V] Toggle";
            _tokensText.text =
                "OBS  D_MID R_CENTER ANG_ALIGNED RS_HIGH ST_NEUTRAL HP_EVEN CLK_EARLY\n" +
                "BLUE A_JAB   RED D_BLK_HI";
            _netText.text = "AI LINK ONLINE   RTT 6.4 ms   ctx 371/380   |   AI ready";
            SetBar(_blueHp, 0.88f);
            SetBar(_blueStam, 0.72f);
            SetBar(_blueGuard, 0.92f);
            SetBar(_redHp, 0.79f);
            SetBar(_redStam, 0.76f);
            SetBar(_redGuard, 0.86f);
        }

        private void Update()
        {
            if (_match == null || _roundText == null) return;
            if (_playerInput == null && _match.blueInput != null) _playerInput = _match.blueInput;

            if (Input.GetKeyDown(KeyCode.H))
            {
                _showControls = !_showControls;
                if (_cheatSheetGo != null) _cheatSheetGo.SetActive(_showControls);
            }

            SetBar(_blueHp, _match.BlueHp / 100f);
            SetBar(_blueStam, _match.BlueStamina / 100f);
            SetBar(_blueGuard, _match.BlueGuard / 100f);
            SetBar(_redHp, _match.RedHp / 100f);
            SetBar(_redStam, _match.RedStamina / 100f);
            SetBar(_redGuard, _match.RedGuard / 100f);

            UpdateRosette();
            _tokensText.transform.parent.gameObject.SetActive(_showControls);
            _adaptText.transform.parent.gameObject.SetActive(_match.AdaptRunning);

            _roundText.text = "ROUND " + _match.Round + " / " + _match.Rounds;
            int totalSeconds = Mathf.CeilToInt(Mathf.Max(0f, _match.SecondsLeft));
            _clockText.text = (totalSeconds / 60) + ":" + (totalSeconds % 60).ToString("00");
            _clockText.color = totalSeconds <= RingStateSerializer.LateSeconds ? new Color(1f, 0.4f, 0.35f) : Color.white;
            _styleText.text = "RED STYLE: " + _match.RedStyle.Replace("STYLE_", "") + " (F1-F4)";

            bool isFpp = _match.cameraController != null && _match.cameraController.IsFpp;
            if (_camBadgeText != null)
            {
                _camBadgeText.text = "CAM: " + (isFpp ? "FPP" : "3PP") + "   [V] Toggle";
            }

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

            // Damage vignette flash.
            if (_damageFlashImg != null)
            {
                float flash = _match.vfx != null ? _match.vfx.DamageFlash : 0f;
                _damageFlashImg.color = new Color(0.95f, 0.12f, 0.08f, flash * 0.28f);
            }

            // FPP Ring / Corner / Flank awareness indicators.
            string ringTok = (obs != null && obs.Length > 1) ? obs[1] : "";
            string angTok = (obs != null && obs.Length > 2) ? obs[2] : "";
            bool ropeDanger = isFpp && (ringTok == "R_BLUE_ROPE" || ringTok == "R_BLUE_CORNER");
            if (_ropeDangerBottom != null)
            {
                _ropeDangerBottom.gameObject.SetActive(ropeDanger);
                if (ropeDanger && _ropeDangerText != null)
                {
                    _ropeDangerText.text = ringTok == "R_BLUE_CORNER"
                        ? "TRAPPED IN CORNER — PIVOT / CIRCLE OUT"
                        : "BACK AGAINST ROPES";
                }
            }
            if (_flankLeft != null) _flankLeft.gameObject.SetActive(isFpp && angTok == "ANG_R_FLANK_L");
            if (_flankRight != null) _flankRight.gameObject.SetActive(isFpp && angTok == "ANG_R_FLANK_R");

            string adaptStatus = _match.AdaptStatus;
            if (string.IsNullOrEmpty(adaptStatus))
            {
                adaptStatus = _match.AdaptRunning ? "Adapting..." : "ready";
            }
            if (_adaptStatusText != null) _adaptStatusText.text = adaptStatus;
            _adaptText.color = adaptStatus.StartsWith("Adapt failed")
                ? new Color(1f, 0.45f, 0.4f)
                : (adaptStatus.StartsWith("Adapted") ? new Color(0.45f, 0.95f, 0.7f) : new Color(1f, 0.85f, 0.45f));
        }

        private void UpdateRosette()
        {
            if (_rosette == null || _playerInput == null) return;
            _rosette.enabled = !_match.IsMatchOver && Time.timeScale > 0f;
            _rosette.Present(_playerInput, _match.LastBlueAction);
        }

        private void LateUpdate()
        {
            if (_match == null || _rosette == null || _match.cameraController == null) return;
            Camera cam = _match.cameraController.GetComponent<Camera>();
            Vector3 target = cam.WorldToViewportPoint(_match.red.transform.position + Vector3.up * 1.24f);
            Vector2 anchor = new Vector2(Mathf.Clamp(target.x, .08f, .92f), Mathf.Clamp(target.y, .18f, .82f));
            _rosette.rectTransform.anchorMin = _rosette.rectTransform.anchorMax = anchor;
            _rosette.rectTransform.anchoredPosition = Vector2.zero;
        }
    }
}
