using UnityEngine;
using UnityEngine.EventSystems;
using UnityEngine.SceneManagement;
using UnityEngine.UI;
using static Nemesis.Boxing.ArenaUI;

namespace Nemesis.Boxing
{
    public sealed class PauseMenu : MonoBehaviour
    {
        internal const string Bindings =
            "WASD    Move / orbit      Q / E    Pivot\n" +
            "MOUSE    Aim the four-zone rosette\n" +
            "LMB    Strike / hold for power\n" +
            "RMB    Guard / time a perfect block\n" +
            "1 / 2    Hooks      3    Uppercut      4    Body\n" +
            "SPACE + A / D    Slip      CTRL + SPACE    Duck\n" +
            "SHIFT + S    Dash      F    Feint      G    Cut in\n" +
            "F1 - F4    AI style      F9    Adapt\n" +
            "V    Camera      F11    Display      ESC    Pause";

        private const float Width = 424;
        private static readonly Vector2 Center = Vector2.one * .5f;
        private MatchManager _match;
        private bool _paused, _displayOverride;
        private GameObject _overlay;
        private RectTransform _menu, _help;
        private Button _first, _back, _fpp, _third, _fullscreen, _windowed;
        private Slider _slider;
        private Text _value;

        private void Start()
        {
            _match = FindAnyObjectByType<MatchManager>();
            _displayOverride = MenuSettings.IsDisplayOverriddenByCli();
            Build();
            SetPaused(false);
        }

        private void Build()
        {
            _overlay = new GameObject("Pause Canvas", typeof(Canvas), typeof(CanvasScaler), typeof(GraphicRaycaster));
            _overlay.transform.SetParent(transform, false);
            Canvas canvas = _overlay.GetComponent<Canvas>();
            canvas.renderMode = RenderMode.ScreenSpaceOverlay;
            canvas.sortingOrder = 500;
            var scaler = _overlay.GetComponent<CanvasScaler>();
            scaler.uiScaleMode = CanvasScaler.ScaleMode.ScaleWithScreenSize;
            scaler.referenceResolution = new Vector2(1152, 720);
            scaler.screenMatchMode = CanvasScaler.ScreenMatchMode.Expand;
            if (!EventSystem.current)
                new GameObject("Pause Events", typeof(EventSystem), typeof(StandaloneInputModule)).transform.SetParent(_overlay.transform, false);

            var dim = Block(_overlay.transform, "Dim", new Color32(8, 12, 22, 184), 0, 0, 0, 0, Center);
            dim.raycastTarget = true;
            dim.rectTransform.anchorMin = Vector2.zero;
            dim.rectTransform.anchorMax = Vector2.one;

            _menu = Card("PAUSED");
            float y = -80;
            _first = Choice(_menu, "RESUME", 0, y, Width, () => SetPaused(false));
            Highlight(_first, true);
            y -= 64;
            Caption("CAMERA", y);
            _fpp = Choice(_menu, "FPP", 146, y, 136, () => SetCamera(true));
            _third = Choice(_menu, "3PP", 288, y, 136, () => SetCamera(false));
            y -= 52;
            Caption("DISPLAY", y);
            _fullscreen = Choice(_menu, "FULLSCREEN", 146, y, 136, () => MenuSettings.Fullscreen = true);
            _windowed = Choice(_menu, "WINDOWED", 288, y, 136, () => MenuSettings.Fullscreen = false);
            y -= 53;
            Caption("MOUSE SENSITIVITY", y, 250);
            _value = Label(_menu, "Value", "", 17, Amber, 352, y, 72, 44, TextAnchor.MiddleRight);
            BuildSlider(y - 34);
            y -= 82;
            Choice(_menu, "CONTROLS / ROSETTE", 0, y, Width, () => ShowHelp(true));
            y -= 52;
            Choice(_menu, "RESTART MATCH", 0, y, Width, () => { SetPaused(false); _match.BeginMatch(); });
            y -= 52;
            Choice(_menu, "MAIN MENU", 0, y, Width, () => SceneManager.LoadScene("MainMenu"));
            Fit(_menu, y);

            _help = Card("CONTROLS");
            Label(_help, "Bindings", Bindings, 17, Color.white, 0, -76, Width, 258, TextAnchor.MiddleLeft);
            _back = Choice(_help, "BACK", 0, -344, Width, () => ShowHelp(false));
            Highlight(_back, true);
            Fit(_help, -344);
        }

        private RectTransform Card(string title)
        {
            var frame = Block(_overlay.transform, title, new Color32(65, 76, 97, 255), 0, 0, Width + 58, 0, Center);
            var face = Block(frame.transform, "Card", Navy, 1, -1, Width + 56, 0);
            Block(face.transform, "Accent", Amber, 0, 0, Width + 56, 4);
            var content = Rect(face.transform, "Content", 28, 0, Width, 0);
            Label(content, "Title", title, 34, Color.white, 0, -16, Width, 52, TextAnchor.MiddleLeft);
            Label(content, "Brand", "NEMESIS", 15, Amber, 300, -16, 124, 52, TextAnchor.MiddleRight);
            return content;
        }

        private static void Fit(RectTransform content, float lastButtonY)
        {
            float height = -lastButtonY + 44 + 28;
            content.sizeDelta = new Vector2(Width, height);
            ((RectTransform)content.parent).sizeDelta = new Vector2(Width + 56, height);
            ((RectTransform)content.parent.parent).sizeDelta = new Vector2(Width + 58, height + 2);
        }

        private void Caption(string title, float y, float width = 142) =>
            Label(_menu, title, title, 15, Muted, 0, y, width, 44, TextAnchor.MiddleLeft);

        private static Button Choice(Transform parent, string title, float x, float y, float w, UnityEngine.Events.UnityAction action)
        {
            Image bg = Block(parent, title, Slate, x, y, w, 44);
            bg.raycastTarget = true;
            Label(bg.transform, "Label", title, 15, Color.white, 0, 0, w, 44);
            var button = bg.gameObject.AddComponent<Button>();
            button.targetGraphic = bg;
            ColorBlock colors = button.colors;
            colors.normalColor = colors.selectedColor = Color.white;
            colors.highlightedColor = new Color(.88f, .88f, .88f);
            colors.pressedColor = new Color(.55f, .55f, .55f);
            button.colors = colors;
            button.onClick.AddListener(action);
            return button;
        }

        private static void Highlight(Button button, bool selected)
        {
            Color target = selected ? Amber : Slate;
            if (button.image.color == target) return;
            button.image.color = target;
            button.GetComponentInChildren<Text>(true).color = selected ? Color.black : Color.white;
        }

        private void BuildSlider(float y)
        {
            Image hitArea = Block(_menu, "Sensitivity", Color.clear, 0, y, Width, 28);
            hitArea.raycastTarget = true;
            Block(hitArea.transform, "Track", Slate, 0, -11, Width, 6);
            var channel = Rect(hitArea.transform, "Channel", 6, -11, Width - 12, 6);
            var fill = Block(channel, "Fill", Amber, 0, 0, 0, 0, Center);
            var handle = Block(channel, "Handle", Amber, 0, 0, 12, 14, Center);
            _slider = hitArea.gameObject.AddComponent<Slider>();
            _slider.transition = Selectable.Transition.None;
            _slider.minValue = .2f;
            _slider.maxValue = 3;
            _slider.fillRect = fill.rectTransform;
            _slider.handleRect = handle.rectTransform;
            _slider.targetGraphic = handle;
            _slider.onValueChanged.AddListener(value =>
            {
                MenuSettings.Sensitivity = value;
                _value.text = value.ToString("F2");
                if (_match && _match.blueInput) _match.blueInput.Sensitivity = value;
            });
        }

        private void ShowHelp(bool visible)
        {
            _menu.parent.parent.gameObject.SetActive(!visible);
            _help.parent.parent.gameObject.SetActive(visible);
            (_help.gameObject.activeInHierarchy ? _back : _first).Select();
        }

        private void Update()
        {
            if (_match && _match.IsMatchOver)
            {
                if (_paused) SetPaused(false);
                Cursor.visible = true;
                Cursor.lockState = CursorLockMode.None;
                return;
            }

            if (Input.GetKeyDown(KeyCode.Escape)) SetPaused(!_paused);
            if (_paused) SyncChoices();
        }

        private void SyncChoices()
        {
            bool fpp = _match && _match.cameraController ? _match.cameraController.IsFpp : MenuSettings.Fpp;
            bool full = _displayOverride ? Screen.fullScreen : MenuSettings.Fullscreen;
            Highlight(_fpp, fpp);
            Highlight(_third, !fpp);
            Highlight(_fullscreen, full);
            Highlight(_windowed, !full);
        }

        private void OnDisable()
        {
            if (_paused) SetPaused(false);
        }

        private void SetPaused(bool paused)
        {
            _paused = paused;
            Time.timeScale = paused ? 0f : 1f;
            Cursor.visible = paused;
            Cursor.lockState = paused ? CursorLockMode.None : CursorLockMode.Locked;
            if (_overlay) _overlay.SetActive(paused);
            if (!paused) return;
            _slider.SetValueWithoutNotify(MenuSettings.Sensitivity);
            _value.text = _slider.value.ToString("F2");
            SyncChoices();
            ShowHelp(false);
        }

        private void SetCamera(bool fpp)
        {
            MenuSettings.Fpp = fpp;
            if (!_match || !_match.cameraController) return;
            _match.cameraController.startInFpp = fpp;
            _match.cameraController.SetMode(fpp, true);
        }
    }
}
