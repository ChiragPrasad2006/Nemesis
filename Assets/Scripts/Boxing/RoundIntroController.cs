using UnityEngine;
using UnityEngine.UI;

namespace Nemesis.Boxing
{
    // MatchManager advances this timeline only while the match is unpaused.
    public sealed class RoundIntroController : MonoBehaviour
    {
        private const float CalloutDuration = 1.05f;
        public bool Showing => group != null && group.gameObject.activeSelf;
        private const float TitleDuration = .85f, BeatDuration = .45f, FightDuration = .55f;
        private static readonly Vector2 Center = Vector2.one * .5f;
        private CanvasGroup group;
        private Text title;
        private Image band, underline;
        private BurstRing ring;
        private BoxingAudioController sound;
        private BoxerCameraController view;
        private int beat;
        private float elapsed;
        private float Duration => beat == 0 ? TitleDuration : beat < 4 ? BeatDuration :
            beat == 4 ? FightDuration : CalloutDuration;

        private void Build()
        {
            var root = new GameObject("Round announcements", typeof(Canvas), typeof(CanvasScaler), typeof(CanvasGroup));
            root.transform.SetParent(transform, false);
            var canvas = root.GetComponent<Canvas>();
            canvas.renderMode = RenderMode.ScreenSpaceOverlay;
            canvas.sortingOrder = 300;
            var scaler = root.GetComponent<CanvasScaler>();
            scaler.uiScaleMode = CanvasScaler.ScaleMode.ScaleWithScreenSize;
            scaler.referenceResolution = new Vector2(1600, 900);
            scaler.matchWidthOrHeight = .5f;
            group = root.GetComponent<CanvasGroup>();
            group.blocksRaycasts = false;
            band = ArenaUI.Block(root.transform, "Band", ArenaUI.Navy, 0, 0, 5000, 184, Center);
            ring = ArenaUI.Rect(root.transform, "Impact", 0, 0, 1, 1, Center).gameObject.AddComponent<BurstRing>();
            underline = ArenaUI.Block(root.transform, "Underline", ArenaUI.Amber, 0, -76, 480, 6, Center);
            title = ArenaUI.Label(root.transform, "Callout", "", 118, Color.white, 0, 4, 1100, 300, anchor: Center);
            title.fontStyle = FontStyle.BoldAndItalic;
            var shadow = title.gameObject.AddComponent<Shadow>();
            shadow.effectDistance = new Vector2(4, -6);
            shadow.effectColor = new Color(0, 0, 0, .85f);
        }

        public void Begin(int round, BoxingAudioController audioController, BoxerCameraController cameraController)
        {
            if (group == null) Build();
            sound = audioController;
            view = cameraController;
            beat = 0;
            elapsed = 0;
            title.text = round == 3 ? "FINAL ROUND" : "ROUND " + round;
            group.gameObject.SetActive(true);
            Draw();
        }

        public void ShowResult(bool knockout)
        {
            beat = 5;
            elapsed = 0;
            title.text = knockout ? "K.O.!" : "TIME UP!";
            group.gameObject.SetActive(true);
            Draw();
        }

        public bool Advance(float dt)
        {
            elapsed += dt;
            while (elapsed >= Duration)
            {
                elapsed -= Duration;
                if (beat >= 4)
                {
                    group.gameObject.SetActive(false);
                    return true;
                }
                beat++;
                if (beat == 4)
                {
                    title.text = "FIGHT!";
                    if (sound != null) sound.PlayBell();
                    if (view != null) view.FightKick();
                }
                else
                {
                    title.text = (4 - beat).ToString();
                    if (sound != null) sound.PlayCount(4 - beat);
                }
            }
            Draw();
            return false;
        }

        private void Draw()
        {
            float t = elapsed / Duration;
            float ease = Mathf.Pow(1f - Mathf.Clamp01(t * 2.7f), 3f);
            bool fight = beat == 4;
            bool count = beat >= 1 && beat <= 3;
            group.alpha = 1f - Mathf.SmoothStep(0, 1, (t - .72f) / .28f);
            band.color = new Color(.043f, .059f, .098f, (count ? .2f : .58f) + .32f * ease);
            underline.enabled = !count;
            underline.rectTransform.localScale = new Vector3(Mathf.SmoothStep(0, 1, t * 2.5f), 1, 1);
            title.fontSize = count ? 174 : fight ? 148 : 112;
            title.color = fight ? Color.Lerp(ArenaUI.Amber, new Color32(238, 45, 58, 255), t) : Color.white;
            float scale = fight ? (t < .28f ? Mathf.SmoothStep(.6f, 1.25f, t / .28f)
                : Mathf.SmoothStep(1.25f, 1f, (t - .28f) * 3f)) : 1f + (count ? .6f : 1f) * ease;
            title.rectTransform.localScale = Vector3.one * scale;
            ring.enabled = fight;
            if (!fight) return;
            ring.rectTransform.localScale = Vector3.one * Mathf.Lerp(64, 470, 1f - (1f - t) * (1f - t));
            ring.color = new Color(1f, .7f, .22f, .95f * (1f - t));
        }
    }
}
