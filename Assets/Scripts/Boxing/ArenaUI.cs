using UnityEngine;
using UnityEngine.UI;

namespace Nemesis.Boxing
{
    /// <summary>Shared palette and fixed-size Canvas elements in reference pixels.</summary>
    internal static class ArenaUI
    {
        public static readonly Color Navy = new Color32(11, 15, 25, 255);
        public static readonly Color Slate = new Color32(26, 34, 51, 255);
        public static readonly Color Amber = new Color32(245, 166, 35, 255);
        public static readonly Color Muted = new Color32(181, 195, 215, 255);
        private static Font _font;

        public static RectTransform Rect(Transform parent, string name, float x, float y, float w, float h,
            Vector2? anchor = null)
        {
            var rect = (RectTransform)new GameObject(name, typeof(RectTransform)).transform;
            rect.SetParent(parent, false);
            rect.anchorMin = rect.anchorMax = rect.pivot = anchor ?? Vector2.up;
            rect.anchoredPosition = new Vector2(x, y);
            rect.sizeDelta = new Vector2(w, h);
            return rect;
        }

        public static Image Block(Transform parent, string name, Color color, float x, float y, float w, float h,
            Vector2? anchor = null)
        {
            var image = Rect(parent, name, x, y, w, h, anchor).gameObject.AddComponent<Image>();
            image.color = color;
            image.raycastTarget = false;
            return image;
        }

        public static Text Label(Transform parent, string name, string text, int size, Color color,
            float x, float y, float w, float h, TextAnchor align = TextAnchor.MiddleCenter, Vector2? anchor = null)
        {
            var label = Rect(parent, name, x, y, w, h, anchor).gameObject.AddComponent<Text>();
            if (!_font) _font = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
            label.font = _font;
            label.fontStyle = FontStyle.Bold;
            label.fontSize = size;
            label.alignment = align;
            label.color = color;
            label.text = text;
            label.raycastTarget = false;
            return label;
        }
    }
}
