using UnityEngine;
using UnityEngine.UI;
using static Nemesis.Boxing.ArenaUI;

namespace Nemesis.Boxing
{
    /// <summary>Draw all three gauges in local coordinates with the origin on the fighter's side.</summary>
    [RequireComponent(typeof(CanvasRenderer))]
    public sealed class FighterMeters : MaskableGraphic
    {
        public bool mirrored;
        private float _hp = 1, _ghost = 1, _stamina = 1, _guard = 1;
        private float _ghostStart, _age;
        private bool _gated;
        private Color _warning;

        public Color Warning => _warning;

        public void Present(float hp, float stamina, float guard, bool gated, bool snap)
        {
            hp = Mathf.Clamp01(hp / 100);
            stamina = Mathf.Clamp01(stamina / 100);
            guard = Mathf.Clamp01(guard / 100);
            bool warn = gated || guard < .3f;
            if (!snap && !warn && !_gated && _ghost == hp && _stamina == stamina && _guard == guard) return;

            if (snap || hp > _hp) _ghost = hp;
            else if (hp < _hp)
            {
                _age = 0;
                _ghostStart = _ghost;
            }
            else if (_ghost > hp)
            {
                _age += Time.deltaTime;
                _ghost = Mathf.SmoothStep(_ghostStart, hp, _age / .4f);
            }

            _hp = hp;
            _stamina = stamina;
            _guard = guard;
            _gated = gated;
            _warning = Color.Lerp(new Color32(255, 68, 53, 255), Color.white, .3f + .3f * Mathf.Sin(Time.time * 13));
            SetVerticesDirty();
        }

        protected override void OnPopulateMesh(VertexHelper mesh)
        {
            mesh.Clear();
            Color health = _hp < .25f ? new Color32(255, 82, 25, 255) : color;
            Strip(mesh, 0, 30, 1, Slate, 12);
            Strip(mesh, 2, 26, _ghost, new Color32(255, 227, 167, 255), 12, 2);
            Strip(mesh, 2, 26, _hp, health, 12, 2);
            Strip(mesh, 41, 14, 1, Slate, 7);
            Strip(mesh, 41, 14, _stamina, _gated ? _warning : Amber, 7);
            Strip(mesh, 69, 10, 1, Slate, 5);
            Strip(mesh, 69, 10, _guard, _guard < .3f ? _warning : new Color32(45, 212, 191, 255), 5);
            if (_guard < .3f)
            {
                // Broken slashes also signal danger without relying on hue.
                for (int i = 1; i < 4; ++i)
                    Strip(mesh, 69, 10, .006f, Navy, 6, i * 14);
            }
        }

        private void Strip(VertexHelper mesh, float top, float height, float value, Color tint, float skew, float inset = 0)
        {
            if (value <= 0) return;
            Rect rect = rectTransform.rect;
            float direction = mirrored ? -1 : 1;
            float start = (mirrored ? rect.xMax : rect.xMin) + direction * inset;
            float end = start + direction * (rect.width - skew - 2 * inset) * value;
            float y = rect.yMax - top;
            int i = mesh.currentVertCount;
            mesh.AddVert(new Vector3(start, y - height), tint, Vector2.zero);
            mesh.AddVert(new Vector3(start + direction * skew, y), tint, Vector2.zero);
            mesh.AddVert(new Vector3(end + direction * skew, y), tint, Vector2.zero);
            mesh.AddVert(new Vector3(end, y - height), tint, Vector2.zero);
            mesh.AddTriangle(i, i + 1, i + 2);
            mesh.AddTriangle(i, i + 2, i + 3);
        }
    }
}
