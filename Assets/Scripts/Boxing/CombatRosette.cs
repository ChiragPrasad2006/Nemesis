using UnityEngine;
using UnityEngine.UI;

namespace Nemesis.Boxing
{
    // Four tapered points leave the opponent visible through the centre.
    [RequireComponent(typeof(CanvasRenderer))]
    public sealed class CombatRosette : MaskableGraphic
    {
        static readonly Vector2[] Directions = {Vector2.up, Vector2.left, Vector2.right, Vector2.down};
        static readonly string[] Zones = {"UP", "LEFT", "RIGHT", "DOWN"};
        string active, previous;
        bool shield;
        float charge;

        public void Present(PlayerInputHandler input, string action)
        {
            bool flash = input.PerfectWindow || input.PerfectBlockFlash || input.PerfectDodgeFlash;
            if (active == input.ActiveZone && previous == action && shield == flash && charge == input.Charge01) return;
            active = input.ActiveZone;
            previous = action;
            shield = flash;
            charge = input.Charge01;
            SetVerticesDirty();
        }

        bool Suggest(string zone) => previous switch
        {
            "A_JAB" => zone == "UP" || zone == "DOWN",
            "A_CRS" or "A_BDY" or "D_SLIP_L" => zone == "LEFT",
            "D_DUCK" => zone == "DOWN",
            "A_UPP" => zone == "RIGHT",
            "D_SLIP_R" => zone == "UP",
            _ => false
        };

        protected override void OnPopulateMesh(VertexHelper mesh)
        {
            mesh.Clear();
            for (int i = 0; i < 4; i++)
            {
                Vector2 d = Directions[i], side = new Vector2(-d.y, d.x);
                bool selected = active == Zones[i];
                Color tint = selected ? new Color(1f, 0.73f, 0.26f, 0.96f) : new Color(0.96f, 0.98f, 1, 0.64f);
                Point(mesh, d, side, 23, 77, 14, new Color(0.02f, 0.04f, 0.08f, 0.65f));
                Point(mesh, d, side, 28, selected ? 73 + charge * 12 : 64, 10, tint);
                if (Suggest(Zones[i])) Point(mesh, d, side, 83, 96, 6, new Color(0.3f, 1, 0.86f));
            }
            if (!shield) return;
            Vector2[] rim = {new(0,18),new(17,12),new(14,-7),new(0,-21),new(-14,-7),new(-17,12)};
            for (int i = 0; i < rim.Length; i++)
                Triangle(mesh, Vector2.zero, rim[i], rim[(i+1)%rim.Length], new Color(0.1f,1f,0.44f,0.96f));
        }

        static void Point(VertexHelper mesh, Vector2 axis, Vector2 side, float start, float end, float w, Color tint)
        {
            Vector2 mid = axis * Mathf.Lerp(start, end, 0.31f);
            Triangle(mesh, axis * start, mid + side * w, axis * end, tint);
            Triangle(mesh, axis * start, axis * end, mid - side * w, tint);
        }

        static void Triangle(VertexHelper mesh, Vector2 a, Vector2 b, Vector2 c, Color tint)
        {
            int index = mesh.currentVertCount;
            mesh.AddVert(a, tint, Vector2.zero);
            mesh.AddVert(b, tint, Vector2.zero);
            mesh.AddVert(c, tint, Vector2.zero);
            mesh.AddTriangle(index, index + 1, index + 2);
        }
    }
}
