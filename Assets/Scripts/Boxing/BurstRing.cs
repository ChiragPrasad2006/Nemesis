using UnityEngine;
using UnityEngine.UI;

namespace Nemesis.Boxing
{
    [RequireComponent(typeof(CanvasRenderer))]
    internal sealed class BurstRing : Graphic
    {
        protected override void OnPopulateMesh(VertexHelper mesh)
        {
            mesh.Clear();
            const int segments = 96;
            for (int i = 0; i <= segments; i++)
            {
                float a = 2 * Mathf.PI * i / segments;
                Vector3 radial = new Vector3(Mathf.Cos(a), Mathf.Sin(a));
                mesh.AddVert(radial, color, Vector2.zero);
                mesh.AddVert(radial * .984f, color, Vector2.zero);
                if (i == 0) continue;
                int n = i * 2;
                mesh.AddTriangle(n - 2, n - 1, n);
                mesh.AddTriangle(n, n - 1, n + 1);
            }
        }
    }
}
