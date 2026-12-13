// Lightweight iGPU-friendly combat impact VFX: spark bursts on clean hits,
// blue metallic sparks on Red Atom hits, cyan shield flash on guard blocks,
// and an amber/red telegraph glow on heavy windups (A_HKR / A_UPP).
using UnityEngine;

namespace Nemesis.Boxing
{
    public class ImpactVfxController : MonoBehaviour
    {
        public Color cleanHitColor = new Color(1f, 0.92f, 0.55f);
        public Color redMetalColor = new Color(0.45f, 0.78f, 1f);
        public Color guardFlashColor = new Color(0.25f, 0.95f, 1f);
        public Color telegraphColor = new Color(1f, 0.32f, 0.18f);

        private ParticleSystem _hitBurst;
        private ParticleSystem _guardBurst;
        private Light _telegraphLight;
        private float _telegraphTimer;
        private float _damageFlash;
        private Material _particleMat;

        public float DamageFlash { get { return _damageFlash; } }

        private void Awake()
        {
            BuildResources();
        }

        private void BuildResources()
        {
            if (_particleMat == null)
            {
                Shader shader = Shader.Find("Sprites/Default");
                if (shader == null) shader = Shader.Find("Particles/Standard Unlit");
                if (shader == null) shader = Shader.Find("Legacy Shaders/Particles/Additive");
                _particleMat = new Material(shader) { name = "Phase6_ParticleMat" };
                _particleMat.color = Color.white;
                var glow = new Texture2D(32, 32, TextureFormat.RGBA32, false);
                for (int y = 0; y < 32; y++)
                for (int x = 0; x < 32; x++)
                {
                    float radius = new Vector2(x - 15.5f, y - 15.5f).magnitude / 15.5f;
                    glow.SetPixel(x, y, new Color(1, 1, 1, 1 - Mathf.SmoothStep(0, 1, radius)));
                }
                glow.Apply(false, true);
                _particleMat.mainTexture = glow;
            }

            if (_hitBurst == null) _hitBurst = CreateBurst("HitSparks", 16, 0.22f, 0.06f, 4.2f);
            if (_guardBurst == null) _guardBurst = CreateBurst("GuardFlash", 12, 0.18f, 0.11f, 2.2f);

            if (_telegraphLight == null)
            {
                var lightGo = new GameObject("TelegraphGlow", typeof(Light));
                lightGo.transform.SetParent(transform, false);
                _telegraphLight = lightGo.GetComponent<Light>();
                _telegraphLight.type = LightType.Point;
                _telegraphLight.color = telegraphColor;
                _telegraphLight.range = 2.6f;
                _telegraphLight.intensity = 0f;
                _telegraphLight.shadows = LightShadows.None;
            }
        }

        private ParticleSystem CreateBurst(string goName, int maxParticles, float lifetime, float size, float speed)
        {
            var go = new GameObject(goName);
            go.transform.SetParent(transform, false);
            var ps = go.AddComponent<ParticleSystem>();
            var main = ps.main;
            main.playOnAwake = false;
            main.loop = false;
            main.startLifetime = lifetime;
            main.startSpeed = new ParticleSystem.MinMaxCurve(speed * 0.45f, speed);
            main.startSize = new ParticleSystem.MinMaxCurve(size * 0.6f, size * 1.25f);
            main.gravityModifier = 0.6f;
            main.simulationSpace = ParticleSystemSimulationSpace.World;
            main.maxParticles = maxParticles * 4;

            var emission = ps.emission;
            emission.enabled = false;

            var shape = ps.shape;
            shape.enabled = true;
            shape.shapeType = ParticleSystemShapeType.Sphere;
            shape.radius = 0.08f;

            var sizeOverLife = ps.sizeOverLifetime;
            sizeOverLife.enabled = true;
            var curve = new AnimationCurve(
                new Keyframe(0f, 1f),
                new Keyframe(1f, 0f));
            sizeOverLife.size = new ParticleSystem.MinMaxCurve(1f, curve);

            var renderer = ps.GetComponent<ParticleSystemRenderer>();
            renderer.sharedMaterial = _particleMat;
            renderer.maxParticleSize = .018f;
            renderer.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
            renderer.receiveShadows = false;
            return ps;
        }

        private void OnDestroy()
        {
            if (_particleMat == null) return;
            Destroy(_particleMat.mainTexture);
            Destroy(_particleMat);
        }

        private void Update()
        {
            if (_damageFlash > 0f)
            {
                _damageFlash = Mathf.MoveTowards(_damageFlash, 0f, Time.deltaTime * 2.8f);
            }
            if (_telegraphTimer > 0f)
            {
                _telegraphTimer = Mathf.MoveTowards(_telegraphTimer, 0f, Time.deltaTime);
                if (_telegraphLight != null)
                {
                    float pulse = 0.65f + 0.35f * Mathf.Sin(Time.time * 28f);
                    _telegraphLight.intensity = 3.2f * pulse * Mathf.Clamp01(_telegraphTimer / 0.25f);
                }
            }
            else if (_telegraphLight != null && _telegraphLight.intensity > 0f)
            {
                _telegraphLight.intensity = 0f;
            }
        }

        public void SpawnHitSparks(Vector3 worldPos, bool targetIsRed, bool heavy)
        {
            if (_hitBurst == null) BuildResources();
            _hitBurst.transform.position = worldPos;
            var main = _hitBurst.main;
            main.startColor = targetIsRed ? redMetalColor : cleanHitColor;
            main.startSpeed = heavy ? new ParticleSystem.MinMaxCurve(2.4f, 5.8f) : new ParticleSystem.MinMaxCurve(1.6f, 3.8f);
            _hitBurst.Emit(heavy ? 18 : 11);
        }

        public void SpawnGuardFlash(Vector3 worldPos)
        {
            if (_guardBurst == null) BuildResources();
            _guardBurst.transform.position = worldPos;
            var main = _guardBurst.main;
            main.startColor = guardFlashColor;
            _guardBurst.Emit(10);
        }

        public void ShowTelegraph(Vector3 worldPos, float duration)
        {
            if (_telegraphLight == null) BuildResources();
            _telegraphLight.transform.position = worldPos;
            _telegraphTimer = Mathf.Max(_telegraphTimer, duration);
        }

        public void TriggerDamageFlash(float strength)
        {
            _damageFlash = Mathf.Clamp01(Mathf.Max(_damageFlash, strength));
        }

        public void ResetVfx()
        {
            _damageFlash = 0f;
            _telegraphTimer = 0f;
            if (_telegraphLight != null) _telegraphLight.intensity = 0f;
        }
    }
}
