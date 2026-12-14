// Procedural boxing audio cues (zero external copyright assets).
// Synthesizes punch whoosh, clean thud, guard block, counter crack, and round bell.
using UnityEngine;

namespace Nemesis.Boxing
{
    public class BoxingAudioController : MonoBehaviour
    {
        [Range(0f, 1f)] public float masterVolume = 0.65f;

        private AudioSource _source;
        private AudioClip _whoosh;
        private AudioClip _thud;
        private AudioClip _block;
        private AudioClip _counter;
        private AudioClip _bell;
        private AudioClip _chime;

        private void Awake()
        {
            _source = GetComponent<AudioSource>();
            if (_source == null) _source = gameObject.AddComponent<AudioSource>();
            _source.playOnAwake = false;
            _source.spatialBlend = 0f;
            GenerateClips();
        }

        private void GenerateClips()
        {
            const int sr = 22050;
            _whoosh = BuildWhoosh(sr, 0.16f);
            _thud = BuildThud(sr, 0.18f, 130f, 46f);
            _block = BuildBlock(sr, 0.12f);
            _counter = BuildCounter(sr, 0.24f);
            _bell = BuildBell(sr, 1.4f);
            float[] samples = new float[sr / 5];
            for (int i = 0; i < samples.Length; i++)
            {
                float t = (float)i / sr;
                float phase = 2f * Mathf.PI * 660f * t;
                samples[i] = (Mathf.Sin(phase) + .28f * Mathf.Sin(2f * phase))
                    * Mathf.Min(1f, 500f * t) * Mathf.Exp(-31f * t);
            }
            _chime = AudioClip.Create("Countdown", samples.Length, 1, sr, false);
            _chime.SetData(samples, 0);
        }

        public void PlayCount(int number)
        {
            _source.pitch = 1f + (3 - number) * .125f;
            _source.PlayOneShot(_chime, masterVolume * .55f);
        }

        private static AudioClip BuildWhoosh(int sr, float dur)
        {
            int n = Mathf.CeilToInt(sr * dur);
            float[] data = new float[n];
            var rng = new System.Random(101);
            float lp = 0f;
            for (int i = 0; i < n; i++)
            {
                float t = (float)i / n;
                float env = Mathf.Sin(t * Mathf.PI);
                float white = (float)(rng.NextDouble() * 2.0 - 1.0);
                lp = Mathf.Lerp(lp, white, 0.12f + 0.28f * t);
                data[i] = lp * env * 0.35f;
            }
            var clip = AudioClip.Create("Nemesis_Whoosh", n, 1, sr, false);
            clip.SetData(data, 0);
            return clip;
        }

        private static AudioClip BuildThud(int sr, float dur, float f0, float f1)
        {
            int n = Mathf.CeilToInt(sr * dur);
            float[] data = new float[n];
            var rng = new System.Random(202);
            float phase = 0f;
            for (int i = 0; i < n; i++)
            {
                float t = (float)i / n;
                float freq = Mathf.Lerp(f0, f1, Mathf.Pow(t, 0.45f));
                phase += 2f * Mathf.PI * freq / sr;
                float body = Mathf.Sin(phase) * Mathf.Exp(-t * 14f);
                float snap = (float)(rng.NextDouble() * 2.0 - 1.0) * Mathf.Exp(-t * 48f) * 0.45f;
                data[i] = Mathf.Clamp((body + snap) * 0.85f, -1f, 1f);
            }
            var clip = AudioClip.Create("Nemesis_Thud", n, 1, sr, false);
            clip.SetData(data, 0);
            return clip;
        }

        private static AudioClip BuildBlock(int sr, float dur)
        {
            int n = Mathf.CeilToInt(sr * dur);
            float[] data = new float[n];
            float phase = 0f;
            for (int i = 0; i < n; i++)
            {
                float t = (float)i / n;
                float freq = Mathf.Lerp(260f, 120f, t);
                phase += 2f * Mathf.PI * freq / sr;
                float env = Mathf.Exp(-t * 28f);
                data[i] = Mathf.Sin(phase) * env * 0.55f;
            }
            var clip = AudioClip.Create("Nemesis_Block", n, 1, sr, false);
            clip.SetData(data, 0);
            return clip;
        }

        private static AudioClip BuildCounter(int sr, float dur)
        {
            int n = Mathf.CeilToInt(sr * dur);
            float[] data = new float[n];
            var rng = new System.Random(303);
            float phase1 = 0f;
            float phase2 = 0f;
            for (int i = 0; i < n; i++)
            {
                float t = (float)i / n;
                float f1 = Mathf.Lerp(210f, 52f, Mathf.Pow(t, 0.4f));
                phase1 += 2f * Mathf.PI * f1 / sr;
                phase2 += 2f * Mathf.PI * 1480f / sr;
                float low = Mathf.Sin(phase1) * Mathf.Exp(-t * 11f);
                float crack = Mathf.Sin(phase2) * Mathf.Exp(-t * 42f) * 0.35f;
                float noise = (float)(rng.NextDouble() * 2.0 - 1.0) * Mathf.Exp(-t * 55f) * 0.65f;
                data[i] = Mathf.Clamp((low + crack + noise) * 0.9f, -1f, 1f);
            }
            var clip = AudioClip.Create("Nemesis_Counter", n, 1, sr, false);
            clip.SetData(data, 0);
            return clip;
        }

        private static AudioClip BuildBell(int sr, float dur)
        {
            int n = Mathf.CeilToInt(sr * dur);
            float[] data = new float[n];
            float[] freqs = { 784f, 1568f, 2093f, 2793f };
            float[] amps = { 0.55f, 0.25f, 0.14f, 0.08f };
            float[] decays = { 3.2f, 4.6f, 6.5f, 8.2f };
            for (int i = 0; i < n; i++)
            {
                float t = (float)i / sr;
                float sum = 0f;
                for (int k = 0; k < freqs.Length; k++)
                {
                    sum += Mathf.Sin(2f * Mathf.PI * freqs[k] * t) * amps[k] * Mathf.Exp(-t * decays[k]);
                }
                data[i] = Mathf.Clamp(sum, -1f, 1f);
            }
            var clip = AudioClip.Create("Nemesis_Bell", n, 1, sr, false);
            clip.SetData(data, 0);
            return clip;
        }

        public void PlayWhoosh()
        {
            if (_source != null && _whoosh != null)
            {
                _source.pitch = Random.Range(0.92f, 1.08f);
                _source.PlayOneShot(_whoosh, masterVolume * 0.55f);
            }
        }

        public void PlayHit(bool heavy)
        {
            if (_source == null) return;
            AudioClip clip = heavy ? _counter : _thud;
            if (clip != null)
            {
                _source.pitch = Random.Range(0.94f, 1.06f);
                _source.PlayOneShot(clip, masterVolume * (heavy ? 0.95f : 0.78f));
            }
        }

        public void PlayBlock()
        {
            if (_source != null && _block != null)
            {
                _source.pitch = Random.Range(0.93f, 1.07f);
                _source.PlayOneShot(_block, masterVolume * 0.68f);
            }
        }

        public void PlayBell()
        {
            if (_source != null && _bell != null)
            {
                _source.pitch = 1f;
                _source.PlayOneShot(_bell, masterVolume * 0.72f);
            }
        }
    }
}
