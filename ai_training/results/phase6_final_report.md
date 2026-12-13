# Phase 6 Final Report — Nemesis FPP Boxing Arena & Master Benchmarks

Repository: `Nemesis` | Scene: `Assets/Scenes/Phase6_NemesisArena.unity` (`Phase4_LiveArena.unity` preserved intact)
Python environment: `D:\MLops\.venv\Scripts\python.exe`

---

## 1. Phase 6 Highlights

- **Arena Graphics & Lighting (iGPU-friendly):**
  - Replaced flat overexposed white ring canvas (`ring`) and neon green ropes (`amod`) with procedurally textured matte off-white canvas (`Assets/Textures/Phase6_RingCanvas.png` + center markings), clean tensioned dark-navy ropes (`Phase6_Ropes.mat`), and dark matte apron skirt (`Phase6_Apron.mat`).
  - Added colored corner pads (Blue corner, Red corner, two neutral corners), lightweight stadium steel truss frame, warm overhead ring spotlight with soft shadows, cool-blue rim light on Blue's corner, subtle red rim light on Red's corner, and dark-navy atmospheric fog.
- **Combat Juice (VFX, Procedural Audio, Screen Feedback):**
  - `ImpactVfxController.cs`: yellow/white sparks on clean hits, blue metallic sparks on Red Atom hits, cyan shield flash on guard blocks, amber/red telegraph glow on heavy windups (`A_HKR`/`A_UPP`), and red screen-edge damage flash when Blue takes damage.
  - `BoxingAudioController.cs`: zero-asset procedural `AudioClip` cues (punch whoosh, thud, guard block, counter crack, round bell).
- **Animations & True-FPP Rigged Fighters (`Assets/Animations/Boxers/`, `tools/blender/rebuild_phase6_rigs.py`):**
  - Rebuilt both 22-bone skeletal rigs cleanly in Blender 5.3.1 (`D:\Blender\blender.exe`) with transforms applied in metric Z-up space before weight binding and anatomically gated limb weights (eliminating the earlier Y-up vs Z-up vertex mismatch and chest-arm artifacts).
  - Blue uses `muscular-bodybuilder-boxing-fighter.zip` (`source/model.glb`, keeping his original red boxing gloves to clearly distinguish from Red Atom) split into `BlueBody` + `BlueHead` on the same 22-bone armature; Red uses `AIFighterRealSteel.obj` (`RedAtom_Rigged.fbx`).
  - Extracted all 24 Blender-baked skeletal `.anim` clips (`Idle`, `StepIn`, `StepOut`, `CircleL`, `CircleR`, `BackDash`, `PivotL`, `PivotR`, `CutIn`, `Jab`, `Cross`, `HookL`, `HookR`, `Uppercut`, `BodyShot`, `GuardHi`, `GuardLo`, `SlipL`, `SlipR`, `Duck`, `Feint`, `Windup`, `Hitstun`, `Knockdown`) into `BlueBoxer_Animator.controller` and `RedAtom_Animator.controller`, driven through `AnimatedBoxerVisuals` (`IBoxerVisuals`).
- **True First-Person (FPP) Camera & 3PP Toggle (`BoxerCameraController.cs`):**
  - Default **FPP mode** on Play (`eyeHeight = 1.64m`, `fppForwardOffset = 0.09f`, `fppFov = 78f`, `nearClipPlane = 0.03f`), hiding ONLY `BlueHead` via the `PlayerBody` layer so you see Blue's real muscular shoulders, arms, torso, and red boxing gloves directly in First-Person (zero duplicate floating chest arms).
  - Physical FPP motion: idle bob, slip head roll/offset (`D_SLIP_L`/`D_SLIP_R`), eye-height drop (`D_DUCK`), FOV kicks (`M_DASH`, `A_HKR`, `A_UPP`), damped recoil & camera shake on hits.
  - Press **`V`** anytime to toggle smoothly between **FPP** and **3rd-Person Ring-Side** camera.
- **Compact HUD (`ArenaHud.cs`):**
  - Slimmed bottom panels so ring corners stay unobstructed; `planeDistance = 0.05f` ensures HUD text always renders crisply in front of the boxing gloves.
  - Keybind cheat-sheet minimized by default and toggled via **`H`**.
  - Live camera badge (`CAM: FPP / 3PP [V] Toggle`), FPP ring/corner danger banner (`R_BLUE_ROPE` / `R_BLUE_CORNER`), and flank arrows (`ANG_R_FLANK_L` / `ANG_R_FLANK_R`).

---

## 2. Master Benchmark Table (Measured Phases 1–5 + Phase 6)

All numbers below are pulled directly from the measured reports in `ai_training/results/` (`phase2_report.md`, `phase2_80k_report.md`, `phase3_report.md`, `phase5_report.md`).

| Model / Run | Red Win Rate (stratified bouts) | Adaptive Counter Lift (t20-41 vs t0-10) | Val Top-1 / Top-3 | Test Masked CE | Illegal Stamina-Gated Moves | Mean TCP RTT / Engine Latency | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Rule Teacher | 0.7310 (160 bouts) | n/a | n/a | n/a | 0 | n/a | n/a |
| Mini-Transformer (Phase 1) | 0.7375 (160 bouts) | +0.1852 | 0.5227 / 0.9492 | 1.1699 | 0 | n/a | n/a |
| Gemma 3 1B QLoRA (80k, Phase 2) | 0.6375 (160 bouts) | +0.1284 | 0.5156 / 0.9398 | 1.2074 | 0 | n/a | 5.09 GB |
| Gemma 3 1B QLoRA (Full Epoch, Phase 2) | 0.6750 (160 bouts) | +0.1864 | 0.5215 / 0.9479 | 1.1749 | 0 | n/a | 5.10 GB |
| GGUF Q8_0 (Phase 3, `llama.dll`) | 0.7250 (160 bouts) | +0.1932 | n/a | n/a | 0 | 6.63 ms TCP / 7.16 ms engine | 3.20 GB |
| GGUF Q4_K_M (Phase 3, `llama.dll`) | 0.7125 (160 bouts) | +0.1807 | n/a | n/a | 0 | 6.25 ms TCP / 7.01 ms engine | 2.20 GB |
| Phase 5 Adapted Q4_K_M (post-battle) | 0.6750 (40-bout core regression) / **1.0000** vs exploit (20 bouts, +1.0000 lift) | +0.8890 counter rate vs exploit | n/a | n/a | 0 | 6.64 ms TCP (p95 12.44 ms) | 1.77 GB (update) |

### Phase 6 Live Editor & Project Verification

| Check | Result |
|---|---|
| Unity Console errors / warnings (Edit & Play Mode) | **0 errors / 0 warnings** |
| `check_unity_project.py` (1,065 files) | **0 errors** (1 warning inside third-party `com.coplaydev.unity-mcp`) |
| Play Mode FPP/3PP toggle (`BoxerCameraController`) | Pass (`IsFpp=True -> False -> True`, `fppArmsActive` & culling mask verified) |
| Play Mode estimated FPS (`Phase6_NemesisArena.unity`) | **528.1 FPS** (Editor Play Mode, lightweight lighting) |
| Screenshots | `Assets/Screenshots/phase6_fpp_combat.png`, `Assets/Screenshots/phase6_tpp_arena.png`, `Assets/Screenshots/phase6_windows_live.png` |

---

## 3. Windows iGPU + dGPU Split Setup (Zero WDDM Contention)

To keep Unity smooth while `llama.cpp` holds the GPU for sub-10 ms inference:

1. **Assign Unity Editor / Player to the iGPU:**
   - Open **Windows Settings → System → Display → Graphics**.
   - Add `Unity.exe` (and built `Nemesis.exe`) → click **Options → Power saving (iGPU)**.
2. **Keep `llama.cpp` inference server on the dGPU (`cuda:0`):**
   - Start `ai_training/inference/server.py` normally; `llama.dll` binds to the NVIDIA RTX GPU (`cuda:0`) with ~2.2 GB VRAM for `Q4_K_M`.
3. **Never mix `torch` and `llama.dll` in the same Python process** on Windows WDDM; run `torch` unit tests and `llama.dll` server tests in separate commands.

---

## 4. Teammate Quick-Start Commands

```powershell
# 1. Download GGUF model (if not already present)
D:\MLops\.venv\Scripts\python.exe scripts\download_model.py --out D:\MLops\nemesis_exports

# 2. Start the local TCP inference server (127.0.0.1:5055)
D:\MLops\.venv\Scripts\python.exe ai_training\inference\server.py --model D:\MLops\nemesis_exports\nemesis_gemma3_1b_q4_k_m.gguf --port 5055

# 3. Open Assets/Scenes/Phase6_NemesisArena.unity in Unity and press Play
#    Controls: V = FPP/3PP camera toggle | H = Controls cheat-sheet | F1-F4 = Red style | F9 = Adapt AI | R = Restart
```
