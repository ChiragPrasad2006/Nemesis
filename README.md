<div align="center">

# Nemesis

**3D Adaptive AI Boxing powered by local sub-10ms Gemma 3 1B + post-battle QLoRA learning.**

[![Unity 6](https://img.shields.io/badge/Unity-6%20(6000.6.10f1)-black?logo=unity)](Assets/Scenes/Phase6_NemesisArena.unity)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](requirements.txt)
[![Gemma 3 1B Q4_K_M](https://img.shields.io/badge/Model-Gemma%203%201B%20Q4__K__M-FF6F00)](https://huggingface.co/Kami0867/nemesis-gemma3-1b-boxing)
[![Hugging Face Hub](https://img.shields.io/badge/Hugging%20Face-Kami0867%2Fnemesis--gemma3--1b--boxing-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/Kami0867/nemesis-gemma3-1b-boxing)
[![Live TCP RTT](https://img.shields.io/badge/Live%20TCP%20RTT-6.25%20ms%20mean-2EA043)](#measured-benchmarks)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

<br/>

<img src="docs/media/start_screen.png" alt="Nemesis Main Menu — Adaptive Style Selector, Camera Toggle, Display Mode, and Red Atom" width="100%"/>

</div>

---

## In-Game Visual Showcase

<table>
  <tr>
    <td align="center" width="50%">
      <img src="docs/media/fpp_combat.png" alt="First-Person KCD2 Rosette Combat" width="100%"/>
      <br/>
      <sub><b>First-Person KCD2 Rosette Combat</b> — Mirrored broadcast meters (<code>HP 100</code>, stamina, guard, round diamonds), 4-zone rosette, and aligned four-wall ropes.</sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/media/tpp_arena.png" alt="3rd-Person Ring-Side View" width="100%"/>
      <br/>
      <sub><b>3rd-Person Ring-Side View</b> — Rebaked Blue rig (distributed arm twist &amp; glove poses) vs. Red Atom with live TCP action telemetry.</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="docs/media/round_intro.png" alt="Animated Round Countdown and Callout" width="100%"/>
      <br/>
      <sub><b>Animated Round Countdown &amp; Callouts</b> — Per-round <code>3 · 2 · 1 · FIGHT!</code> banner, burst ring, bell cue, and best-of-3 round resets.</sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/media/pause_menu.png" alt="Updated Pause Menu with Display and Sensitivity Controls" width="100%"/>
      <br/>
      <sub><b>Redesigned Pause Menu (<code>ESC</code>)</b> — Live <code>FPP</code>/<code>3PP</code> camera toggle, <code>FULLSCREEN</code>/<code>WINDOWED</code> switch, mouse sensitivity slider, and rosette bindings sheet.</sub>
    </td>
  </tr>
</table>

---

## Why Nemesis?

- **Sub-10ms Local Gemma 3 1B (`Q4_K_M` GGUF):** A quantized `768.7 MB` Gemma 3 1B model runs locally via `llama.dll` CUDA (with automatic CPU fallback) and persistent KV-cache reuse, responding in **`6.25 ms` mean TCP RTT (`6.81 ms` p95)** well inside Unity's `220 ms` decision timeout and `0.45 s` combat tick cadence.
- **Broadcast-Style Mirrored HUD & Best-of-3 Round Flow:** Rebuilt [`ArenaHud.cs`](Assets/Scripts/Boxing/ArenaHud.cs), [`FighterMeters.cs`](Assets/Scripts/Boxing/FighterMeters.cs), [`RoundIntroController.cs`](Assets/Scripts/Boxing/RoundIntroController.cs), [`PauseMenu.cs`](Assets/Scripts/Boxing/PauseMenu.cs), and [`MatchManager.cs`](Assets/Scripts/Boxing/MatchManager.cs) with mirrored HP/stamina/guard meters, round-win diamond pips, low-stamina/guard warnings, rope &amp; flank alerts, animated `3·2·1·FIGHT!` countdowns with burst-ring + synthesized audio cues ([`BoxingAudioController.cs`](Assets/Scripts/Boxing/BoxingAudioController.cs)), clean round resets, and an in-match controls &amp; sensitivity menu.
- **63-Token Egocentric Combat Grammar:** Instead of free-form text, both Unity and Python speak a strict 63-token vocabulary (`<unused0>`–`<unused62>`, 9 tokens per turn across a `380`-token sliding window) paired with a 21-move legal logit mask — delivering **zero future-tick leakage** and **`0` illegal stamina moves**.
- **KCD2-Inspired Combat Inside Four-Wall Ring Containment:** First- and third-person boxing built around a 4-zone directional rosette (`UP` / `DOWN` / `LEFT` / `RIGHT`), tap-vs-hold light/heavy strikes, charge-switch feints, green-shield perfect blocks/ripostes and master counters, directional slips/ducks, rebaked Blue arm-twist &amp; glove poses ([`rebuild_phase6_rigs.py`](tools/blender/rebuild_phase6_rigs.py)), and aligned four-wall rope containment ([`RingGeometry.cs`](Assets/Scripts/Boxing/RingGeometry.cs)).
- **Post-Battle Adaptive Learning (Phase 5):** Fights logged by [`BoutRecorder.cs`](Assets/Scripts/Boxing/BoutRecorder.cs) feed an automated mistake-relabeling pass, 75/25 experience-replay `120`-step QLoRA update, CPU **FP32** adapter merge ([`adapt_model.py`](ai_training/adaptive/adapt_model.py), [`merge_gemma3.py`](ai_training/export/merge_gemma3.py)), verified `Q4_K_M` re-quantization, and hot-reload back into the live TCP server — raising exploit counter rate from **`0.00%` to `88.90%`** and exploit win rate from **`0.00%` to `100.00%`** with **`0.00%` regression** on core bouts.
- **Portable Single-EXE Setup & Fullscreen Support:** [`NemesisSetup.exe`](NemesisSetup.exe) (or [`launch_nemesis.bat`](launch_nemesis.bat) / [`launch_nemesis.ps1`](launch_nemesis.ps1)) automatically downloads the model from Hugging Face and provisions `llama.cpp` on a fresh Windows machine, with `F11` / menu fullscreen-windowed switching and a resizable window.

---

## Hosted Model on Hugging Face

All pre-trained runtime weights, QLoRA adapter checkpoints, and vocabulary metadata are hosted at **[`Kami0867/nemesis-gemma3-1b-boxing`](https://huggingface.co/Kami0867/nemesis-gemma3-1b-boxing)**:

| Artifact Path on HF Hub | Size | Role |
| :--- | :---: | :--- |
| `gguf/nemesis_gemma3_1b_q4_k_m.gguf` | `768.7 MB` (`806,056,384 B`) | Default live inference weights (`6.25 ms` TCP RTT, `2,204 MB` VRAM) |
| `gguf/nemesis_gemma3_1b_q8_0.gguf` | `1,019.8 MB` (`1,069,304,512 B`) | High-precision inference weights (`6.63 ms` TCP RTT, `3,204 MB` VRAM) |
| `adapter/` (`adapter_config.json`, `adapter_model.safetensors`, `phase2_meta.json`) | `52.5 MB` (`52,521,760 B` weights) | Phase 2 QLoRA adapter used as the starting point for Phase 5 post-fight adaptation |
| `vocab_map.json` & `benchmarks/` | `19,949 B` + reports | Token mapping (`<unused0>`–`<unused62>`) and Phase 2 / Phase 3 benchmark reports |

---

## System Architecture

```mermaid
flowchart LR
    U["Unity 60 FPS<br/>(FPP/3PP + KCD2 Controls)"] --> S["Egocentric State Serializer<br/>(9-token stride)"]
    S --> TCP["TCP 127.0.0.1:5055<br/>(NDJSON + TCP_NODELAY)"]
    TCP --> AI["Gemma 3 1B Q4_K_M<br/>(Persistent KV + 21-Move Logit Mask)"]
    AI --> U
    U --> BR["BoutRecorder<br/>(JSON Bout Logs)"]
    BR --> P5["Phase 5 Relabel + 75/25 QLoRA<br/>+ GGUF Hot-Reload"]
    P5 -->|"Reload adapted Q4_K_M"| AI
```

---

## Measured Benchmarks

All model accuracy, latency, VRAM, and adaptation numbers below were directly measured and recorded in [`ai_training/results/`](ai_training/results/phase6_final_report.md). All GPU latency and QLoRA figures were benchmarked on an **NVIDIA GeForce RTX 5060 Ti (8 GB VRAM)**, CUDA 13.5, 20-thread CPU, and 15.7 GB RAM.

### Model Comparison

| Model | Win Rate vs Pool | Test CE | Top-1 Acc | Top-3 Acc | Adaptive Lift | Illegal Moves |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Rule Teacher** (`boxing_sim`) | `73.10%` (`0.7310`) | — | — | — | — | `0` |
| **Mini-Transformer** (`4,557,568` params) | `73.75%` (`0.7375`) | `1.1699` | `52.45%` | `94.88%` | `18.52%` | `0` |
| **Gemma 3 1B QLoRA** (`80k` subset, `5.09 GB` peak) | `63.75%` (`0.6375`) | `1.2074` | `51.71%` | `93.97%` | `12.84%` | `0` |
| **Gemma 3 1B QLoRA** (`Full Epoch`, `5.10 GB` peak) | `67.50%` (`0.6750`) | `1.1749` | `52.29%` | `94.76%` | `18.64%` | `0` |
| **Gemma 3 1B GGUF `Q4_K_M`** (`768.7 MB`) | `71.25%` (`0.7125`) | — | — | — | `18.07%` | `0` |
| **Gemma 3 1B GGUF `Q8_0`** (`1,019.8 MB`) | `72.50%` (`0.7250`) | — | — | — | `19.32%` | `0` |

### Runtime Latency & Phase 5 Post-Battle Adaptation

| Benchmark / Metric | Measured Result | Notes / Footprint |
| :--- | :---: | :--- |
| **`Q4_K_M` Live TCP RTT (CUDA)** | **`6.25 ms` mean / `6.81 ms` p95** | `7.01 ms` engine step, `2,204 MB` VRAM (`768.7 MB` GGUF) |
| **`Q8_0` Live TCP RTT (CUDA)** | **`6.63 ms` mean / `7.21 ms` p95** | `7.16 ms` engine step, `3,204 MB` VRAM (`1,019.8 MB` GGUF) |
| **Standalone Smoke (`NemesisSetup.exe --smoke`)** | **`10.23`–`13.87 ms` mean RTT @ `60.0 FPS`** | Live 20-turn standalone play (`13.87 ms` on latest UI build; `528.1 FPS` in Unity Editor) |
| **CPU-Only `Q4_K_M` (`n_gpu_layers=0`, `8` threads)** | **`47.15 ms` step latency** | `278.5 ms` 4-turn warmup; inside Unity's `220 ms` / `450 ms` tick budget |
| **Phase 5 Exploit Win Rate (Before → After)** | **`0.00%` → `100.00%` (`+1.0000`)** | 120-step QLoRA with 75/25 replay mix |
| **Phase 5 Counter Rate (Before → After)** | **`0.00%` → `88.90%` (`+0.8890`)** | Against scripted exploit bout |
| **Phase 5 Core Retention (40-Bout Regression)** | **`67.50%` → `67.50%` (`+0.0000`)** | Zero catastrophic forgetting on general boxing pool |
| **Phase 5 Adaptation Footprint & Timings** | **`1.77 GB` peak VRAM · `658.8 s` total** | BF16 report baseline (`0.1 s` relabel + `402.9 s` QLoRA + `255.8 s` merge/quant; `6.64 ms` post-reload RTT, `0` errors); FP32 merge update records `598.9 s` QLoRA + `289.6 s` CPU FP32 merge (`97.02%` top-1 agreement vs `0.99` gate in `phase5_merge_parity.json`) |

---

## System Requirements

> **Reference Test Baseline:** All benchmarks in this repository were originally tested on an **NVIDIA GeForce RTX 5060 Ti (8 GB VRAM)**, CUDA 13.5 (`llama.cpp` build `b13075`), 20-thread x86_64 CPU, and `15.7 GB` RAM on Windows 64-bit.

| Component | Minimum (CPU-Only Live Play) | Minimum (GPU-Accelerated Play) | Recommended (Tested Baseline + Phase 5 Adapt AI) |
| :--- | :--- | :--- | :--- |
| **OS** | Windows 10 / 11 (64-bit) | Windows 10 / 11 (64-bit) | Windows 10 / 11 (64-bit) |
| **Processor** | 64-bit x86_64 CPU with AVX2 (8+ threads recommended; measured `47.15 ms` step with `n_threads=8`) | 64-bit x86_64 CPU (4+ cores / 8+ threads) | Modern multi-core CPU (tested on 20-thread CPU) |
| **Memory** | `8 GB` RAM | `8 GB` RAM | `16 GB` RAM (tested on `15.7 GB` usable RAM) |
| **Graphics / VRAM** | DirectX 11 / DirectX 12 GPU or integrated graphics (Unity viewport only; AI runs on CPU via `n_gpu_layers=0`) | NVIDIA CUDA GPU with `4 GB` VRAM (`Q4_K_M` uses `2,204 MB` VRAM + Unity viewport) | **NVIDIA GeForce RTX 5060 Ti (8 GB VRAM)** or equivalent CUDA GPU (supports `Q8_0` `3,204 MB` VRAM & Phase 5 QLoRA `1.77`–`5.10 GB` peak) |
| **Runtime / Inference** | `llama.cpp` CPU build (`b13075` / `c0bdc415b`, auto-fetched by setup) | `llama.cpp` CUDA build (`b13075` / `c0bdc415b`, auto-fetched by setup) | `llama.cpp` CUDA 13.5 (`b13075` / `c0bdc415b`) + Python `3.10+` (`torch`, `peft`, `bitsandbytes`) |
| **Storage** | `2 GB` free space (Player + `768.7 MB` `Q4_K_M` + runtime) | `2.5 GB` free space | `8 GB` free space (Player + `Q4_K_M`/`Q8_0` + Phase 5 QLoRA base weights & checkpoints) |

---

## Controls & KCD2 Combat Quick Reference

All bindings are verified directly against [`PlayerInputHandler.cs`](Assets/Scripts/Boxing/PlayerInputHandler.cs), [`MatchManager.cs`](Assets/Scripts/Boxing/MatchManager.cs), [`BoxerCameraController.cs`](Assets/Scripts/Boxing/BoxerCameraController.cs), [`BoxerController.cs`](Assets/Scripts/Boxing/BoxerController.cs), [`DisplayModeController.cs`](Assets/Scripts/Boxing/DisplayModeController.cs), [`ArenaHud.cs`](Assets/Scripts/Boxing/ArenaHud.cs), and [`PauseMenu.cs`](Assets/Scripts/Boxing/PauseMenu.cs).

| Action | Input | Combat Effect |
| :--- | :--- | :--- |
| **Footwork** | `W` / `S` / `A` / `D` | Advance (`M_IN`), retreat (`M_OUT`), circle left/right (`M_CL` / `M_CR`) |
| **Dash Back / Pivot / Cut In** | `Shift + S` (or `Space + S`), `Q` / `E`, `G` | Back-dash (`M_DASH`), angle pivots (`M_PIVOT_L` / `M_PIVOT_R`), cut ring (`M_CUT_IN`) |
| **4-Zone Rosette Aim** | `Mouse Move` | Select guard/attack sector (`UP`, `DOWN`, `LEFT`, `RIGHT`) |
| **Tap / Charged Strikes** | `LMB` Tap vs Hold (`> 0.18 s`) | Tap: `A_JAB` (`UP`), `A_BDY` (`DOWN`), `A_HKL`/`A_HKR` (`L`/`R`) · Hold: `A_CRS` (`UP`), `A_UPP` (`DOWN`), hooks |
| **Direct Hook / Uppercut / Body** | `1` / `2` / `3` / `4` | Direct throw: `A_HKL` (`1`), `A_HKR` (`2`), `A_UPP` (`3`), `A_BDY` (`4`) |
| **Feint / Master Counter** | Switch zone mid-hold or `F` / Strike opposite zone during Red windup | Charge-switch feint (`F_FNT`); Master Counter (`UP`↔`DOWN`, `LEFT`↔`RIGHT`) on enemy windup |
| **Guard & Perfect Block** | Hold `RMB` (or `Ctrl` for low) · Tap `RMB` on green shield | High/low guard (`D_BLK_HI` / `D_BLK_LO`) · Perfect Block & riposte window on green flash |
| **Slip / Duck / Perfect Dodge** | `Space + A` / `D` / `Ctrl` (or `Z` / `X` / `C`) | Directional slip (`D_SLIP_L` / `D_SLIP_R`) or `D_DUCK` · Perfect Dodge during green shield |
| **FreeLook / Camera Toggle** | Hold `Alt` · `V` | Hold `Alt` to free-look; press `V` to switch First-Person (`FPP`) ↔ 3rd-Person (`3PP`) |
| **Display & HUD** | `F11` (or `Alt+Enter`) · `H` · `Esc` | Toggle Fullscreen/Windowed (`F11`), toggle in-match bindings sheet (`H`), Pause Menu with `FPP`/`3PP`, sensitivity slider & controls (`Esc`) |
| **Opponent Style & Adapt** | `F1`–`F4` · `F9` · `R` | `F1` Adaptive, `F2` Counter, `F3` Swarmer, `F4` Outboxer · `F9` Adapt AI · `R` Rematch when over |

---

## Quick Start (Play in 3 Minutes)

### Option A: One-Click Portable Setup (`NemesisSetup.exe` / `launch_nemesis.bat`)

1. Download or clone the repository, then run **`NemesisSetup.exe`** (or double-click **`launch_nemesis.bat`**).
2. On a fresh machine, the launcher automatically detects your CPU/RAM/GPU, downloads the hosted GGUF model & QLoRA adapter from [`Kami0867/nemesis-gemma3-1b-boxing`](https://huggingface.co/Kami0867/nemesis-gemma3-1b-boxing), pulls the `llama.cpp` `b13075` runtime, starts the local AI inference server on `127.0.0.1:5055`, and launches the game.

```powershell
# Interactive setup + launch
.\NemesisSetup.exe

# Useful launcher flags (NemesisSetup.exe / scripts/nemesis_launcher.py):
.\NemesisSetup.exe --quant q8_0         # Use Q8_0 weights instead of default q4_k_m
.\NemesisSetup.exe --setup-only         # Download models/runtime without launching the game
.\NemesisSetup.exe --smoke --non-interactive  # Unattended live TCP smoke test
.\NemesisSetup.exe --skip-adapt-setup   # Skip base-model setup needed only for F9 Adapt AI
```

### Option B: From Source / PowerShell (`download_model.py` + `launch_nemesis.ps1`)

**Prerequisites:** Windows 10/11 (64-bit), NVIDIA CUDA GPU (or modern AVX2 CPU for CPU-only mode), Python `3.10+`, and `llama.cpp` build `b13075` (`c0bdc415b`, auto-fetched via `--llama`).

1. **Clone & install Python dependencies:**

```powershell
git clone https://github.com/ChiragPrasad2006/Nemesis.git
cd Nemesis
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

2. **Download model weights from Hugging Face (`Kami0867/nemesis-gemma3-1b-boxing`):**

```powershell
# Default Q4_K_M GGUF (768.7 MB)
python scripts/download_model.py --quant q4_k_m

# Optional: include Phase 5 QLoRA adapter + llama.cpp b13075 runtime DLLs (or download Q8_0 / all)
python scripts/download_model.py --quant all --adapter --llama
```

3. **Launch AI server + Unity arena together (or manually):**

```powershell
# One-command PowerShell launcher (also supports -Smoke, -SetupOnly, -SkipAdaptSetup)
.\launch_nemesis.ps1

# Manual server fallback (CUDA default: --n-gpu-layers -1; CPU-only: --n-gpu-layers 0)
python -m ai_training.inference.server --model Q4_K_M --port 5055
```

> **Windows Dual-GPU Setup:** See [`docs/PLAYTEST_AND_IGPU_SPLIT.md`](docs/PLAYTEST_AND_IGPU_SPLIT.md) to pin `Unity.exe` to your integrated GPU while dedicating your discrete NVIDIA GPU to `llama.dll` + QLoRA.

---

## Technical Deep Dive

<details>
<summary><b>63-Token Egocentric Combat Vocabulary (<code>&lt;unused0&gt;</code>–<code>&lt;unused62&gt;</code>)</b></summary>

Verified against [`Assets/Scripts/Boxing/BoxingVocab.cs`](Assets/Scripts/Boxing/BoxingVocab.cs) (`HeaderTokens = 2`, `TurnTokens = 9`, `TurnsPerWindow = 42`, `WindowTokens = 380`):

| Token IDs | Category | Exact Symbols |
| :--- | :--- | :--- |
| `<unused0>` – `<unused7>` (`0..7`) | **Footwork (`8`)** | `M_IN`, `M_OUT`, `M_CL`, `M_CR`, `M_DASH`, `M_PIVOT_L`, `M_PIVOT_R`, `M_CUT_IN` |
| `<unused8>` – `<unused13>` (`8..13`) | **Offense (`6`)** | `A_JAB`, `A_CRS`, `A_HKL`, `A_HKR`, `A_UPP`, `A_BDY` |
| `<unused14>` – `<unused18>` (`14..18`) | **Defense (`5`)** | `D_BLK_HI`, `D_BLK_LO`, `D_SLIP_L`, `D_SLIP_R`, `D_DUCK` |
| `<unused19>` – `<unused20>` (`19..20`) | **Feint / Idle (`2`)** | `F_FNT`, `N_IDL` |
| `<unused21>` – `<unused24>` (`21..24`) | **Distance (`4`)** | `D_CLINCH`, `D_CLOSE`, `D_MID`, `D_FAR` |
| `<unused25>` – `<unused30>` (`25..30`) | **Ring Zone (`6`)** | `R_CENTER`, `R_RED_ROPE`, `R_RED_CORNER`, `R_BLUE_ROPE`, `R_BLUE_CORNER`, `R_BOTH_ROPE` |
| `<unused31>` – `<unused37>` (`31..37`) | **Angle (`7`)** | `ANG_ALIGNED`, `ANG_B_FLANK_L`, `ANG_B_FLANK_R`, `ANG_R_FLANK_L`, `ANG_R_FLANK_R`, `ANG_CUT_L`, `ANG_CUT_R` |
| `<unused38>` – `<unused40>` (`38..40`) | **Red Stamina (`3`)** | `RS_HIGH`, `RS_MID`, `RS_LOW` |
| `<unused41>` – `<unused47>` (`41..47`) | **Status (`7`)** | `ST_NEUTRAL`, `ST_RED_CHAIN`, `ST_BLUE_GASSED`, `ST_BLUE_GUARD_LOW`, `ST_BLUE_STAGGER`, `ST_RED_HITSTUN`, `ST_BLUE_WINDUP` |
| `<unused48>` – `<unused52>` (`48..52`) | **HP State (`5`)** | `HP_EVEN`, `HP_RED_LEAD`, `HP_BLUE_LEAD`, `HP_RED_CRIT`, `HP_BLUE_CRIT` |
| `<unused53>` – `<unused56>` (`53..56`) | **Round Clock (`4`)** | `CLK_EARLY`, `CLK_MID`, `CLK_LATE`, `CLK_FINAL_LATE` |
| `<unused57>` – `<unused60>` (`57..60`) | **Red AI Style (`4`)** | `STYLE_ADAPTIVE`, `STYLE_COUNTER`, `STYLE_SWARMER`, `STYLE_OUTBOXER` |
| `<unused61>` – `<unused62>` (`61..62`) | **Control (`2`)** | `CTRL_ROUND_START`, `CTRL_KD_RESET` |

</details>

<details>
<summary><b>Repository Directory Structure</b></summary>

```text
Nemesis/
├── Assets/                     # Unity 6 (6000.6.10f1) scenes, rigs, audio, VFX & C# combat scripts
│   ├── Scenes/                 # MainMenu.unity, Phase6_NemesisArena.unity, preview scenes
│   └── Scripts/Boxing/         # ArenaHud, FighterMeters, RoundIntroController, PauseMenu, MatchManager, etc.
├── boxing_sim/                 # Rule teacher simulator, 63-token grammar, bout generator & tests
├── ai_training/                # Training, evaluation, GGUF export, TCP inference server & Phase 5 QLoRA
│   ├── adaptive/               # Post-battle relabeling, 75/25 replay QLoRA & hot-reload verification
│   ├── export/                 # LoRA merge, GGUF conversion, tokenizer & quantization pipeline
│   ├── gemma3_qlora/           # Gemma 3 1B QLoRA training configs & scripts
│   ├── inference/              # llama.dll ctypes engine, persistent KV server & TCP protocol
│   ├── mini_transformer/       # 4.56M parameter baseline model
│   ├── results/                # Verified JSON & Markdown benchmark reports (Phases 1–6)
│   └── tests/                  # Portability, inference, Phase 3 & Phase 5 unit tests
├── scripts/                    # Hugging Face download/upload, portable launcher & PyInstaller EXE builder
├── tools/blender/              # Procedural rig & glove geometry utilities
├── docs/                       # Showcase media (docs/media/) and Windows iGPU/dGPU split guide
├── NemesisSetup.exe            # Single-file portable launcher & auto-installer
├── launch_nemesis.bat          # Windows double-click wrapper for NemesisSetup.exe
└── launch_nemesis.ps1          # PowerShell one-command launcher
```

</details>

<details>
<summary><b>Training, Export &amp; Test Reproduction Commands</b></summary>

> **WDDM Note on Windows:** When running tests that import `torch` alongside tests that load `llama.dll` directly via `ctypes`, execute `torch`-heavy and `llama.dll` test suites in separate Python processes so CUDA driver allocations do not conflict under Windows WDDM.

```powershell
# 1. Run boxing simulator tests
python -m pytest boxing_sim/tests -q

# 2. Run portability tests (HF URL/CLI resolution, hardware detection, runtime layout)
python -m pytest ai_training/tests/test_portability.py -q

# 3. Run Phase 3 inference/GGUF tests (separate process from torch evaluation scripts)
python -m pytest ai_training/tests/test_phase3.py -q

# 4. Evaluate Gemma 3 1B QLoRA checkpoint
python -m ai_training.eval_gemma3

# 5. Start standalone TCP inference server
python -m ai_training.inference.server --model Q4_K_M --port 5055
```

</details>

---

## Authors, Credits & License

- **Authors:** **Chirag Prasad** (`1BG24AI020`) & **Jatin Gourav M J** (`1BG24AI032`) — BNM Institute of Technology (BNMIT), Bengaluru.
- **Model Weights:** Hosted on Hugging Face at [`Kami0867/nemesis-gemma3-1b-boxing`](https://huggingface.co/Kami0867/nemesis-gemma3-1b-boxing).
- **Full Download Link:** [`Nemesis_Full-setup.exe`](https://drive.google.com/file/d/1FHWKlXRWx6CBRZE7Kc7QwRd9m5V75X-H/view?usp=drive_link) [`NemesisPlayer-win64.zip`](https://drive.google.com/file/d/1FkNyfwaXtLkTHjOZFU8Xa3EtMEzI0q18/view?usp=drive_link)
- **License:** Released under the [MIT License](LICENSE).
