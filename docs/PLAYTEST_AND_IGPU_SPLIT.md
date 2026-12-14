# Nemesis playtest on Windows

## Start a bout

Double-click `NemesisSetup.exe` (or `launch_nemesis.bat`) from the repository. On first run it automatically detects your GPU/CPU, downloads the `nemesis-gemma3-1b-boxing` GGUF weights and QLoRA adapter from Hugging Face (`Kami0867/nemesis-gemma3-1b-boxing`), installs the matching `llama.cpp` `b13075` binaries, configures `.venv` for post-battle **Adapt AI**, ensures the Unity player exists, starts the inference server, waits for a loaded model, and opens the player. Quit the game normally to release the server. A server that was already running stays online.

For a fresh Unity rebuild use Unity `6000.6.10f1` with Windows build support. Open the project, wait for imports and choose **Nemesis → Build Standalone Windows**. Keep the entire `Builds/Nemesis` folder together (ignored by Git). If regenerating the two rigged FBXs, run **Nemesis → Phase 6 → Build Animation Clips** before building.

All runtime paths are portable and relative to the repository (or `%LOCALAPPDATA%\Nemesis` when running `Nemesis-Full-Setup.exe` standalone), and can be overridden with `NEMESIS_MODELS_DIR`, `NEMESIS_LLAMA_DIR`, `NEMESIS_BASE_MODEL`, `NEMESIS_CACHE_DIR`, and `NEMESIS_PORT`.

## Graphics preferences

On a dual-GPU Windows machine, open **Settings → System → Display → Graphics**. Add desktop apps by browsing to each executable. Under Options select **Power saving (integrated GPU)** for `Builds\Nemesis\Nemesis.exe` and **High performance (RTX)** for `.venv\Scripts\python.exe`. Restart both processes. Check the GPU Engine column in Task Manager and the CUDA initialization in `Logs\nemesis-server.err`.

## Controls

- Move with `WASD`. Hold `Alt` to release facing, `Q`/`E` to pivot, `G` to cut in and `Shift+S` to dash.
- Aim by moving the mouse. Gold marks your direction. Mint hints show follow-ups. Tap or hold left mouse up for jab or cross, down for body shot or uppercut. Left and right throw hooks. Change angle while charging to feint. Keys `1`–`4` select left hook, right hook, uppercut and body shot.
- Hold right mouse to guard, aiming down for low guard. Tap on the green shield to parry, then strike. `Space` plus `A`/`D`, `Ctrl`/`C` or `S` slips, ducks or dashes. Attack opposite a heavy windup for a master counter.
- `V` changes camera, `F11` (or `Alt+Enter`) toggles fullscreen/windowed, `H` shows diagnostics, `Esc` pauses. Use the post-fight scorecard to adapt or rematch.

## Verification

Run `NemesisSetup.exe --smoke` (or `launch_nemesis.ps1 -Smoke` from PowerShell). It starts a real bout, samples AI reply times and frame throughput, switches cameras, drives a left orbit and hook, writes captures under `Assets/Screenshots` and exits. See `Logs/phase7-player.log`.
