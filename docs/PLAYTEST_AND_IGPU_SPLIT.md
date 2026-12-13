# Nemesis playtest on Windows

## Start a bout

Run launch_nemesis.bat from the repository. The launcher checks localhost port 5055, starts the inference process when needed, waits for a loaded model, and opens the player. Quit the game normally to release the server. A server that was already running stays online.

For a fresh checkout use Unity 6000.6.10f1 with Windows build support. Open the project, wait for imports and choose **Nemesis → Build Standalone Windows**. Keep the entire Builds/Nemesis folder together. Builds are ignored by Git. If regenerating the two rigged FBXs, run **Nemesis → Phase 6 → Build Animation Clips** before building.

The inference host needs the project environment at D:\MLops\.venv\Scripts\python.exe and the llama.cpp runtime including its backend DLLs under D:\llama.cpp or NEMESIS_LLAMA_DIR. Put the trained model at D:\MLops\nemesis_exports\gguf\nemesis_gemma3_1b_q4_k_m.gguf. A Phase 5 export at D:\MLops\nemesis_exports\adapted\nemesis_gemma3_1b_adapted_q4_k_m.gguf takes precedence. The Adapt AI button also needs the Phase 5 training environment and replay data. Wait for adaptation to complete before quitting.

## Graphics preferences

On a dual-GPU Windows machine, open Settings → System → Display → Graphics. Add desktop apps by browsing to each executable. Under Options select Power saving (integrated GPU) for Builds\Nemesis\Nemesis.exe and High performance (RTX) for D:\MLops\.venv\Scripts\python.exe. If Task Manager shows another interpreter backing the virtual environment, set that executable to High performance as well. Restart both processes. Check the GPU Engine column in Task Manager and the CUDA initialization in Logs\nemesis-server.err. These preferences depend on the machine and driver.

## Controls

- Move with WASD. Hold Alt to release facing, Q/E to pivot, G to cut in and Shift+S to dash.
- Aim by moving the mouse. Gold marks your direction. Mint hints show follow-ups. Tap or hold left mouse up for jab or cross, down for body shot or uppercut. Left and right throw hooks. Change angle while charging to feint. Keys 1–4 select left hook, right hook, uppercut and body shot.
- Hold right mouse to guard, aiming down for low guard. Tap on the green shield to parry, then strike. Space plus A/D, Ctrl/C or S slips, ducks or dashes. Attack opposite a heavy windup for a master counter.
- V changes camera, H shows diagnostics, Esc pauses. Use the post-fight scorecard to adapt or rematch.

## Verification

Run launch_nemesis.ps1 -Smoke from PowerShell. It starts a real bout, samples AI reply times and frame throughput, switches cameras, drives a left orbit and hook, writes captures under Assets/Screenshots and exits. See Logs/phase7-player.log. Frame rate includes capture overhead. For manual checks, circle to each rope, release movement, compare guard heights, counter a heavy strike, pause and restart, then play through a decision or KO.

Gemma receives the round/style header and seven observation tokens. Subsequent evaluations append the previous Red and Blue actions plus seven new observations. The engine preserves the header and evicts whole nine-token turns to stay within 380 tokens. Movement below 0.12 m in a decision interval is idle unless an explicit action takes priority.

## Local acceptance run

On the RTX 5060 Ti, both the Windows player and CUDA inference used the same GPU. The 1280 × 720 standalone run with the adapted Q4_K_M export averaged 60.0 FPS and 9.93 ms TCP round trip over 20 sampled decisions. Minimum measured separation was 1.16 m. This short run is a sample, not a latency guarantee. An earlier uncapped run measured 118 FPS and 11.38 ms.

Play Mode checks covered all 48 animation state names, the five movement classifications, timed block and dodge bonuses, master interruption, pause, accelerated round endings, the scorecard and rematch. The three-round check shortened the timer and did not retrain the model. The third-person capture shows a scripted approach and left hook in Play Mode. The menu and first-person captures came from the standalone smoke run.
