@echo off
rem Finish Phase 2B in one detached chain:
rem   1. resume the full-epoch trainer from the newest checkpoint
rem   2. re-encode the mixed UTF-16/UTF-8 training log
rem   3. full re-evaluation of the finished best/ adapter (val + test + 160 bouts)
rem   4. the Phase 2 test suite
setlocal

cd /d C:\Users\Kmai1\Documents\GitHub\Nemesis || exit /b 1
set PY=D:\MLops\.venv\Scripts\python.exe
set LOG=ai_training\results\phase2_full_eval.log

echo === trainer start %DATE% %TIME% === >> %LOG%
%PY% -u -m ai_training.gemma3_qlora.train_gemma3 --full-epoch --resume ai_training/checkpoints/gemma3_qlora/last/step_004000 --lr 1.2e-4 --warmup-ratio 0.03 --micro-batch-size 2 --grad-accum 16 --eval-every 1000 --eval-samples 2000 >> ai_training\results\phase2_full_train.log 2>&1
echo trainer exit=%ERRORLEVEL% at %DATE% %TIME% >> %LOG%
if not exist ai_training\checkpoints\gemma3_qlora\best\adapter_model.safetensors goto :eof

echo === fixing the training log encoding === >> %LOG%
%PY% -m ai_training.tools.fix_train_log >> %LOG% 2>&1

echo === full re-evaluation %DATE% %TIME% === >> %LOG%
%PY% -u -m ai_training.eval_gemma3 --batch-size 8 --offline-cache ai_training/results/phase2_full_offline_cache.json >> %LOG% 2>&1
echo eval exit=%ERRORLEVEL% >> %LOG%

echo === tests === >> %LOG%
%PY% -m pytest ai_training/tests -q >> %LOG% 2>&1
echo pytest exit=%ERRORLEVEL% >> %LOG%
echo === done %DATE% %TIME% === >> %LOG%
