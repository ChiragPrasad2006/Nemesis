@echo off
setlocal
if exist "%~dp0NemesisSetup.exe" (
    "%~dp0NemesisSetup.exe" %*
    exit /b %ERRORLEVEL%
)
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0launch_nemesis.ps1" %*
if errorlevel 1 pause
