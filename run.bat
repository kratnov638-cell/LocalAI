@echo off
setlocal
cd /d "%~dp0"
where go >nul 2>nul
if not errorlevel 1 (
  if not exist build mkdir build
  rem The Go inference runtime is mandatory; rebuild when the Go toolchain is available.
  go build -o build\localai-engine.exe .\cmd\localai-engine || goto :go_error
) else (
  if not exist build\localai-engine.exe goto :go_error
)
if not exist .venv\Scripts\python.exe (
  py -3 -m venv .venv || goto :error
)
.venv\Scripts\python.exe -c "import PySide6.QtWidgets; import PIL.Image" >nul 2>nul
if errorlevel 1 (
  .venv\Scripts\python.exe -m pip install -r requirements.txt || goto :error
)
if not exist .venv\Scripts\pythonw.exe goto :error
rem Start the GUI detached so this launcher console closes immediately.
rem Runtime diagnostics are in the in-app Console / Logs tab and logs\localai.log.
start "" .venv\Scripts\pythonw.exe main.py
exit /b 0
:go_error
echo LocalAI Go inference engine failed to build. Install Go and inspect the build output above.
pause
exit /b 1
:error
echo LocalAI failed to start. See logs\localai.log if available.
pause
exit /b 1
