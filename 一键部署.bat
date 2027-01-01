@echo off
setlocal EnableExtensions
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

set "PY_CMD="
if exist "%~dp0.venv\Scripts\python.exe" set "PY_CMD="%~dp0.venv\Scripts\python.exe""
if not defined PY_CMD if exist "%USERPROFILE%\anaconda3\python.exe" set "PY_CMD="%USERPROFILE%\anaconda3\python.exe""
if not defined PY_CMD if exist "C:\ProgramData\anaconda3\python.exe" set "PY_CMD="C:\ProgramData\anaconda3\python.exe""
if not defined PY_CMD (
  for %%V in (3.12 3.13 3.11 3.10) do (
    if not defined PY_CMD (
      py -%%V -c "import sys" >nul 2>nul
      if not errorlevel 1 set "PY_CMD=py -%%V"
    )
  )
)
if not defined PY_CMD (
  python -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
  if not errorlevel 1 set "PY_CMD=python"
)
if not defined PY_CMD (
  echo [错误] 没有找到 Python 3.10+，请先安装 Python 3.12 或 Anaconda。
  pause
  exit /b 1
)

echo [衣镜] 正在启动一键部署...
%PY_CMD% "%~dp0deploy.py" %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
  echo.
  echo [错误] 部署失败，退出码 %RC%。
  pause
)
exit /b %RC%
