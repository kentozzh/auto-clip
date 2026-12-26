@echo off
setlocal
pushd "%~dp0..\.." || exit /b 1
if exist ".cache\cuda-whisper\bin\cublas64_12.dll" set "PATH=%CD%\.cache\cuda-whisper\bin;%PATH%"
".venv\Scripts\python.exe" -m auto_clip %*
set "auto_clip_status=%ERRORLEVEL%"
popd
exit /b %auto_clip_status%
