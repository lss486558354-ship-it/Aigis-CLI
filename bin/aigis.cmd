@echo off
setlocal
for %%I in ("%~dp0..") do set "AIGIS_HOME=%%~fI"
set "AIGIS_PYTHON=%AIGIS_HOME%\.venv\Scripts\python.exe"
if not exist "%AIGIS_PYTHON%" set "AIGIS_PYTHON=python"
if defined PYTHONPATH set "PYTHONPATH=%AIGIS_HOME%;%PYTHONPATH%"
if not defined PYTHONPATH set "PYTHONPATH=%AIGIS_HOME%"
"%AIGIS_PYTHON%" -m aigis_cli %*
exit /b %ERRORLEVEL%
