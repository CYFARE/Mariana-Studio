@echo off
rem Run Mariana Studio from this checkout as `mstudio` without installing it.
rem Install the standalone command with: python packages\install.py
setlocal
for %%I in ("%~dp0..") do set "ROOT=%%~fI"
if defined PYTHONPATH (set "PYTHONPATH=%ROOT%;%PYTHONPATH%") else (set "PYTHONPATH=%ROOT%")
where py >nul 2>nul || goto try_python
py -3 -m mariana.mstudio %*
exit /b %errorlevel%
:try_python
where python >nul 2>nul || goto missing
python -m mariana.mstudio %*
exit /b %errorlevel%
:missing
echo mstudio: Python 3.10+ is required. Install Python and retry. 1>&2
exit /b 127
