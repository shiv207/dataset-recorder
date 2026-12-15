@echo off
setlocal
if not defined AXIOM_ISAAC_ROOT set "AXIOM_ISAAC_ROOT=%USERPROFILE%\isaacsim"
if not exist "%AXIOM_ISAAC_ROOT%\python.bat" (
    echo Isaac Sim's python.bat was not found. Set AXIOM_ISAAC_ROOT.
    exit /b 1
)
set PYTHONEXE="%AXIOM_ISAAC_ROOT%\kit\python\python.exe"
rem Kit adds directories for each extension. Keep the inherited Windows DLL path short.
set "PATH=%SystemRoot%\System32;%SystemRoot%;%SystemRoot%\System32\Wbem"
pushd "%~dp0.."
call "%AXIOM_ISAAC_ROOT%\python.bat" -u -m %* --no-ros-env
set "AXIOM_EXIT=%ERRORLEVEL%"
popd
exit /b %AXIOM_EXIT%
