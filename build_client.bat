@echo off
setlocal

set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
set "VSINSTALL="
if exist "%VSWHERE%" (
    for /f "usebackq tokens=*" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do (
        set "VSINSTALL=%%i"
    )
)

if not defined VSINSTALL (
    echo ERROR: Visual Studio Build Tools with C++ workload not found.
    exit /b 1
)

call "%VSINSTALL%\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1

echo Building Rust wgpu renderer and cpal audio library...
cargo build --release --manifest-path "%~dp0Astonia_3_Client\render_rs\Cargo.toml"
if errorlevel 1 exit /b 1

set "CMAKE_EXE=%VSINSTALL%\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
set "NINJA_EXE=%VSINSTALL%\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe"

if not exist "%CMAKE_EXE%" set "CMAKE_EXE=cmake"

cd /d "%~dp0Astonia_3_Client\moac"

if exist "%NINJA_EXE%" (
    "%CMAKE_EXE%" -S . -B build -G Ninja -DCMAKE_MAKE_PROGRAM="%NINJA_EXE%" -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_FLAGS_DEBUG="/MDd /Z7 /Ob0 /Od /RTC1" -DCMAKE_C_FLAGS_RELEASE="/MD /O2 /Ob2 /DNDEBUG"
) else (
    "%CMAKE_EXE%" -S . -B build -A x64
)
if errorlevel 1 exit /b 1

"%CMAKE_EXE%" --build build --config Release
if errorlevel 1 exit /b 1

echo.
echo Build complete: %CD%\moac.exe
endlocal
