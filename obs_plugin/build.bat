@echo off
setlocal

echo === Building obs-music-remover (Windows x64) ===

where cl >nul 2>&1
if errorlevel 1 (
    echo [ERROR] MSVC compiler ^(cl.exe^) tidak ditemukan di PATH.
    echo Jalankan script ini dari "x64 Native Tools Command Prompt for VS 2022"
    echo atau install Visual Studio Build Tools ^(Desktop development with C++^).
    echo.
    echo Alternatif tanpa install Visual Studio:
    echo Push ke GitHub dan jalankan workflow "Build OBS Music Remover Plugin" di tab Actions!
    exit /b 1
)

if "%OBS_SDK_DIR%"=="" (
    echo [ERROR] Environment variable OBS_SDK_DIR belum diset.
    echo Download OBS Studio prebuilt Windows SDK ^(obs-studio-windows-x64-sdk^)
    echo lalu jalankan:
    echo   set OBS_SDK_DIR=C:\path\to\obs-sdk
    echo   build.bat
    exit /b 1
)

cmake -S . -B build -G "Visual Studio 17 2022" -A x64 -DCMAKE_PREFIX_PATH="%OBS_SDK_DIR%" -DMR_ENABLE_DIRECTML=ON
if errorlevel 1 exit /b 1

cmake --build build --config Release
if errorlevel 1 exit /b 1

echo.
echo [SUCCESS] Plugin selesai di-build!
echo Copy isi folder berikut ke: %%ProgramData%%\obs-studio\plugins\obs-music-remover\
echo   %CD%\build\dist\obs-music-remover\
endlocal
