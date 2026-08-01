@echo off
set VS=C:\Program Files\Microsoft Visual Studio\18\Professional
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul
set PATH=%VS%\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin;%VS%\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;%PATH%
cd /d C:\Users\efasiy\projects\simd-vector-engine
cmake -S cpp -B cpp\build -G Ninja -DCMAKE_BUILD_TYPE=Release
if errorlevel 1 exit /b 1
cmake --build cpp\build
exit /b %errorlevel%
