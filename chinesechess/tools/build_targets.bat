@echo off
rem Build selected targets of the main (China chess) CMake build.
rem Usage: chinesechess\tools\build_targets.bat test_bc test_ppomcts
rem Why this file exists: calling "cmake --build" directly from a plain shell
rem fails with C1083 ("iostream": No such file or directory) because the MSVC
rem INCLUDE/LIB environment is only set up by vcvars64.bat. build_main.bat does
rem call vcvars64.bat, but it always builds EVERY target; this one takes targets.
setlocal
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
if %ERRORLEVEL% NEQ 0 (echo vcvars64.bat failed & exit /b 1)
cd /d e:\home\code\chess
set TARGETS=
:loop
if "%~1"=="" goto run
set TARGETS=%TARGETS% --target %~1
shift
goto loop
:run
C:\Qt\Tools\CMake_64\bin\cmake.exe --build chinesechess/build/Desktop_Qt_6_9_2_MSVC2022_64bit-Release%TARGETS% 2>&1
echo Build exit code: %ERRORLEVEL%
exit /b %ERRORLEVEL%
