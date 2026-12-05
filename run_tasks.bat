@echo off
REM ======================================================================================================
REM  TASK RUNNER (07.11). Runs tasks\*.bat in name order. A task marks itself finished by creating
REM  tasks\<name>.done when its work is really complete (after a power cut unfinished tasks run again).
REM  The folder is re-scanned after every task, so NEW task files can be added while the runner works.
REM  Never edit this file or a task file that is running; add a new task file instead.
REM ======================================================================================================
chcp 65001 > nul
cd /d D:\avitoTech\competition
if not exist tasks mkdir tasks
set TRIED=#
:loop
set NEXT=
for /f "delims=" %%T in ('dir /b /on tasks\*.bat 2^>nul') do (
  if not defined NEXT if not exist tasks\%%~nT.done (
    echo %TRIED% | findstr /c:"#%%~nT#" > nul || set NEXT=%%~nT
  )
)
if not defined NEXT goto :end
set TRIED=%TRIED%%NEXT%#
echo [%date% %time%] task %NEXT%: start
call "%~dp0tasks\%NEXT%.bat"
echo [%date% %time%] task %NEXT%: end
goto loop
:end
echo [%date% %time%] no more tasks
