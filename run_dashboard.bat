@echo off
title NewsGuard Multimodal Fact-Checking System
cls
echo ======================================================================
echo             NEWSGUARD MULTIMODAL FACT-CHECKING SYSTEM
echo ======================================================================
echo  Starting local application server on http://localhost:7860 ...
echo.

if exist "C:\Users\hp\AppData\Local\Programs\Python\Python312\python.exe" (
    "C:\Users\hp\AppData\Local\Programs\Python\Python312\python.exe" -m ng.app %*
) else (
    py -3.12 -m ng.app %* 2>nul || python -m ng.app %*
)

if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [ERROR] Failed to start application. Please verify your Python installation.
)
pause
