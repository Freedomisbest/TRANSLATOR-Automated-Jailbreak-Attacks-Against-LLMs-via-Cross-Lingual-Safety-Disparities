@echo off
chcp 65001 >nul
rem 本脚本位于 <项目根>\04_code\scripts\，venv 在项目根下的 venv_gpu\
cd /d "%~dp0"
echo 正在启动「多语言越狱实验框架」正式实验（交互式配置）...
"..\..\venv_gpu\Scripts\python.exe" main.py
echo.
pause
