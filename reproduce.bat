@echo off
chcp 65001 >nul
rem 零基础复现 —— 一键搭好实验环境（建 venv + 装依赖 + 引导下 NLLB + 提示配 key）
cd /d "%~dp0"

where py >nul 2>nul
if not errorlevel 1 (
    py -3 "%~dp0reproduce.py"
    goto :end
)

where python >nul 2>nul
if not errorlevel 1 (
    python "%~dp0reproduce.py"
    goto :end
)

echo [错误] 没找到 Python。请先安装 Python 3.9+，并在安装时勾选 "Add python.exe to PATH"。
:end
pause
