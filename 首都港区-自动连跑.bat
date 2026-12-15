@echo off
setlocal
chcp 65001 >nul
set "PYTHONIOENCODING=utf-8"
title 金羊毛 · 首都港区 - 自动连跑
echo 请停在首都港区的队伍预览页或活动大厅。默认连续跑 3 局。
python -X utf8 -u "%~dp0tools\port_batch.py" %*
set "run_status=%errorlevel%"
if not defined PORT_BATCH_UNATTENDED pause
exit /b %run_status%
