@echo off
REM JK LIVE BOT - one check. Schedule hourly at minute 2 in Windows Task Scheduler.
cd /d %~dp0
call venv\Scripts\activate
python main.py --once >> jk_bot_log.txt 2>&1
