@echo off
rem Starts the live demo (loads the 450 MB model, about 20 s), then open http://127.0.0.1:7860
cd /d "%~dp0\..\.."
"C:\Users\manas\AppData\Local\Python\pythoncore-3.14-64\python.exe" demo\live\server.py
pause
