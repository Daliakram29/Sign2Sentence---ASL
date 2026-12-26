@echo off
cd /d "%~dp0"
set "MODEL_PATH=recognizer_150_final.pt"
py -c "import websockets" 2>nul || (echo Install WebSocket support with py -m pip install websockets & pause & exit /b 1)
echo Open http://127.0.0.1:8000/ after startup.
py -m uvicorn live_server:app --host 127.0.0.1 --port 8000
pause
