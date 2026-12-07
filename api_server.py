# ============================================================
# api_server.py - the Sign2Sentence web service
#
#   py -m pip install -r requirements_api.txt
#   py -m uvicorn api_server:app --port 8000
#   then open  http://localhost:8000
#
# One process serves BOTH the web page (folder "web") and the API:
#   GET  /health     -> is the model loaded, which signs it knows
#   POST /translate  -> upload a video (form field "file") -> signs + sentence
#   POST /speak      -> {"text": "..."} -> mp3 of the spoken sentence
# Settings (environment variables): MODEL_PATH (default recognizer_v2.pt), MAX_MB (default 50),
#   USE_ELEVENLABS=1 to use the ElevenLabs voice from keys.txt (default: free gTTS voice)
# ============================================================
import asyncio
import os
import tempfile
import threading

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

import pipeline
import sentence_and_voice as sv

MODEL_PATH = os.environ.get("MODEL_PATH", "recognizer_v2.pt")
MAX_BYTES = int(os.environ.get("MAX_MB", "50")) * 1024 * 1024
USE_ELEVENLABS = os.environ.get("USE_ELEVENLABS", "0") == "1"   # the free voice (gTTS) is the default for a public demo

app = FastAPI(title="Sign2Sentence")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

_model = {}
_lock = threading.Lock()
_one_at_a_time = asyncio.Semaphore(1)        # a small server translates one video at a time


def get_model():
    with _lock:
        if not _model:
            if not os.path.exists(MODEL_PATH):
                raise HTTPException(503, f"Model file '{MODEL_PATH}' not found on the server.")
            import live_demo as ld
            net, bundle = ld.load_model(MODEL_PATH)
            _model.update(net=net, bundle=bundle)
        return _model["net"], _model["bundle"]


@app.get("/health")
def health():
    try:
        _, bundle = get_model()
    except HTTPException as e:
        return {"status": "no_model", "detail": e.detail, "signs": []}
    return {"status": "ok", "model": os.path.basename(MODEL_PATH), "signs": sorted(bundle["labels"])}


@app.post("/translate")
async def translate(file: UploadFile = File(...)):
    data = await file.read()
    if not data:
        raise HTTPException(400, "The uploaded file is empty.")
    if len(data) > MAX_BYTES:
        raise HTTPException(413, f"The video is larger than {MAX_BYTES // (1024 * 1024)} MB.")
    net, bundle = await run_in_threadpool(get_model)
    suffix = os.path.splitext(file.filename or "")[1] or ".webm"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(data)
        path = tmp.name
    try:
        async with _one_at_a_time:
            return await run_in_threadpool(pipeline.translate_video, path, net, bundle)
    except ValueError as e:                                   # unreadable or too long
        raise HTTPException(422, str(e))
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


class SpeakIn(BaseModel):
    text: str


@app.post("/speak")
async def speak_text(body: SpeakIn):
    """Turn a sentence into speech (mp3). Used by the web page for the voice and for the captioned video."""
    text = " ".join(body.text.split())[:240]
    if not text:
        raise HTTPException(400, "No text to speak.")
    path = await run_in_threadpool(sv.speak, text, "audio", USE_ELEVENLABS)
    if not path:
        raise HTTPException(503, "No voice is available on the server (install gTTS).")
    return FileResponse(path, media_type="audio/mpeg")


# the web page itself (must be added last, so it does not hide the API routes)
if os.path.isdir("web"):
    app.mount("/", StaticFiles(directory="web", html=True), name="web")