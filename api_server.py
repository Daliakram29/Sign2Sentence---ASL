import asyncio
import json
import os
import tempfile
import threading
from datetime import datetime, timezone

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

import pipeline
import sentence_and_voice as sv

def _default_model():
    for name in ("recognizer_300_final.pt", "recognizer_150_final.pt", "recognizer_v2.pt"):
        if os.path.exists(name):
            return name
    return "recognizer_v2.pt"


MODEL_PATH = os.environ.get("MODEL_PATH") or _default_model()
WORD_ACC_PATH = os.environ.get("WORD_ACC_PATH", "word_accuracy.json")   # made by eval_words.py
MAX_BYTES = int(os.environ.get("MAX_MB", "50")) * 1024 * 1024
USE_ELEVENLABS = os.environ.get("USE_ELEVENLABS", "0") == "1"   # the free voice (gTTS) is the default for a public demo

app = FastAPI(title="Sign2Sentence")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

_model = {}
_lock = threading.Lock()
_one_at_a_time = asyncio.Semaphore(1)


def get_model():
    with _lock:
        if not _model:
            if not os.path.exists(MODEL_PATH):
                raise HTTPException(503, f"Model file '{MODEL_PATH}' not found on the server.")
            import live_demo as ld
            net, bundle = ld.load_model(MODEL_PATH)
            _model.update(net=net, bundle=bundle)
            print(f"\n=== Loaded model: {MODEL_PATH} | {len(bundle['labels'])} signs ===\n", flush=True)
        return _model["net"], _model["bundle"]


@app.get("/health")
def health():
    try:
        _, bundle = get_model()
    except HTTPException as e:
        return {"status": "no_model", "detail": e.detail, "signs": []}
    word_accuracy = {}
    if os.path.exists(WORD_ACC_PATH):
        try:
            import json
            word_accuracy = json.load(open(WORD_ACC_PATH, encoding="utf-8"))
        except (OSError, ValueError):
            word_accuracy = {}
    return {"status": "ok", "model": os.path.basename(MODEL_PATH), "signs": sorted(bundle["labels"]),
            "word_accuracy": word_accuracy}


@app.post("/translate")
async def translate(file: UploadFile = File(...)):
    data = await file.read(MAX_BYTES + 1)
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
    except ValueError as e:
        raise HTTPException(422, str(e))
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


class FeedbackIn(BaseModel):
    correct: bool
    predicted: list[str] = []
    final: list[str] = []


_feedback_lock = threading.Lock()


@app.post("/feedback")
async def feedback(body: FeedbackIn):
    """Optional 'Was this right?' answers. Only signs are stored (one JSON line each), never any video."""
    record = {
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": os.path.basename(MODEL_PATH),
        "correct": body.correct,
        "model_first_guesses": [s[:30] for s in body.predicted[:30]],
        "final_signs": [s[:30] for s in body.final[:30]],
    }
    with _feedback_lock, open("feedback.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return {"ok": True}


class ComposeIn(BaseModel):
    signs: list[str]


@app.post("/compose")
async def compose(body: ComposeIn):
    """Signs -> sentence. Used when the user corrects a sign on the page."""
    signs = [s.strip().upper() for s in body.signs if s.strip()][:30]
    if not signs:
        raise HTTPException(400, "No signs given.")
    sentence, how = await run_in_threadpool(sv.build_sentence, signs)
    return {"sentence": sentence, "method": how}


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



if os.path.isdir("web"):
    app.mount("/", StaticFiles(directory="web", html=True), name="web")