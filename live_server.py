"""Add a local live caption mode without replacing the existing project files."""
from pathlib import Path
from contextlib import ExitStack
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, FileResponse
from starlette.concurrency import run_in_threadpool
import api_server as base

base.sv.llm_available = lambda: False
app = FastAPI()

@app.get("/")
def home():
    page = Path("web/index.html").read_text(encoding="utf8")
    return HTMLResponse(page, headers={"Cache-Control":"no-store"})

class Segment:
    def __init__(self, classify):
        self.classify = classify
        self.rows = []
        self.blocked = False
        self.last = -1000

    def feed(self, t, row):
        active = any(h.any() and h[1] < .85 for h in row[:2])
        if self.blocked:
            if active:
                self.last = t
            elif t-self.last >= 500:
                self.blocked = False
            return {"status":"Lower your hands" if self.blocked else "Ready"}
        if active:
            if self.rows and t-self.rows[0][0] > 6500:
                self.rows.clear()
                self.blocked = True
                self.last = t
                return {"status":"Long movement. Lower hands and retry one sign."}
            self.last = t
        if self.rows or active:
            self.rows.append((t,row))
        if self.rows and not active and t-self.last >= 500:
            return self.flush()
        return {"status":"Tracking" if active else "Hold the pause" if self.rows else "Ready"}

    def flush(self):
        rows, self.rows = self.rows, []
        if not rows:
            return {"status":"Ready"}
        used = [row for t,row in rows if t<=self.last+110]
        if len(used)<6 or self.last-rows[0][0]<240:
            return {"status":"Too brief. Sign a little slower."}
        data = dict(zip(("left","right","pose"),map(np.stack,zip(*used))))
        guesses = self.classify(data)
        if not guesses:
            return {"status":"Try again with hands visible"}
        sign, score = guesses[0]
        print("Live", len(used), "frames", guesses[:3], flush=True)
        return {"status":f"{sign} · {score:.0%}", "sign":sign, "start":rows[0][0]/1000,
                "end":self.last/1000, "confidence":float(score),
                "alternatives":[dict(sign=g,confidence=float(p)) for g,p in guesses[1:3]]}

class Tracker:
    def __init__(self, stack):
        import cv2, mediapipe as mp, live_demo as ld
        from training import extract_landmarks as ex
        net,bundle=base.get_model()
        self.segment=Segment(lambda data: ld.classify(net,bundle,data))
        self.cv,self.mp,self.ex=cv2,mp,ex
        self.hand,self.pose,_=ex.make_landmarkers(use_face=False)
        stack.callback(self.hand.close)
        stack.callback(self.pose.close)
        self.last=-1

    def frame(self, raw):
        if not 8<len(raw)<500000:
            raise ValueError("Invalid frame")
        t=int.from_bytes(raw[:4],"big")
        if t<=self.last: t=self.last+1
        self.last=t
        cv=self.cv
        bgr=cv.imdecode(np.frombuffer(raw[4:],np.uint8),cv.IMREAD_COLOR)
        if bgr is None: raise ValueError("Unreadable frame")
        img=self.mp.Image(image_format=self.mp.ImageFormat.SRGB,data=cv.cvtColor(bgr,cv.COLOR_BGR2RGB))
        l,r=self.ex.hand_vec(self.hand.detect_for_video(img,t))
        p=self.ex.pose_vec(self.pose.detect_for_video(img,t))
        return self.segment.feed(t,(l,r,p))

@app.websocket("/live")
async def live(ws:WebSocket):
    allowed = {"http://127.0.0.1:8000", "http://localhost:8000"}
    if os.getenv("PUBLIC_ORIGIN"):
        allowed.add(os.environ["PUBLIC_ORIGIN"].rstrip("/"))
    if ws.headers.get("origin") not in allowed:
        await ws.close()
        return
    await ws.accept()
    try:
        with ExitStack() as stack:
            tracker=await run_in_threadpool(Tracker,stack)
            await ws.send_json({"status":"Ready"})
            while True:
                msg=await ws.receive()
                if msg["type"]=="websocket.disconnect": break
                if msg.get("text")=="finish":
                    res=await run_in_threadpool(tracker.segment.flush)
                    await ws.send_json(dict(res,done=True))
                    break
                await ws.send_json(await run_in_threadpool(tracker.frame,msg["bytes"]))
    except WebSocketDisconnect:
        pass
    except Exception:
        import traceback
        traceback.print_exc()
        if ws.client_state.name=="CONNECTED":
            await ws.close(code=1011)
from fastapi import Response, HTTPException
import subprocess, os

@app.post("/record-voice")
def record_voice(body: base.SpeakIn):
    text = " ".join(body.text.split())
    if not text or len(text)>2000:
        raise HTTPException(400,"Invalid caption length")
    if os.name != "nt":
        try:
            wav = subprocess.run(["espeak-ng", "-v", "en-us", "--stdin", "--stdout"],
                input=text.encode(), capture_output=True, check=True, timeout=25).stdout
            if not wav.startswith(b"RIFF") or len(wav) <= 44:
                raise ValueError()
            # stdout is a stream. Replace eSpeak's provisional sizes for browser playback.
            if wav[36:40] == b"data":
                wav = (wav[:4] + (len(wav)-8).to_bytes(4,"little") + wav[8:40]
                       + (len(wav)-44).to_bytes(4,"little") + wav[44:])
            return Response(wav, media_type="audio/wav", headers={"Cache-Control":"no-store"})
        except (OSError, subprocess.SubprocessError, ValueError):
            raise HTTPException(503, "Install espeak-ng for server speech")
    cmd = """
$ErrorActionPreference='Stop'
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$stream = New-Object System.IO.MemoryStream
try {
  $v = $s.GetInstalledVoices() | Where-Object { $_.Enabled -and $_.VoiceInfo.Culture.TwoLetterISOLanguageName -eq 'en' } | Select-Object -First 1
  if (!$v) { throw 'English voice missing' }
  $s.SelectVoice($v.VoiceInfo.Name)
  $s.SetOutputToWaveStream($stream)
  $s.Speak($env:S2S_CAPTION)
  $s.SetOutputToNull()
  $bytes = $stream.ToArray()
  $outStream = [Console]::OpenStandardOutput()
  $outStream.Write($bytes,0,$bytes.Length)
  $outStream.Flush()
} finally { $s.Dispose(); $stream.Dispose() }
"""
    try:
        wav=subprocess.run(["powershell.exe","-NoProfile","-NonInteractive","-Command",cmd],
            env=dict(os.environ,S2S_CAPTION=text),capture_output=True,timeout=25,check=True).stdout
        if wav[:4]!=b"RIFF" or wav[8:12]!=b"WAVE" or len(wav)<=44:
            raise ValueError()
        return Response(wav, media_type="audio/wav", headers={"Cache-Control":"no-store"})
    except (OSError,subprocess.SubprocessError,ValueError):
        raise HTTPException(503,"Local English speech unavailable")

@app.get("/ready")
def ready():
    status = base.health()
    if status.get("status") != "ok" or len(status.get("signs", [])) != 150:
        raise HTTPException(503, "Waiting for the 150-sign checkpoint")
    return {"status": "ready"}


app.mount("/",base.app)
