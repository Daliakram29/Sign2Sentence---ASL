"use strict";

const byId = (id) => document.getElementById(id);
const ui = Object.fromEntries([
  "help", "guide", "upload-mode", "record-mode", "file", "stage", "placeholder",
  "stage-icon", "stage-title", "stage-note", "source-action", "preview",
  "recording", "elapsed", "replace", "capture", "cancel-camera", "status",
  "translate", "error", "results-title", "empty-result", "result-content",
  "signs", "sentence", "copy", "speak", "reset", "feedback",
  "mode-badge", "sample-note", "guide-note", "hint", "vocab", "vocab-list",
  "caption", "replay", "download", "auto-speak",
].map((id) => [id, byId(id)]));

let mode = "upload";
let clip = null;
let previewUrl = "";
let stream = null;
let recorder = null;
let timer = null;
let cameraPending = false;
let previewPending = false;
let translating = false;
let revision = 0;
let utterance = null;
let timeline = null;   // when each sign was made, and the sentence (drives the captions)
let voiceBlob = null;  // the spoken sentence (mp3 from the server)
let voiceUrl = "";
let voiceAudio = null;
let replayFrame = 0;
let exporting = false;

// The page talks to the Sign2Sentence server (api_server.py). If the server is not reachable,
// the page stays in Demo Mode and returns a sample sentence, exactly as before.
let API_URL = ""; // found automatically by checkServer()
const API_CANDIDATES = ["", "http://localhost:8000"]; // this server, or the local Sign2Sentence server
let liveModel = false;
let serverNote = "";

async function demoTranslate() {
  await new Promise((resolve) => setTimeout(resolve, 550));
  return { signs: ["HELLO", "NICE", "MEET", "YOU"], sentence: "Hello, it’s nice to meet you." };
}

async function translateClip(video) {
  if (!liveModel) return demoTranslate();
  const form = new FormData();
  form.append("file", video, video.name || (String(video.type).includes("mp4") ? "clip.mp4" : "clip.webm"));
  let response;
  try {
    response = await fetch(API_URL + "/translate", { method: "POST", body: form });
  } catch {
    throw new Error("Can’t reach the Sign2Sentence server. Check that it is running.");
  }
  if (!response.ok) {
    let detail = "";
    try { detail = (await response.json()).detail; } catch { /* no JSON body */ }
    throw new Error(detail || `The server returned an error (${response.status}).`);
  }
  const result = await response.json();
  if (!result.signs?.length) {
    throw new Error("No signs were found. Keep your hands in view, and lower them between signs.");
  }
  return result;
}

async function checkServer() {
  liveModel = false;
  serverNote = "";
  for (const base of API_CANDIDATES) {
    try {
      const response = await fetch(base + "/health", { cache: "no-store" });
      const info = await response.json();
      if (response.ok && info.status === "ok") {
        API_URL = base;
        liveModel = true;
        if (info.signs?.length) {
          ui["vocab-list"].textContent = info.signs.join(" · ");
          ui.vocab.hidden = false;
        }
        break;
      }
      if (response.ok && info.status === "no_model") serverNote = "server running, model file missing";
    } catch { /* not this address */ }
  }
  ui["mode-badge"].textContent = liveModel ? "Live model" : (serverNote ? "Demo Mode · " + serverNote : "Demo Mode · server not connected");
  ui.hint.hidden = !liveModel;
  ui["guide-note"].textContent = liveModel
    ? "The translation comes from the Sign2Sentence recognizer. It knows a limited vocabulary, listed under “Signs the model knows”."
    : "Demo Mode uses a sample sentence for every video. Start the Sign2Sentence server and reload this page to use the real model.";
}

// ---------- captions on the video, the spoken sentence, and the downloadable captioned video
function makeTimeline(result) {
  const items = result.details?.length
    ? result.details.map((d) => ({ sign: d.sign, start: d.start, end: d.end }))
    : result.signs.map((sign, i) => ({ sign, start: i * 0.8, end: i * 0.8 + 0.7 })); // Demo Mode has no real timing
  const lastEnd = items.length ? Math.max(...items.map((i) => i.end)) : 0;
  return { items, sentence: result.sentence, sentenceTime: lastEnd + 0.3 };
}

function captionAt(t) {
  if (!timeline) return { text: "", big: false };
  if (t >= timeline.sentenceTime) return { text: timeline.sentence, big: true };
  return { text: timeline.items.filter((i) => i.start <= t).map((i) => i.sign).join(" · "), big: false };
}

function showCaption(t) {
  const { text, big } = captionAt(t);
  ui.caption.textContent = text;
  ui.caption.classList.toggle("big", big);
  ui.caption.hidden = !text;
}

async function prepareVoice(text) {
  voiceBlob = null;
  if (voiceUrl) URL.revokeObjectURL(voiceUrl);
  voiceUrl = "";
  if (!liveModel || !text) return;
  try {
    const response = await fetch(API_URL + "/speak", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    if (!response.ok) return;
    voiceBlob = await response.blob();
    voiceUrl = URL.createObjectURL(voiceBlob);
  } catch { /* the browser's own voice is used instead */ }
}

function playVoice() {
  if (!timeline) return;
  if (!voiceUrl) { speakWithBrowser(); return; }
  if (voiceAudio) voiceAudio.pause();
  const audio = new Audio(voiceUrl);
  voiceAudio = audio;
  audio.addEventListener("ended", () => {
    if (voiceAudio === audio) { voiceAudio = null; ui.speak.textContent = "Play audio"; }
  });
  ui.speak.textContent = "Stop audio";
  audio.play().catch(() => {
    ui.feedback.textContent = "The browser blocked automatic sound. Press “Play audio”.";
    ui.speak.textContent = "Play audio";
  });
}

function stopReplay() {
  cancelAnimationFrame(replayFrame);
  replayFrame = 0;
  if (voiceAudio) { voiceAudio.pause(); voiceAudio = null; }
  if (utterance) { window.speechSynthesis.cancel(); utterance = null; }
  ui.speak.textContent = "Play audio";
}

function startReplay(withVoice) {
  if (!clip || !timeline) return;
  stopReplay();
  ui.preview.muted = true;               // the spoken sentence replaces the original sound
  ui.preview.currentTime = 0;
  let voiceStarted = !withVoice;
  const tick = () => {
    showCaption(ui.preview.currentTime);
    if (!voiceStarted && ui.preview.currentTime >= timeline.sentenceTime) {
      voiceStarted = true;
      playVoice();
    }
    if (ui.preview.ended) {
      showCaption(Infinity);             // keep the full sentence on screen at the end
      if (!voiceStarted) { voiceStarted = true; playVoice(); }
      replayFrame = 0;
      return;
    }
    replayFrame = requestAnimationFrame(tick);
  };
  Promise.resolve(ui.preview.play())
    .then(() => { replayFrame = requestAnimationFrame(tick); })
    .catch(() => { showCaption(Infinity); if (withVoice) playVoice(); });
}

function wrapLines(ctx, text, maxWidth) {
  const lines = [];
  let line = "";
  for (const word of text.split(" ")) {
    const test = line ? line + " " + word : word;
    if (ctx.measureText(test).width > maxWidth && line) { lines.push(line); line = word; } else line = test;
  }
  if (line) lines.push(line);
  return lines;
}

function drawCaption(ctx, width, height, text, big) {
  if (!text) return;
  const size = Math.round(width * (big ? 0.05 : 0.034));
  ctx.font = `600 ${size}px "DM Sans", system-ui, sans-serif`;
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  const lines = wrapLines(ctx, text, width * 0.86);
  const lineHeight = size * 1.25, padX = size * 0.8, padY = size * 0.5;
  const boxW = Math.max(...lines.map((l) => ctx.measureText(l).width)) + padX * 2;
  const boxH = lines.length * lineHeight + padY * 2;
  const x = (width - boxW) / 2, y = height - boxH - height * 0.07;
  ctx.fillStyle = "rgba(25, 24, 20, 0.74)";
  ctx.beginPath();
  if (ctx.roundRect) ctx.roundRect(x, y, boxW, boxH, size * 0.3); else ctx.rect(x, y, boxW, boxH);
  ctx.fill();
  ctx.fillStyle = "#ffffff";
  lines.forEach((l, i) => ctx.fillText(l, width / 2, y + padY + i * lineHeight + (lineHeight - size) / 2));
}

function pickRecorderType() {
  const options = ["video/mp4;codecs=avc1.42E01E,mp4a.40.2", "video/mp4", "video/webm;codecs=vp9,opus", "video/webm;codecs=vp8,opus", "video/webm"];
  return options.find((type) => window.MediaRecorder?.isTypeSupported?.(type)) || "";
}

// Plays the clip into a canvas, draws the captions on every frame, mixes in the voice, and records the result.
// The saved video is NOT mirrored, so the signs look the way a viewer expects.
async function exportCaptioned() {
  if (!clip || !timeline || exporting) return;
  if (typeof MediaRecorder === "undefined" || typeof HTMLCanvasElement === "undefined" || !HTMLCanvasElement.prototype.captureStream) {
    ui.feedback.textContent = "Your browser can’t create the video. Try Chrome, Edge or Safari on a computer.";
    return;
  }
  const request = revision;
  exporting = true;
  stopReplay();
  updateControls();
  ui.feedback.textContent = "Preparing your video… keep this tab open and visible until it finishes.";
  try {
    const video = document.createElement("video");
    video.muted = true;
    video.playsInline = true;
    video.src = previewUrl;
    await new Promise((resolve, reject) => { video.onloadedmetadata = resolve; video.onerror = () => reject(new Error("The clip can’t be read.")); });
    const scale = Math.min(1, 1280 / (video.videoWidth || 1280));
    const canvas = document.createElement("canvas");
    canvas.width = Math.max(2, Math.round((video.videoWidth || 640) * scale / 2) * 2);
    canvas.height = Math.max(2, Math.round((video.videoHeight || 480) * scale / 2) * 2);
    const ctx = canvas.getContext("2d");
    const out = canvas.captureStream(30);

    let audioCtx = null, voiceSource = null, voiceSeconds = 1.5;
    if (voiceBlob) {
      try {
        audioCtx = new AudioContext();
        const buffer = await audioCtx.decodeAudioData(await voiceBlob.arrayBuffer());
        voiceSeconds = buffer.duration;
        const destination = audioCtx.createMediaStreamDestination();
        voiceSource = audioCtx.createBufferSource();
        voiceSource.buffer = buffer;
        voiceSource.connect(destination);
        destination.stream.getAudioTracks().forEach((track) => out.addTrack(track));
      } catch { audioCtx = null; voiceSource = null; }
    }
    const type = pickRecorderType();
    const encoder = new MediaRecorder(out, type ? { mimeType: type } : undefined);
    const chunks = [];
    encoder.ondataavailable = (event) => { if (event.data.size) chunks.push(event.data); };
    const stopped = new Promise((resolve) => { encoder.onstop = resolve; });
    encoder.start(250);
    await video.play();
    if (audioCtx) {
      await audioCtx.resume();
      voiceSource.start(audioCtx.currentTime + Math.max(0, timeline.sentenceTime - video.currentTime));
    }
    let endedAt = 0, lastTime = 0;
    await new Promise((resolve) => {
      const tick = () => {
        if (request !== revision) { resolve(); return; }
        if (video.ended && !endedAt) endedAt = performance.now();
        lastTime = Math.max(lastTime, video.currentTime);
        const hold = endedAt ? (performance.now() - endedAt) / 1000 : 0;
        const { text, big } = captionAt(endedAt ? lastTime + hold : video.currentTime);
        ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
        drawCaption(ctx, canvas.width, canvas.height, text, big);
        const needed = Math.min(8, Math.max(2.5, timeline.sentenceTime + voiceSeconds - lastTime + 0.8));
        if (endedAt && hold >= needed) { resolve(); return; }
        requestAnimationFrame(tick);
      };
      tick();
    });
    if (encoder.state !== "inactive") encoder.stop();
    await stopped;
    out.getTracks().forEach((track) => track.stop());
    if (audioCtx) audioCtx.close();
    if (request !== revision) return;
    const blob = new Blob(chunks, { type: encoder.mimeType || type || "video/webm" });
    const extension = blob.type.includes("mp4") ? "mp4" : "webm";
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = "sign2sentence-captioned." + extension;
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(link.href), 60000);
    ui.feedback.textContent = extension === "mp4"
      ? "Your video was downloaded."
      : "Your video was downloaded as WebM. If a social app doesn’t accept WebM, convert it to MP4 with a free converter.";
  } catch (error) {
    ui.feedback.textContent = "Couldn’t create the video. " + (error?.message || "Try again.");
  } finally {
    exporting = false;
    updateControls();
  }
}

function showError(message = "") {
  ui.error.textContent = message;
  ui.error.hidden = !message;
}

function updateControls() {
  const isRecording = recorder?.state === "recording";
  ui.placeholder.hidden = Boolean(clip || stream);
  ui.preview.hidden = !ui.placeholder.hidden;
  ui.recording.hidden = !isRecording;
  ui.capture.hidden = !stream;
  ui["cancel-camera"].hidden = !stream || Boolean(recorder);
  ui.capture.disabled = Boolean(recorder) && !isRecording;
  ui.capture.textContent = isRecording ? "Stop recording" : "Start recording";
  ui.replace.hidden = !clip;
  ui.replace.textContent = mode === "upload" ? "Replace video" : "Retake video";
  ui["source-action"].disabled = cameraPending;
  ui.translate.disabled = !clip || previewPending || translating;
  ui.preview.classList.toggle("mirrored", mode === "record" && Boolean(stream || clip)); // selfie view, display only
  ui.download.disabled = exporting;
  ui.replay.disabled = exporting;
}

function clearResult() {
  stopReplay();
  timeline = null;
  if (voiceUrl) URL.revokeObjectURL(voiceUrl);
  voiceUrl = "";
  voiceBlob = null;
  ui.caption.hidden = true;
  ui.caption.textContent = "";
  ui.replay.hidden = true;
  ui.download.hidden = true;
  if (utterance) window.speechSynthesis.cancel();
  utterance = null;
  ui.speak.textContent = "Play audio";
  ui["result-content"].hidden = true;
  ui["empty-result"].hidden = false;
  ui.feedback.textContent = "";
}

function releaseSource() {
  revision += 1;
  cameraPending = false;
  previewPending = false;
  translating = false;
  if (recorder?.state === "recording") recorder.stop();
  recorder = null;
  clearInterval(timer);
  timer = null;
  stream?.getTracks().forEach((track) => track.stop());
  stream = null;
  ui.preview.pause();
  ui.preview.srcObject = null;
  ui.preview.removeAttribute("src");
  ui.preview.load();
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = "";
  clip = null;
  ui.file.value = "";
  ui.status.textContent = "";
  ui.translate.firstChild.textContent = "Translate video ";
  clearResult();
  showError();
}

function selectMode(nextMode) {
  releaseSource();
  mode = nextMode;
  const upload = mode === "upload";
  ui["upload-mode"].setAttribute("aria-pressed", String(upload));
  ui["record-mode"].setAttribute("aria-pressed", String(!upload));
  ui["stage-icon"].textContent = upload ? "↑" : "◉";
  ui["stage-title"].textContent = upload ? "Drop your video here" : "Record with your camera";
  ui["stage-note"].textContent = upload ? "or choose a file from your device" : "Keep your face and hands in the frame.";
  ui["source-action"].textContent = upload ? "Browse files" : "Enable camera";
  ui.stage.classList.remove("dragging");
  updateControls();
}

function previewClip(video, label) {
  releaseSource();
  clip = video;
  previewPending = true;
  previewUrl = URL.createObjectURL(video);
  ui.preview.muted = false;
  ui.preview.controls = mode !== "record"; // a mirrored video would flip its own controls
  ui.preview.src = previewUrl;
  ui.status.textContent = label;
  updateControls();
  ui.preview.focus();
}

function acceptFile(file) {
  if (!file) return;
  const videoExtension = /\.(mp4|webm|mov|m4v|ogv|avi|mkv)$/i;
  if (!file.size || !(file.type.startsWith("video/") || videoExtension.test(file.name))) {
    showError("Choose a video file with content, such as an MP4 or WebM.");
    return;
  }
  previewClip(file, file.name);
}

async function openCamera() {
  if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === "undefined") {
    showError("Camera recording needs a supported browser on HTTPS or localhost. You can still upload a video.");
    return;
  }
  releaseSource();
  const request = revision;
  cameraPending = true;
  ui.status.textContent = "Waiting for camera permission…";
  updateControls();
  try {
    const camera = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
    if (request !== revision) {
      camera.getTracks().forEach((track) => track.stop());
      return;
    }
    stream = camera;
    const [track] = stream.getVideoTracks();
    track.addEventListener("ended", () => {
      if (stream !== camera) return;
      releaseSource();
      updateControls();
      showError("The camera disconnected. Enable it again or upload a video.");
      ui["source-action"].focus();
    });
    ui.preview.controls = false;
    ui.preview.muted = true;
    ui.preview.srcObject = stream;
    await ui.preview.play();
    if (request === revision) {
      ui.status.textContent = "Camera ready";
      updateControls();
      ui.capture.focus();
    }
  } catch (error) {
    if (request !== revision) return;
    releaseSource();
    showError(error.name === "NotAllowedError"
      ? "Camera access was denied. Allow access in your browser or upload a video."
      : "Couldn’t open your camera. Check that it’s connected and available.");
    updateControls();
    ui["source-action"].focus();
  } finally {
    if (request === revision) {
      cameraPending = false;
      updateControls();
    }
  }
}

function startRecording() {
  const chunks = [];
  const request = revision;
  try {
    const capture = new MediaRecorder(stream);
    recorder = capture;
    capture.addEventListener("dataavailable", (event) => {
      if (event.data.size) chunks.push(event.data);
    });
    capture.addEventListener("error", () => {
      if (request !== revision) return;
      releaseSource();
      updateControls();
      showError("Recording failed. Try again or upload a video.");
      ui["source-action"].focus();
    });
    capture.addEventListener("stop", () => {
      if (request !== revision) return;
      if (chunks.length) {
        previewClip(new Blob(chunks, { type: capture.mimeType || chunks[0].type }), "Recorded video");
        return;
      }
      releaseSource();
      updateControls();
      showError("No video was recorded. Try recording a longer clip.");
      ui["source-action"].focus();
    });
    capture.start();
    const started = Date.now();
    ui.elapsed.textContent = "0:00";
    timer = setInterval(() => {
      const seconds = Math.floor((Date.now() - started) / 1000);
      ui.elapsed.textContent = Math.floor(seconds / 60) + ":" + String(seconds % 60).padStart(2, "0");
    }, 250);
    ui.status.textContent = "Recording in progress";
  } catch {
    recorder = null;
    showError("Couldn’t start recording. Try reopening your camera.");
  }
  updateControls();
}

ui.help.addEventListener("click", () => ui.guide.showModal());
ui["upload-mode"].addEventListener("click", () => {
  if (mode !== "upload") selectMode("upload");
});
ui["record-mode"].addEventListener("click", () => {
  if (mode !== "record") selectMode("record");
});
ui["source-action"].addEventListener("click", () => mode === "upload" ? ui.file.click() : openCamera());
ui.replace.addEventListener("click", () => mode === "upload" ? ui.file.click() : openCamera());
ui["cancel-camera"].addEventListener("click", () => {
  selectMode("record");
  ui["source-action"].focus();
});
ui.file.addEventListener("change", () => {
  acceptFile(ui.file.files[0]);
  ui.file.value = "";
});
ui.stage.addEventListener("dragover", (event) => {
  if (mode !== "upload" || !event.dataTransfer.types.includes("Files")) return;
  event.preventDefault();
  event.dataTransfer.dropEffect = "copy";
  ui.stage.classList.add("dragging");
});
ui.stage.addEventListener("dragleave", (event) => {
  if (!event.relatedTarget || !ui.stage.contains(event.relatedTarget)) ui.stage.classList.remove("dragging");
});
ui.stage.addEventListener("drop", (event) => {
  if (!event.dataTransfer.files.length) return;
  event.preventDefault();
  ui.stage.classList.remove("dragging");
  if (mode === "upload") acceptFile(event.dataTransfer.files[0]);
});
ui.preview.addEventListener("loadedmetadata", () => {
  if (!clip) return;
  previewPending = false;
  updateControls();
});
ui.preview.addEventListener("error", () => {
  if (!clip || !ui.preview.error) return;
  releaseSource();
  updateControls();
  showError("This video couldn’t be played. Try an MP4 or WebM supported by your browser.");
  ui["source-action"].focus();
});
ui.capture.addEventListener("click", () => {
  if (recorder?.state === "recording") {
    recorder.stop();
    clearInterval(timer);
    ui.status.textContent = "Preparing your preview…";
    updateControls();
  } else if (stream && !recorder) {
    showError();
    startRecording();
  }
});

ui.translate.addEventListener("click", async () => {
  if (!clip || previewPending || translating) return;
  const request = revision;
  translating = true;
  showError();
  ui.status.textContent = liveModel ? "Analyzing your video… this can take up to 30 seconds." : "Preparing sample translation…";
  ui.translate.firstChild.textContent = "Translating… ";
  updateControls();
  try {
    const result = await translateClip(clip);
    if (request !== revision) return;
    ui.signs.replaceChildren(...result.signs.map((sign) => {
      const item = document.createElement("li");
      item.textContent = sign;
      return item;
    }));
    ui.sentence.textContent = result.sentence;
    ui["sample-note"].textContent = liveModel
      ? `Live model · analyzed in ${result.processing_seconds ?? "?"} s`
      : "Demo Mode · Sample sentence, not based on your video";
    ui["empty-result"].hidden = true;
    ui["result-content"].hidden = false;
    timeline = makeTimeline(result);
    ui.replay.hidden = false;
    ui.download.hidden = false;
    ui["results-title"].focus({ preventScroll: true });
    ui.stage.scrollIntoView({ block: "center", behavior: "smooth" });   // the result belongs ON the video
    ui.status.textContent = "Preparing the voice…";
    await prepareVoice(result.sentence);
    if (request === revision) {
      ui.preview.muted = true;
      showCaption(Infinity);                       // the sentence appears on the video right away ...
      if (ui["auto-speak"].checked) playVoice();   // ... and is spoken right away (no replay first)
    }
  } catch (error) {
    if (request === revision) showError(error?.message || "Couldn’t translate the video. Try again.");
  } finally {
    if (request === revision) {
      translating = false;
      ui.status.textContent = clip.name || "Recorded video";
      ui.translate.firstChild.textContent = "Translate video ";
      updateControls();
    }
  }
});

ui.copy.addEventListener("click", async () => {
  const request = revision;
  try {
    await navigator.clipboard.writeText(ui.sentence.textContent);
    if (request === revision) ui.feedback.textContent = "Copied to clipboard.";
  } catch {
    if (request === revision) ui.feedback.textContent = "Couldn’t copy automatically. Select the sentence to copy it.";
  }
});

function speakWithBrowser() {
  if (!("speechSynthesis" in window) || typeof SpeechSynthesisUtterance === "undefined") {
    ui.feedback.textContent = "Speech playback is unavailable in this browser.";
    return;
  }
  if (utterance) {
    window.speechSynthesis.cancel();
    utterance = null;
    ui.speak.textContent = "Play audio";
    return;
  }
  const speech = new SpeechSynthesisUtterance(ui.sentence.textContent);
  speech.lang = "en-US";
  utterance = speech;
  const finish = (event) => {
    if (utterance !== speech) return;
    utterance = null;
    ui.speak.textContent = "Play audio";
    if (event.type === "error") ui.feedback.textContent = "Couldn’t play the sentence. Check your browser’s speech settings.";
  };
  speech.addEventListener("end", finish);
  speech.addEventListener("error", finish);
  ui.speak.textContent = "Stop audio";
  ui.feedback.textContent = "";
  window.speechSynthesis.speak(speech);
}

ui.speak.addEventListener("click", () => {
  if (voiceAudio) { voiceAudio.pause(); voiceAudio = null; ui.speak.textContent = "Play audio"; return; }
  if (utterance) { speakWithBrowser(); return; }   // second press stops the browser voice
  playVoice();
});
ui.replay.addEventListener("click", () => startReplay(true));
ui.download.addEventListener("click", exportCaptioned);
ui.preview.addEventListener("click", () => {       // recorded clips have no native controls: click to play / pause
  if (!clip || ui.preview.controls) return;
  if (ui.preview.paused) ui.preview.play(); else ui.preview.pause();
});
ui.reset.addEventListener("click", () => {
  selectMode("upload");
  ui["source-action"].focus();
});
window.addEventListener("pagehide", () => selectMode("upload"));

checkServer();