"use strict";

const IDS = [
  "help", "guide", "guide-note", "badge", "tab-upload", "tab-record", "file", "stage", "placeholder",
  "icon-upload", "icon-record", "stage-title", "stage-note", "stage-action", "stage-limits", "preview",
  "caption", "recording", "elapsed", "replace", "capture", "cancel-camera", "status", "hint", "error",
  "translate", "translate-label", "result", "result-title", "note", "signs", "sentence", "speak", "replay",
  "copy", "auto-speak", "save", "share", "share-menu", "share-copy", "share-whatsapp", "share-x", "share-mail",
  "feedback", "sign-search", "sign-count", "sign-list", "sign-dialog", "sd-title", "sd-body", "sd-link",
  "sd-practice", "practice", "practice-word", "practice-stop",
  "feedback-box", "fb-yes", "fb-no", "fb-thanks", "frame-guide", "camera-guide-btn", "camera-guide",
];
const ui = Object.fromEntries(IDS.map((id) => [id, document.getElementById(id)]));

const MAX_MB = 50;
// The page never shows a made-up sentence. Open it with ?demo=1 only to show the design without a server.
const DEMO_ALLOWED = typeof location !== "undefined" && /[?&]demo=1/.test(location.search);
const PRACTICE_VIDEOS = Object.freeze({
  "AGAIN": "wTNv94AY-yE",
  "AFTER": "X0W7ZFTXwn0",
  "WANT": "ifbmOd7nD0M",
  "WATER": "-SdOfxGhb0A",
  "ME": "rodvaxeE55U",
  "HELLO": "FVjpLa8GqeM",
  "YES": "0usayvOXzHo",
  "NO": "QJXKaOSyl4o",
  "PLEASE": "rnb9FxPO7is",
  "NEED": "Eo-vEE1gFxM",
  "MORE": "nJwr-yWRdNQ",
  "THANK-YOU": "2W0BDFUjsG0",
  "EAT": "OmylSinUxns",
  "FRIEND": "6RRmIyhkMx0",
  "WHAT": "1udGGPLkA-Q"
});
const API_CANDIDATES = [""]; // this server, or the local Sign2Sentence server

// ---------------------------------------------------------------- state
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

let liveModel = false;
let API_URL = "";
let allSigns = [];
let modelName = "";
let signInfo = {};          // sign -> { acc, top3, n } from the per-word test
let practiceTarget = "";

let detections = [];        // [{ sign, first, alternatives, start, end }]
let sentenceText = "";
let timeline = null;        // when each sign was made, and the sentence (drives captions)
let voiceBlob = null;
let voiceUrl = "";
let voiceAudio = null;
let utterance = null;
let replayFrame = 0;
let renderedBlob = null;    // the captioned video, prepared in the background
let renderToken = 0;
let renderPromise = null;
let altMenu = null;

const displayName = (sign) => sign.charAt(0) + sign.slice(1).toLowerCase();

function h(tag, className = "", text = "") {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text) node.textContent = text;
  return node;
}

// ---------------------------------------------------------------- talking to the server
async function demoTranslate() {
  await new Promise((resolve) => setTimeout(resolve, 550));
  return { signs: ["HELLO", "NICE", "MEET", "YOU"], sentence: "Hello, it’s nice to meet you." };
}

async function translateClip(video) {
  if (!liveModel) {
    if (DEMO_ALLOWED) return demoTranslate();
    throw new Error("The Sign2Sentence server is not connected, so nothing can be translated. " +
      "Start the server (double-click start_live.bat), then reload this page.");
  }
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

async function composeSentence(signs) {
  if (liveModel) {
    try {
      const response = await fetch(API_URL + "/compose", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ signs }),
      });
      if (response.ok) return await response.json();
    } catch { /* fall back below */ }
  }
  return { sentence: signs.map(displayName).join(" ") + ".", method: "join" };
}

async function checkServer() {
  liveModel = false;
  let serverNote = "";
  for (const base of API_CANDIDATES) {
    try {
      const response = await fetch(base + "/health", { cache: "no-store" });
      const info = await response.json();
      if (response.ok && info.status === "ok") {
        API_URL = base;
        liveModel = true;
        allSigns = info.signs || [];
        modelName = info.model || "";
        signInfo = info.word_accuracy || {};
        break;
      }
      if (response.ok && info.status === "no_model") serverNote = "model file missing";
    } catch { /* not this address */ }
  }
  if (!liveModel) {
    allSigns = Object.keys(PRACTICE_VIDEOS);
    signInfo = {};
  }
  ui.badge.textContent = liveModel
    ? `Live model · ${allSigns.length} signs`
    : (DEMO_ALLOWED ? "Demo Mode · " : "") + (serverNote ? "model file missing" : "server not connected");
  ui.badge.title = liveModel ? "Model file: " + (modelName || "unknown") : "";
  ui.badge.classList.toggle("live", liveModel);
  ui.hint.hidden = true;
  ui["guide-note"].textContent = liveModel
    ? "Practice Signs shows a selection. Translation uses the full model vocabulary."
    : "The Sign2Sentence server is not connected. Start it (double-click start_live.bat) and reload this page.";
  renderSignList();
}

// ---------------------------------------------------------------- known signs, practice
function tierOf(sign) {
  const acc = signInfo[sign]?.acc;
  if (acc === undefined) return "";
  return acc >= 0.85 ? "good" : acc >= 0.6 ? "ok" : "hard";
}

function renderSignList() {
  const query = ui["sign-search"].value.trim().toLowerCase();
  const practice = Object.keys(PRACTICE_VIDEOS).sort().filter(sign => allSigns.includes(sign));
  const items = practice.filter(sign => sign.toLowerCase().replace(/-/g, " ").includes(query.replace(/-/g, " ")) || (sign === "ME" && query === "i"));
  ui["sign-count"].textContent = query ? `${items.length} of ${practice.length} signs` : `${practice.length} signs`;
  ui["sign-list"].replaceChildren(...items.map((sign) => {
    const li = h("li");
    const button = h("button", "sign-item");
    button.type = "button";
    button.dataset.tier = tierOf(sign);
    const level = {good:"High",ok:"Moderate",hard:"Low"}[button.dataset.tier];
    if (level) {
      button.title = level + " recognition accuracy";
      button.setAttribute("aria-label", displayName(sign) + ", " + button.title);
    }
    button.append(h("span", "avatar", sign.charAt(0)), h("span", "sign-name", displayName(sign)), h("span", "dot"));
    button.addEventListener("click", () => openSign(sign));
    li.append(button);
    return li;
  }));
}

function openSign(sign) {
  const info = signInfo[sign];
  const tier = tierOf(sign);
  ui["sd-title"].textContent = displayName(sign);
  ui["sd-body"].textContent = info
    ? `Recognized correctly in ${Math.round(info.acc * 100)}% of ${info.n} test videos from signers the model had never seen.` +
      (tier === "hard" ? " This sign is easier to confuse with look-alike signs." : "")
    : "No accuracy information for this sign yet.";
  ui["sd-link"].href = "https://www.youtube.com/watch?v=" + PRACTICE_VIDEOS[sign];
  ui["sd-link"].textContent = `Watch ${displayName(sign)} on YouTube · Signs ↗`;
  ui["sd-practice"].disabled = !liveModel;
  ui["sd-practice"].onclick = () => {
    startPractice(sign);
    ui["sign-dialog"].close();
  };
  ui["sign-dialog"].showModal();
}

function startPractice(sign) {
  practiceTarget = sign;
  ui["practice-word"].textContent = displayName(sign);
  ui.practice.hidden = false;
}

function stopPractice() {
  practiceTarget = "";
  ui.practice.hidden = true;
}

// ---------------------------------------------------------------- controls
function showError(message = "") {
  ui.error.textContent = message;
  ui.error.hidden = !message;
}

function updateControls() {
  const isRecording = recorder?.state === "recording";
  ui.placeholder.hidden = Boolean(clip || stream);
  ui.preview.hidden = !ui.placeholder.hidden;
  ui.stage.classList.toggle("has-video", Boolean(clip || stream));
  ui.recording.hidden = !isRecording;
  ui.capture.hidden = !stream;
  ui["cancel-camera"].hidden = !stream || Boolean(recorder);
  ui.capture.disabled = (Boolean(recorder) && !isRecording) || (feed?.loading && !recorder);
  liveBar.hidden = mode !== "record" || !stream;
  undoLive.disabled = !feed?.items.length;
  clearLive.disabled = undoLive.disabled;
  ui.capture.textContent = isRecording ? "Finish" : "Start recording";
  ui.replace.hidden = !clip;
  ui.replace.textContent = mode === "upload" ? "Replace video" : "Retake video";
  ui["stage-action"].disabled = cameraPending;
  ui.translate.hidden = mode === "record";
  ui.translate.disabled = mode !== "upload" || !clip || previewPending || translating;
  ui["translate-label"].textContent = translating ? "Translating…" : "Translate";
  ui.preview.classList.toggle("mirrored", !uploadOutput && mode === "record" && Boolean(stream || clip)); // selfie view; display only
  ui["frame-guide"].hidden = !(stream && !recorder);       // framing help while the camera is on, before recording
  ui["camera-guide-btn"].hidden = mode !== "record";
  document.querySelector(".bottom-actions").hidden = !timeline;
  ui.save.disabled = !timeline;
  ui.share.disabled = !timeline;
}

function closeAltMenu() {
  if (altMenu) altMenu.remove();
  altMenu = null;
}

function clearResult() {
  stopReplay();
  invalidateRender();
  detections = [];
  sentenceText = "";
  timeline = null;
  if (voiceUrl) URL.revokeObjectURL(voiceUrl);
  voiceUrl = "";
  voiceBlob = null;
  ui.caption.hidden = true;
  ui.caption.textContent = "";
  ui.result.hidden = true;
  ui.signs.replaceChildren();
  ui.sentence.textContent = "";
  ui["share-menu"].hidden = true;
  ui.feedback.textContent = "";
  ui["feedback-box"].hidden = true;
  ui["fb-thanks"].textContent = "";
  closeAltMenu();
}

function releaseSource() {
  cancelFeed();
  ui.preview.removeAttribute("poster");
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
  clearResult();
  showError();
}

function selectMode(nextMode) {
  releaseSource();
  mode = nextMode;
  const upload = mode === "upload";
  if (upload) ui["auto-speak"].checked = true;
  ui["tab-upload"].setAttribute("aria-pressed", String(upload));
  ui["tab-record"].setAttribute("aria-pressed", String(!upload));
  ui["icon-upload"].toggleAttribute("hidden", !upload);
  ui["icon-record"].toggleAttribute("hidden", upload);
  ui["stage-title"].textContent = upload ? "Drag & drop your video here" : "Record with your camera";
  ui["stage-note"].textContent = upload ? "" : "Keep your hands and shoulders visible. Lower your hands briefly between signs.";
  ui["stage-action"].textContent = upload ? "Choose video" : "Enable camera";
  ui["stage-limits"].textContent = upload
    ? "MP4, MOV, WebM · max 50 MB · up to 40 seconds"
    : "Up to 40 seconds";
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
    showError("Choose a video file with content, such as an MP4, MOV or WebM.");
    return;
  }
  if (file.size > MAX_MB * 1024 * 1024) {
    showError(`This video is larger than ${MAX_MB} MB. Please choose a shorter clip.`);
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
      ui["stage-action"].focus();
    });
    ui.preview.controls = false;
    ui.preview.muted = true;
    ui.preview.srcObject = stream;
    await ui.preview.play();
    if (request === revision) {
      connectFeed();
      ui.status.textContent = "Camera ready";
      updateControls();
      if (!ui.capture.disabled) ui.capture.focus();
    }
  } catch (error) {
    if (request !== revision) return;
    releaseSource();
    showError(error.name === "NotAllowedError"
      ? "Camera access was denied. Allow access in your browser or upload a video."
      : "Couldn’t open your camera. Check that it’s connected and available.");
    updateControls();
    ui["stage-action"].focus();
  } finally {
    if (request === revision) {
      cameraPending = false;
      updateControls();
    }
  }
}

let feed=null, finalizing=false;
const liveBar=h("div","result-actions");
liveBar.hidden=true;
liveBar.innerHTML='<label>Voice <select style="font:inherit;padding:5px;border-radius:8px"><option value="end">On finish</option><option value="word">Each word</option><option value="off">Off</option></select></label><button type="button" class="btn-soft small">Undo</button><button type="button" class="btn-soft small">Clear</button><span class="small muted" role="status"></span>';
ui.stage.after(liveBar);
const [voiceMode,undoLive,clearLive,liveNote]=
  [liveBar.querySelector("select"),...liveBar.querySelectorAll("button"),liveBar.lastElementChild];
window.speechSynthesis?.getVoices();
function phrase(items){
  const text=items.map(x=>x.sign==="ME"?"I":x.sign.toLowerCase().replaceAll("-"," ")).join(" ");
  return text.charAt(0).toUpperCase()+text.slice(1);
}
function spokenSign(item) {
  return displayName(item.sign.replace(/[-_]/g," "));
}
function liveSpeech(text){
  const voice=window.speechSynthesis?.getVoices().find(v=>v.localService&&/^en/i.test(v.lang));
  if (!window.speechSynthesis || !window.SpeechSynthesisUtterance){ui.feedback.textContent="No local English voice. Try Play audio.";return;}
  const u=new SpeechSynthesisUtterance(text);
  if (voice) u.voice=voice; u.lang=voice?.lang || "en-US";
  u.onerror=()=>{if(u===utterance)ui.feedback.textContent="Audio blocked. Try Play audio.";};
  u.onend=()=>{if(utterance===u)utterance=null;};
  utterance=u;window.speechSynthesis.speak(u);
}
function drawWords(f){
  ui.caption.textContent=phrase(f.items);
  ui.caption.hidden=!f.items.length;
  ui.caption.classList.add("big");
  undoLive.disabled=clearLive.disabled=!f.items.length;
}
undoLive.onclick=()=>{if(feed){feed.edited=true;feed.items.pop();drawWords(feed);}};
clearLive.onclick=()=>{if(feed){feed.edited=true;feed.items=[];drawWords(feed);}};
function dispose(f){
  if(!f)return;
  clearTimeout(f.timeout);clearTimeout(f.next);
  if(f.ws){f.ws.onclose=f.ws.onerror=f.ws.onmessage=null;f.ws.close();}
}
function cancelFeed(){
  dispose(feed);feed=null;finalizing=false;
}
function lost(f){
  if(feed!==f)return;
  dispose(f);f.loading=false;f.failed=true;
  liveNote.textContent="Live captions offline. Stop recording to translate the clip.";
  if(finalizing)complete(f);else updateControls();
}
function connectFeed(){
  const f=feed={items:[],loading:true,canvas:document.createElement("canvas")};
  liveNote.textContent="Loading sign recognition…";
  try{
    const ws=f.ws=new WebSocket((location.protocol==="https:"?"wss://":"ws://")+location.host+"/live");
    f.timeout=setTimeout(()=>lost(f),30000);
    ws.onclose=ws.onerror=()=>lost(f);
    ws.onmessage=event=>{
      if(feed!==f)return;
      clearTimeout(f.timeout);
      const m=JSON.parse(event.data);
      if(f.loading){
        f.loading=false;liveNote.textContent="Ready · Lower hands between signs";
        updateControls();return;
      }
      if(m.sign){
        f.items.push(m);drawWords(f);
        if(voiceMode.value==="word")liveSpeech(phrase([m]));
      }
      if(m.status!=="Ready"||Date.now()>(f.keep||0))liveNote.textContent=m.status;
      if(m.sign)f.keep=Date.now()+1300;
      if(m.done){complete(f);return;}
      if(finalizing){f.timeout=setTimeout(()=>lost(f),8000);return;}
      f.pending=Math.max(0, f.pending-1);
      if(f.pending) f.timeout=setTimeout(()=>lost(f),15000);
    };
  }catch{lost(f);}
}
function beginFeed(capture){
  const f=feed;
  if(!f||f.failed)return;
  f.pending=0;f.capture=capture;f.start=performance.now();
  f.canvas.width=Math.min(640,ui.preview.videoWidth);
  f.canvas.height=Math.round(f.canvas.width*ui.preview.videoHeight/ui.preview.videoWidth);
  pump(f);
}
function pump(f){
  if(feed!==f||f.failed||f.capture.state!=="recording")return;
  try{
    // Keep several frames in flight while bounding the processing backlog.
    if(f.pending>=8 || f.ws.bufferedAmount>500000){
      f.next=setTimeout(()=>pump(f),35);return;
    }
    f.sent=performance.now();
    f.canvas.getContext("2d").drawImage(ui.preview,0,0,f.canvas.width,f.canvas.height);
    f.canvas.toBlob(blob=>{
      if(feed!==f||f.failed||f.capture.state!=="recording")return;
      if(!blob||f.ws.readyState!==1)return lost(f);
      const stamp=new DataView(new ArrayBuffer(4));
      stamp.setUint32(0,Math.round(f.sent-f.start));
      f.ws.send(new Blob([stamp,blob]));
      if (++f.pending===1) f.timeout=setTimeout(()=>lost(f),15000);
      f.next=setTimeout(()=>pump(f),Math.max(0,67-(performance.now()-f.sent)));
    },"image/jpeg",.82);
  }catch{lost(f);}
}
function finishFeed(blob){
  const f=feed;
  let poster="";
  try{
    const c=document.createElement("canvas");
    c.width=ui.preview.videoWidth;c.height=ui.preview.videoHeight;
    c.getContext("2d").drawImage(ui.preview,0,0);
    poster=c.toDataURL("image/jpeg",.88);
  }catch{}
  feed=null;
  previewClip(blob,"Recorded video");
  if(poster)ui.preview.poster=poster;
  ui.preview.muted=true;
  if(!f)return analyzeRecording();
  feed=f;finalizing=true;drawWords(f);updateControls();
  ui.status.textContent="Checking the last sign…";
  clearTimeout(f.next);clearTimeout(f.timeout);
  if(f.failed||f.ws?.readyState!==1)return lost(f);
  f.timeout=setTimeout(()=>lost(f),8000);
  f.ws.send("finish");
}
async function analyzeRecording(){
  const id=revision;
  translating=true;
  updateControls();
  ui.status.textContent="Checking the full recording for signs…";
  try {
    if (!liveModel) await checkServer();
    if(id!==revision) return;
    const result=await translateClip(clip);
    if(id!==revision) return;
    applyResult(result);
    ui.status.textContent="Translated from the full recording";
    await finishSpeech(true);
  } catch(error) {
    if(id===revision){ui.status.textContent="Recording saved in preview";showError(error.message);}
  } finally {
    if(id===revision){translating=false;updateControls();}
  }
}
async function finishSpeech(recovered){
  const current=timeline;
  const enabled=voiceMode.value!=="off";
  ui["auto-speak"].checked=enabled && (recovered || voiceMode.value==="end");
  showCaption(Infinity);
  if(enabled) await prepareVoice(sentenceText);
  if(current!==timeline)return;
  if(ui["auto-speak"].checked)playVoice();
  startRender();
}
function complete(f){
  if(f!==feed)return;
  cancelFeed();
  ui.status.textContent="Recorded video · click to replay";
  if(!f.items.length && !f.edited)return analyzeRecording();
  if(!f.items.length){
    ui.status.textContent="Recording ready. No captions to display. Click the video to replay.";
    updateControls();return;
  }
  const sentence=phrase(f.items)+".";
  applyResult({details:f.items,signs:f.items.map(x=>x.sign),sentence});
  ui.note.textContent=(f.failed?"Partial live captions · ":"Live captions · ")+f.items.map(x=>x.sign+" "+Math.round(x.confidence*100)+"%").join(" · ");
  finishSpeech(false);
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
    });
    capture.addEventListener("stop", () => {
      if (request !== revision) return;
      if (chunks.length) {
        finishFeed(new Blob(chunks, { type: capture.mimeType || chunks[0].type }));
        return;
      }
      releaseSource();
      updateControls();
      showError("No video was recorded. Try recording a longer clip.");
    });
    capture.start();
    beginFeed(capture);
    const started = Date.now();
    ui.elapsed.textContent = "0:00";
    timer = setInterval(() => {
      const seconds = Math.floor((Date.now() - started) / 1000);
      ui.elapsed.textContent = Math.floor(seconds / 60) + ":" + String(seconds % 60).padStart(2, "0");
      if (seconds >= 40 && recorder?.state === "recording") recorder.stop();   // the server accepts up to 40 s
    }, 250);
    ui.status.textContent = "Recording in progress";
  } catch {
    recorder = null;
    showError("Couldn’t start recording. Try reopening your camera.");
  }
  updateControls();
}

// ---------------------------------------------------------------- captions, voice, replay
function makeTimeline() {
  const items = detections.map((d) => ({ sign: d.sign, start: d.start, end: d.end }));
  const lastEnd = items.length ? Math.max(...items.map((i) => i.end)) : 0;
  return { items, sentence: sentenceText, sentenceTime: lastEnd + 0.3 };
}

function captionAt(t) {
  if (!timeline) return { text: "", big: false };
  if (t >= timeline.sentenceTime) return { text: timeline.sentence, big: true };
  return { text: timeline.items.filter((i) => i.start <= t).map((i) => i.sign).join(" · "), big: false };
}

function showCaption(t) {
  const { text, big } = captionAt(t);
  ui.caption.textContent = text;
  if (text && !big) {
    const word = text.split(" · ").pop();
    const active = document.createElement("strong");
    active.style.color = "#87ffdc";
    active.textContent = word;
    ui.caption.replaceChildren(text.slice(0,-word.length),active);
  }
  ui.caption.classList.toggle("big", big);
  ui.caption.hidden = !text;
}

async function prepareVoice(text) {
  voiceBlob = null;
  if (voiceUrl) URL.revokeObjectURL(voiceUrl);
  voiceUrl = "";
  const current=timeline;
  if (!text) return;
  try {
    const response = await fetch("/record-voice", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    if (!response.ok) return;
    const data = await response.blob();
    if(current!==timeline) return;
    voiceBlob = data;
    voiceUrl = URL.createObjectURL(voiceBlob);
  } catch { /* the browser's own voice is used instead */ }
}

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
  const speech = new SpeechSynthesisUtterance(sentenceText);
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
  window.speechSynthesis.speak(speech);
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
    if(voiceAudio!==audio)return;
    voiceAudio=null;
    ui.status.textContent="Press Play audio to hear the sentence.";
    if (window.speechSynthesis) liveSpeech(sentenceText);
    ui.speak.textContent = "Play audio";
  });
}

function stopReplay() {
  cancelAnimationFrame(replayFrame);
  replayFrame = 0;
  if (voiceAudio) { voiceAudio.pause(); voiceAudio = null; }
  if (utterance) { window.speechSynthesis.cancel(); window.speechSynthesis.resume(); utterance = null; }
  ui.speak.textContent = "Play audio";
}

ui.preview.addEventListener("pause", () => {
  if (replayFrame && !ui.preview.ended && utterance) window.speechSynthesis?.pause();
});
ui.preview.addEventListener("playing", () => {
  if (replayFrame && utterance) window.speechSynthesis?.resume();
});
function attachMix() {
  if (!renderedBlob || uploadOutput) return;
  ui.preview.classList.remove("mirrored");
  uploadOutput = URL.createObjectURL(renderedBlob);
  ui.preview.removeAttribute("poster");
  ui.preview.src = uploadOutput;
  ui.preview.controls = true;
  ui.preview.muted = false;
  ui.caption.hidden = true;
}
function startReplay(withVoice) {
  if (!clip || !timeline) return;
  stopReplay();
  attachMix();
  ui.preview.muted = true;
  ui.preview.currentTime = 0;
  if (uploadOutput) {
    ui.preview.muted = !withVoice;
    ui.preview.play().catch(() => {ui.feedback.textContent="Press play to hear the translation.";});
    return;
  }
  let nextWord = 0;
  const wordReplay = withVoice;
  let voiceStarted = !withVoice;
  const finishVoice = () => {
    voiceStarted = true;
    if (wordReplay && window.speechSynthesis) liveSpeech(timeline.sentence);
    else playVoice();
  };
  const tick = () => {
    showCaption(ui.preview.currentTime);
    if (wordReplay && !ui.preview.paused) {
      while (nextWord < timeline.items.length && timeline.items[nextWord].start <= ui.preview.currentTime) {
        liveSpeech(spokenSign(timeline.items[nextWord++]));
      }
    }
    if (!voiceStarted && ui.preview.currentTime >= timeline.sentenceTime) {
      finishVoice();
    }
    if (ui.preview.ended) {
      showCaption(Infinity);
      if (!voiceStarted) finishVoice();
      replayFrame = 0;
      return;
    }
    replayFrame = requestAnimationFrame(tick);
  };
  Promise.resolve(ui.preview.play())
    .then(() => { replayFrame = requestAnimationFrame(tick); })
    .catch(() => { showCaption(Infinity); if (withVoice) playVoice(); });
}

// ---------------------------------------------------------------- the captioned video (Save / Share)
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
  ctx.font = `600 ${size}px "Inter", system-ui, sans-serif`;
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  const lines = wrapLines(ctx, text, width * 0.86);
  const lineHeight = size * 1.25, padX = size * 0.8, padY = size * 0.5;
  const boxW = Math.max(...lines.map((l) => ctx.measureText(l).width)) + padX * 2;
  const boxH = lines.length * lineHeight + padY * 2;
  const x = (width - boxW) / 2, y = height - boxH - height * 0.07;
  ctx.fillStyle = "rgba(20, 16, 45, 0.78)";
  ctx.beginPath();
  if (ctx.roundRect) ctx.roundRect(x, y, boxW, boxH, size * 0.4); else ctx.rect(x, y, boxW, boxH);
  ctx.fill();
  ctx.fillStyle = "#ffffff";
  lines.forEach((l, i) => ctx.fillText(l, width / 2, y + padY + i * lineHeight + (lineHeight - size) / 2));
}

function pickRecorderType() {
  const options = ["video/mp4;codecs=avc1.42E01E,mp4a.40.2", "video/mp4", "video/webm;codecs=vp9,opus", "video/webm;codecs=vp8,opus", "video/webm"];
  return options.find((type) => window.MediaRecorder?.isTypeSupported?.(type)) || "";
}

let uploadOutput = "";
function invalidateRender() {
  if (uploadOutput) {
    ui.preview.controls = mode === "upload";
    URL.revokeObjectURL(uploadOutput);
    uploadOutput = "";
    if (previewUrl) ui.preview.src = previewUrl;
  }
  renderToken += 1;
  renderedBlob = null;
  renderPromise = null;
}

// Plays the clip into a canvas, draws the captions on every frame, mixes in the voice and records the result.
// The saved video is NOT mirrored, so the signs look the way a viewer expects. Returns a Blob (or null if cancelled).
async function renderCaptioned(token, words) {
  if (typeof MediaRecorder === "undefined" || typeof HTMLCanvasElement === "undefined" || !HTMLCanvasElement.prototype.captureStream) {
    throw new Error("Your browser can’t create the video. Try Chrome, Edge or Safari on a computer.");
  }
  const request = revision;
  const cancelled = () => request !== revision || token !== renderToken;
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

  const wordSources = [];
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
      let freeAt = 0;
      for (const word of words) {
        const source = audioCtx.createBufferSource();
        source.buffer = await audioCtx.decodeAudioData(await word.blob.arrayBuffer());
        source.connect(destination);
        const at = Math.max(freeAt, word.start);
        wordSources.push({source, at});
        freeAt = at + source.buffer.duration + 0.04;
      }
      if (cancelled()) { audioCtx.close(); return null; }
      timeline.sentenceTime = Math.max(timeline.sentenceTime, freeAt);
      destination.stream.getAudioTracks().forEach((track) => out.addTrack(track));
    } catch {
      audioCtx?.close();
      throw Error("Audio could not be added. Try Edge or Chrome.");

    }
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
    const origin = audioCtx.currentTime - video.currentTime;
    for (const {source,at} of wordSources) source.start(Math.max(0,origin+at));
    voiceSource.start(origin + timeline.sentenceTime);
  }
  let endedAt = 0, lastTime = 0;
  await new Promise((resolve) => {
    const tick = () => {
      if (cancelled()) { resolve(); return; }
      if (video.ended && !endedAt) endedAt = performance.now();
      lastTime = Math.max(lastTime, video.currentTime);
      const hold = endedAt ? (performance.now() - endedAt) / 1000 : 0;
      const { text, big } = captionAt(endedAt ? lastTime + hold : video.currentTime);
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      drawCaption(ctx, canvas.width, canvas.height, text, big);
      const needed = Math.max(2.5, timeline.sentenceTime + voiceSeconds - lastTime + 0.8);
      if (endedAt && hold >= needed) { resolve(); return; }
      requestAnimationFrame(tick);
    };
    tick();
  });
  video.pause();
  if (encoder.state !== "inactive") encoder.stop();
  await stopped;
  out.getTracks().forEach((track) => track.stop());
  if (audioCtx) audioCtx.close();
  if (cancelled()) return null;
  return new Blob(chunks, { type: encoder.mimeType || type || "video/webm" });
}

function startRender() {
  const token = ++renderToken;
  renderedBlob = null;
  ui.feedback.textContent = "Preparing your captioned video in the background… keep this tab open.";
  const needsVoice = mode==="upload" || voiceMode.value!=="off";
  renderPromise = (async () => {
    if(needsVoice && !voiceBlob){
      const r=await fetch("/record-voice",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({text:sentenceText})});
      if(!r.ok)throw Error("No server English voice available. Check installed speech voices or select Off before recording for a silent export.");
      const wav=await r.blob();
      if(token!==renderToken)return null;
      voiceBlob=wav;
      voiceUrl=URL.createObjectURL(wav);
    }
    if(token!==renderToken)return null;
    const words = [];
    if (needsVoice) {
      const cache = new Map();
      for (const item of timeline.items) {
        const text = spokenSign(item);
        if (!cache.has(text)) {
          const response = await fetch("/record-voice", {method:"POST",
            headers:{"Content-Type":"application/json"}, body:JSON.stringify({text})});
          if (!response.ok) throw Error("Could not create word audio for export.");
          cache.set(text, await response.blob());
        }
        if (token !== renderToken) return null;
        words.push({start:item.start, blob:cache.get(text)});
      }
    }
    return renderCaptioned(token, words);
  })()
    .then((blob) => {
      if (token !== renderToken || !blob) return null;
      renderedBlob = blob;
      if (!replayFrame && ui.preview.paused) attachMix();
      ui.feedback.textContent = "Your captioned video is ready. Save or Share it.";
      return blob;
    })
    .catch((error) => {
      if (token === renderToken) ui.feedback.textContent = "Couldn’t prepare the video. " + (error?.message || "Try again.");
      return null;
    });
}

function downloadBlob(blob) {
  const extension = blob.type.includes("mp4") ? "mp4" : "webm";
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = "sign2sentence-captioned." + extension;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(link.href), 60000);
  ui.feedback.textContent = extension === "mp4"
    ? "Your video was saved."
    : "Your video was saved as WebM. If a social app doesn’t accept WebM, convert it to MP4 with a free converter.";
}

async function saveVideo() {
  if (!timeline) return;
  if (!renderedBlob) {
    ui.feedback.textContent = "Preparing your video… it will download as soon as it is ready.";
    if (!renderPromise) startRender();
    await renderPromise;
    if (!renderedBlob) return;
  }
  downloadBlob(renderedBlob);
}

function sharePageText() {
  return `${sentenceText} — made with Sign2Sentence`;
}

function openShareMenu() {
  const text = encodeURIComponent(sharePageText());
  ui["share-whatsapp"].href = "https://wa.me/?text=" + text;
  ui["share-x"].href = "https://twitter.com/intent/tweet?text=" + text;
  ui["share-mail"].href = "mailto:?subject=" + encodeURIComponent("Sign2Sentence translation") + "&body=" + text;
  ui["share-menu"].hidden = !ui["share-menu"].hidden;
}

async function shareVideo() {
  if (!timeline) return;
  if (!renderedBlob) {
    ui.feedback.textContent = "Your video is still being prepared. Press Share again in a few seconds.";
    if (!renderPromise) startRender();
    return;
  }
  const extension = renderedBlob.type.includes("mp4") ? "mp4" : "webm";
  const file = new File([renderedBlob], "sign2sentence." + extension, { type: renderedBlob.type });
  if (navigator.canShare?.({ files: [file] })) {      // phones and some browsers: opens the share sheet with the video attached
    try {
      await navigator.share({ files: [file], title: "Sign2Sentence", text: sharePageText() });
      return;
    } catch (error) {
      if (error?.name === "AbortError") return;
    }
  }
  openShareMenu();                                    // computers: share the sentence, or save the video first
}

// ---------------------------------------------------------------- showing and editing a result
function renderChips() {
  closeAltMenu();
  ui.signs.replaceChildren(...detections.map((d, index) => {
    const wrap = h("li", "chip-wrap");
    const options = [...new Set([d.first, ...d.alternatives, ...(mode==="upload" && !d.alternatives.length ? [null] : [])].filter((s) => s && s !== d.sign))];
    const chip = h("button", "chip" + (d.sign !== d.first ? " changed" : ""), displayName(d.sign) + (options.length || mode==="upload" ? " ▾" : ""));
    chip.type = "button";
    if (d.sign !== d.first) chip.title = `The model’s first guess was ${displayName(d.first)}.`;
    if (options.length || mode==="upload") chip.addEventListener("click", () => toggleAltMenu(wrap, index, options));
    wrap.append(chip);
    return wrap;
  }));
}

function toggleAltMenu(wrap, index, options) {
  const same = altMenu && altMenu.parentNode === wrap;
  closeAltMenu();
  if (same) return;
  const menu = h("div", "alt-menu");
  menu.append(h("p", "", "Did you mean…"));
  for (const option of options) {
    const button = h("button", "", displayName(option));
    button.type = "button";
    button.addEventListener("click", (event) => {
      event.stopPropagation();
      closeAltMenu();
      chooseSign(index, option);
    });
    menu.append(button);
  }
  if (mode === "upload") {
    const select = document.createElement("select");
    select.setAttribute("aria-label","Choose another sign");
    select.add(new Option("All signs…", ""));
    for (const sign of [...new Set(["ME", ...allSigns.sort()])]) select.add(new Option(displayName(sign),sign));
    select.onchange = () => { if (select.value) { closeAltMenu(); chooseSign(index,select.value); } };
    menu.append(select);
  }
  wrap.append(menu);
  altMenu = menu;
}

function refreshResult() {
  renderChips();
  ui.sentence.textContent = sentenceText;
  timeline = makeTimeline();
  updateControls();
}

function showFinal() {
  ui.preview.muted = true;
  showCaption(Infinity);                         // the sentence appears on the video right away ...
  if (mode === "upload") {
    ui.preview.pause();
    ui.preview.controls = false;
    if (ui["auto-speak"].checked) playVoice();
    return;
  }
  if (ui["auto-speak"].checked) playVoice();     // ... and is spoken right away
}

function applyResult(result) {
  detections = result.details?.length
    ? result.details.map((d) => ({
      sign: d.sign, first: d.model_first_guess || d.sign,
      alternatives: (d.alternatives || []).map((a) => a.sign), start: d.start, end: d.end,
    }))
    : result.signs.map((sign, i) => ({ sign, first: sign, alternatives: [], start: i * 0.8, end: i * 0.8 + 0.7 }));
  sentenceText = result.sentence.replace(/^Hello (I |you |we )/i,"Hello, $1");
  let note = liveModel
    ? `Live model · analyzed in ${result.processing_seconds ?? "?"} s`
    : "Demo Mode · sample sentence, not based on your video";
  if (practiceTarget && liveModel) {
    const heard = detections.map((d) => d.sign);
    note = heard.includes(practiceTarget)
      ? `✓ Recognized ${displayName(practiceTarget)}`
      : `✗ Expected ${displayName(practiceTarget)}, the model saw: ${heard.map(displayName).join(", ")}`;
  }
  ui.note.textContent = note;
  ui["feedback-box"].hidden = !liveModel;
  ui["fb-thanks"].textContent = "";
  ui.result.hidden = false;
  refreshResult();
}

async function sendFeedback(correct) {
  if (!liveModel || !detections.length) return;
  try {
    await fetch(API_URL + "/feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ correct, predicted: detections.map((d) => d.first), final: detections.map((d) => d.sign) }),
    });
  } catch { /* feedback is optional */ }
}

async function chooseSign(index, sign) {
  const request = ++revision;
  ui.preview.pause();
  invalidateRender();
  detections[index].sign = sign;
  sendFeedback(false);                      // the user corrected a sign: remember what the model got wrong
  ui.status.textContent = "Updating the sentence…";
  stopReplay();
  const composed = await composeSentence(detections.map((d) => d.sign));
  if (request !== revision) return;
  sentenceText = composed.sentence.replace(/^Hello (I |you |we )/i,"Hello, $1");
  invalidateRender();
  refreshResult();
  if(mode==="record"){
    if(voiceUrl)URL.revokeObjectURL(voiceUrl);
    voiceUrl="";voiceBlob=null;
  }else await prepareVoice(sentenceText);
  if (request !== revision) return;
  ui.status.textContent = clip?.name || "Recorded video";
  showFinal();
  startRender();
}

// ---------------------------------------------------------------- events
ui.help.addEventListener("click", () => ui.guide.showModal());
ui["camera-guide-btn"].addEventListener("click", () => ui["camera-guide"].showModal());
ui["fb-yes"].addEventListener("click", () => {
  sendFeedback(true);
  ui["fb-thanks"].textContent = "Thank you!";
});
ui["fb-no"].addEventListener("click", () => {
  sendFeedback(false);
  ui["fb-thanks"].textContent = "Thanks. Tap a detected sign above to pick the right one.";
});
ui["practice-stop"].addEventListener("click", stopPractice);
ui["sign-search"].addEventListener("input", renderSignList);
ui["tab-upload"].addEventListener("click", () => { if (mode !== "upload") selectMode("upload"); });
ui["tab-record"].addEventListener("click", () => { if (mode !== "record") selectMode("record"); });
ui["stage-action"].addEventListener("click", () => (mode === "upload" ? ui.file.click() : openCamera()));
ui.placeholder.addEventListener("click", (event) => {
  if (mode === "upload" && event.target !== ui["stage-action"]) ui.file.click();
});
ui.replace.addEventListener("click", () => (mode === "upload" ? ui.file.click() : openCamera()));
ui["cancel-camera"].addEventListener("click", () => {
  selectMode("record");
  ui["stage-action"].focus();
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
});
ui.preview.addEventListener("click", () => {       // recorded clips have no native controls: click to play / pause
  if (!clip || ui.preview.controls) return;
  if (ui.preview.paused && timeline && !replayFrame) startReplay(mode==="upload" || voiceMode.value!=="off");
  else if (ui.preview.paused) ui.preview.play(); else ui.preview.pause();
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
  if (mode !== "upload" || !clip || previewPending || translating) return;
  const request = revision;
  translating = true;
  showError();
  stopReplay();
  invalidateRender();
  ui.status.textContent = liveModel ? "Analyzing your video… this can take up to 30 seconds." : "Preparing sample translation…";
  updateControls();
  try {
    const result = await translateClip(clip);
    if (request !== revision) return;
    applyResult(result);
    ui.stage.scrollIntoView({ block: "center", behavior: "smooth" });   // the result belongs ON the video
    ui.status.textContent = "Preparing the voice…";
    await prepareVoice(sentenceText);
    if (request !== revision) return;
    showFinal();
    startRender();                                                       // prepare Save / Share in the background
  } catch (error) {
    if (request === revision) showError(error?.message || "Couldn’t translate the video. Try again.");
  } finally {
    if (request === revision) {
      translating = false;
      ui.status.textContent = clip?.name || "Recorded video";
      updateControls();
    }
  }
});

ui.copy.addEventListener("click", async () => {
  const request = revision;
  try {
    await navigator.clipboard.writeText(sentenceText);
    if (request === revision) ui.feedback.textContent = "Copied to clipboard.";
  } catch {
    if (request === revision) ui.feedback.textContent = "Couldn’t copy automatically. Select the sentence to copy it.";
  }
});
ui["share-copy"].addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(sentenceText);
    ui.feedback.textContent = "Sentence copied to the clipboard.";
  } catch {
    ui.feedback.textContent = "Couldn’t copy automatically. Select the sentence to copy it.";
  }
  ui["share-menu"].hidden = true;
});
ui.speak.addEventListener("click", () => {
  if (replayFrame || !ui.preview.paused) { ui.preview.pause(); stopReplay(); playVoice(); return; }
  if (voiceAudio) { voiceAudio.pause(); voiceAudio = null; ui.speak.textContent = "Play audio"; return; }
  if (utterance) { speakWithBrowser(); return; }       // second press stops the browser voice
  playVoice();
});
ui.replay.addEventListener("click", () => startReplay(true));
ui.save.addEventListener("click", saveVideo);
ui.share.addEventListener("click", shareVideo);
document.addEventListener("click", (event) => {       // close pop-up menus when clicking elsewhere
  const target = event.target;
  if (!target?.closest?.(".share-wrap")) ui["share-menu"].hidden = true;
  if (!target?.closest?.(".chip-wrap")) closeAltMenu();
});
window.addEventListener("pagehide", () => selectMode("upload"));

selectMode("upload");
checkServer();
const compact = matchMedia("(max-width:62rem)");
const expand = document.getElementById("expand");
function practiceVisibility(open) {
  expand.hidden = !compact.matches;
  document.getElementById("practice-list").hidden = !open;
  expand.setAttribute("aria-expanded",String(open));
  expand.textContent = open ? "Hide" : "Show";
}
expand.onclick = () => practiceVisibility(expand.getAttribute("aria-expanded") !== "true");
compact.addEventListener("change", () => practiceVisibility(!compact.matches));
practiceVisibility(!compact.matches);
document.getElementById("privacy-open").onclick = () => document.getElementById("privacy").showModal();
