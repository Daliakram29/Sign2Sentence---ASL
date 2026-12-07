# ============================================================
# live_demo.py  -  webcam -> sign -> sentence -> voice
#
# Files needed in the same folder:
#   recognizer.pt, train_recognizer.py, extract_landmarks.py, sentence_and_voice.py
# Install:  pip install mediapipe opencv-python torch numpy pandas requests gTTS
#
# STEP 1 (no webcam needed) - check the model works in this pipeline:
#   python live_demo.py --selftest 100        (needs data/manifest.csv + data/landmarks)
# STEP 2 - live:
#   python live_demo.py
#
# Keys in the live window:
#   SPACE      start recording a sign / press again to stop and recognize it
#   1 2 3      replace the last sign with the 2nd / 3rd best guess
#   BACKSPACE  delete last sign        C  clear all
#   ENTER      make the sentence and speak it        Q or ESC  quit
#
# If signs are recognized badly, try:  python live_demo.py --mirror
# (the training videos may be mirrored relative to your webcam)
# ============================================================
import argparse
import os
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import train_recognizer as tr
from sentence_and_voice import build_sentence, speak


# Must match the Net defined inside train_recognizer.py
class Net(nn.Module):
    def __init__(self, d_in, n_cls, h=128, p=0.3):
        super().__init__()
        self.c1 = nn.Conv1d(d_in, h, 5, padding=2)
        self.b1 = nn.BatchNorm1d(h)
        self.c2 = nn.Conv1d(h, h, 5, padding=2)
        self.b2 = nn.BatchNorm1d(h)
        self.gru = nn.GRU(h, h, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(p)
        self.fc = nn.Linear(4 * h, n_cls)

    def forward(self, x):
        z = x.transpose(1, 2)
        z = self.drop(F.relu(self.b1(self.c1(z))))
        z = F.relu(self.b2(self.c2(z)))
        z = z.transpose(1, 2)
        z, _ = self.gru(z)
        z = torch.cat([z.mean(1), z.max(1).values], dim=1)
        return self.fc(self.drop(z))


class Ensemble(nn.Module):
    """Averages the predictions of several models (output is log-probabilities)."""
    def __init__(self, nets):
        super().__init__()
        self.nets = nn.ModuleList(nets)

    def forward(self, x):
        probs = torch.stack([F.softmax(n(x), 1) for n in self.nets]).mean(0)
        return torch.log(probs + 1e-9)


def load_model(path):
    b = torch.load(path, map_location="cpu", weights_only=False)
    states = b["state_dicts"] if "state_dicts" in b else [b["state_dict"]]   # new files hold several models
    nets = []
    for sd in states:
        n = Net(b["d_in"], len(b["labels"]), h=b.get("hidden", 128))
        n.load_state_dict(sd)
        n.eval()
        nets.append(n)
    net = nets[0] if len(nets) == 1 else Ensemble(nets)
    net.eval()
    return net, b


def classify(net, bundle, d):
    """d: dict with 'left','right','pose' arrays (T,63),(T,63),(T,99). Returns top-5 list."""
    feat = tr.video_features(d)
    if len(feat) < 6:
        return None
    x = tr.add_delta(tr.resample(feat, bundle["t_out"]))
    x = (x - bundle["mean"]) / bundle["std"]
    with torch.no_grad():
        logits = net(torch.tensor(x[None], dtype=torch.float32))
        p = F.softmax(logits, 1)[0].numpy()
    idx = p.argsort()[::-1][:5]
    return [(bundle["labels"][i], float(p[i])) for i in idx]


# ------------------------------------------------------------ self test
def selftest(net, bundle, n):
    import pandas as pd
    m = pd.read_csv("data/manifest.csv")
    m = m[m["split"] == "test"].sample(min(n, (m["split"] == "test").sum()), random_state=1)
    ok1 = ok3 = 0
    for r in m.itertuples():
        stem = os.path.splitext(r.video_file)[0]
        d = dict(np.load(f"data/landmarks/{stem}.npz"))
        res = classify(net, bundle, d)
        names = [x[0] for x in res]
        ok1 += names[0] == r.label
        ok3 += r.label in names[:3]
    print(f"Self-test on {len(m)} test videos: top-1 {ok1/len(m)*100:.1f}%  top-3 {ok3/len(m)*100:.1f}%")
    print("Expect roughly 70-80% top-1 (the training run got 76.4% on the full test set).")


# ------------------------------------------------------------ live
class Tracker:
    def __init__(self):
        import extract_landmarks as ex
        import mediapipe as mp
        self.ex, self.mp = ex, mp
        ex.ensure_models()
        self.hand, self.pose, _ = ex.make_landmarkers(use_face=False)
        self.t0, self.last = time.time(), -1

    def process(self, bgr):
        import cv2
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        ts = max(int((time.time() - self.t0) * 1000), self.last + 1)
        self.last = ts
        left, right = self.ex.hand_vec(self.hand.detect_for_video(img, ts))
        pose = self.ex.pose_vec(self.pose.detect_for_video(img, ts))
        return left, right, pose


def play(path):
    """Play the audio inside the program (no player window)."""
    from sentence_and_voice import play_audio
    play_audio(path)


def save_clip(frames, fps, label):
    import cv2
    folder = os.path.join("my_clips", label)
    os.makedirs(folder, exist_ok=True)
    n = len([f for f in os.listdir(folder) if f.endswith(".mp4")]) + 1
    path = os.path.join(folder, f"clip_{n:02d}.mp4")
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), max(fps, 5.0), (w, h))
    for f in frames:
        vw.write(f)
    vw.release()
    return path


def track_frames(frames, fps):
    """Run MediaPipe on the recorded frames, in order, at full speed (same as the offline check)."""
    import cv2
    import mediapipe as mp
    import extract_landmarks as ex
    hand, pose, _ = ex.make_landmarkers(use_face=False)
    L, R, P = [], [], []
    try:
        for i, frame in enumerate(frames):
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts = int(i * 1000 / fps)
            left, right = ex.hand_vec(hand.detect_for_video(img, ts))
            L.append(left)
            R.append(right)
            P.append(ex.pose_vec(pose.detect_for_video(img, ts)))
    finally:
        hand.close()
        pose.close()
    return {"left": np.stack(L), "right": np.stack(R), "pose": np.stack(P)}


def run_live(net, bundle, camera, mirror, collect=None):
    """Record the raw camera picture while you sign (smooth, full speed); track + recognize AFTER you stop."""
    import cv2
    if collect:
        mirror = False                      # collect always saves the raw, unflipped camera picture
    else:
        import extract_landmarks as ex
        ex.ensure_models()
    saved, t_start = 0, 0.0
    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        raise SystemExit("Cannot open the webcam. Try --camera 1")

    recording, frames = False, []
    signs, cands, sentence, msg = [], [], "", "Press SPACE, do ONE sign, press SPACE again"

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if mirror:
            frame = cv2.flip(frame, 1)
        disp = frame.copy() if mirror else cv2.flip(frame, 1)   # selfie-style preview
        h, w = disp.shape[:2]

        if recording:
            frames.append(frame.copy())                          # only store frames while recording

        def put(text, y, color=(255, 255, 255), scale=0.7):
            cv2.putText(disp, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4)
            cv2.putText(disp, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)

        put("RECORDING - press SPACE to stop" if recording else "READY", 30,
            (0, 0, 255) if recording else (0, 255, 0))
        put(f"COLLECTING {collect}: {saved} saved" if collect else "Signs: " + " ".join(signs), 62)
        if cands:
            put("Guesses: " + "  ".join(f"{i+1}:{c[0]} {c[1]*100:.0f}%" for i, c in enumerate(cands[:3])), 94,
                (0, 255, 255), 0.6)
        if sentence:
            put(sentence, 126, (255, 200, 0))
        put(msg, h - 40, (200, 200, 200), 0.55)
        put("SPACE rec/stop | 1-3 fix | BKSP del | C clear | ENTER speak | ESC quit", h - 14, (200, 200, 200), 0.5)
        cv2.imshow("Sign2Sentence", disp)

        key = cv2.waitKey(1) & 0xFF
        if 65 <= key <= 90:
            key += 32                               # treat capital letters like small ones (Caps Lock)
        if key in (ord("q"), 27):
            break
        if cv2.getWindowProperty("Sign2Sentence", cv2.WND_PROP_VISIBLE) < 1:
            break                                   # window closed with the X button
        if recording and time.time() - t_start > 10:
            key = ord(" ")                          # auto-stop after 10 seconds

        if key == ord(" "):
            if not recording:
                recording, frames, msg = True, [], "Recording ..."
                t_start = time.time()
            else:
                recording = False
                fps = len(frames) / max(time.time() - t_start, 0.1)
                if len(frames) < 8:
                    msg = "Too short - try again"
                elif collect:
                    path = save_clip(frames, fps, collect)
                    saved += 1
                    msg = f"Saved {path}. SPACE for the next clip, ESC when done."
                else:
                    put("Processing ... please wait", h // 2, (0, 255, 255), 0.9)
                    cv2.imshow("Sign2Sentence", disp)
                    cv2.waitKey(1)
                    d = track_frames(frames, fps)
                    seen = int((d["left"].any(1) | d["right"].any(1)).sum())
                    pct = seen / len(frames) * 100
                    res = classify(net, bundle, d) if seen >= 5 else None
                    if res is None:
                        msg = "No hands seen - make sure you and your hands are in view, then try again"
                    else:
                        cands = res
                        signs.append(res[0][0])
                        if res[0][1] < 0.30:
                            msg = f"NOT SURE: {res[0][0]} ({res[0][1]*100:.0f}%). Press 1-3 for another guess, or BACKSPACE."
                        else:
                            msg = f"Added {res[0][0]} ({res[0][1]*100:.0f}%), hands seen {pct:.0f}%. Press 1-3 to change."
                frames = []                          # free memory
        elif key in (ord("1"), ord("2"), ord("3")) and cands and signs:
            signs[-1] = cands[key - ord("1")][0]
            msg = f"Changed last sign to {signs[-1]}"
        elif key == 8 and signs:
            msg = f"Removed {signs.pop()}"
        elif key == ord("c"):
            signs, cands, sentence, msg = [], [], "", "Cleared"
        elif key == 13 and signs:
            sentence, how = build_sentence(signs)
            msg = f"Sentence made by {how}"
            print(f"Signs: {' '.join(signs)}  ->  {sentence}")
            play(speak(sentence))

    cap.release()
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="recognizer.pt")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--mirror", action="store_true")
    ap.add_argument("--collect", default=None, metavar="SIGN",
                    help="record clips of one sign (e.g. --collect HELLO) into my_clips/SIGN/")
    ap.add_argument("--selftest", type=int, default=0, help="check the model on N saved test videos")
    args = ap.parse_args()

    net, bundle = load_model(args.model)
    print(f"Loaded model with {len(bundle['labels'])} signs")
    if args.selftest:
        selftest(net, bundle, args.selftest)
        return
    run_live(net, bundle, args.camera, args.mirror, args.collect)


if __name__ == "__main__":
    main()
