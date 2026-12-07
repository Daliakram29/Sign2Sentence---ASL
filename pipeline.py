# ============================================================
# pipeline.py - an uploaded video  ->  signs  ->  English sentence
#
# Used by api_server.py (the web demo). Steps:
#   1. MediaPipe tracks hands + body on every frame of the video
#   2. The video is cut into signs wherever the hands go down / out of view
#   3. The recognizer classifies each piece (top-5 guesses)
#   4. The sentence builder turns the signs into an English sentence
# Needs recognizer.pt (or MODEL_PATH), live_demo.py, train_recognizer.py,
# extract_landmarks.py and sentence_and_voice.py in the same folder.
# ============================================================
import time

import numpy as np

MAX_SECONDS = 40          # longer videos are rejected (protects a small server)
MAX_SIDE = 640            # frames are shrunk to this size before tracking (faster)


# ------------------------------------------------------------ cutting a video into signs
def find_signs(times, left, right, rest_y=0.85, hold=0.7, min_active=0.3, pad=0.3, max_len=8.0):
    """Return a list of (first_frame, last_frame) pieces, one per sign.

    A frame is 'active' when a hand is visible and above the resting line at the bottom of
    the picture. Active stretches closer than `hold` seconds are one sign; stretches shorter
    than `min_active` seconds are ignored; each piece gets `pad` seconds of margin.
    """
    n = len(times)
    if n == 0:
        return []
    active = (left.any(1) & (left[:, 1] < rest_y)) | (right.any(1) & (right[:, 1] < rest_y))
    runs, start = [], None
    for k in range(n):
        if active[k] and start is None:
            start = k
        elif not active[k] and start is not None:
            runs.append([start, k - 1])
            start = None
    if start is not None:
        runs.append([start, n - 1])

    merged = []
    for r in runs:
        if merged and times[r[0]] - times[merged[-1][1]] < hold:
            merged[-1][1] = r[1]
        else:
            merged.append(r)

    pieces = []
    for s, e in merged:
        if times[e] - times[s] < min_active:
            continue
        s2, e2 = s, e
        while s2 > 0 and times[s] - times[s2 - 1] < pad:
            s2 -= 1
        while e2 < n - 1 and times[e2 + 1] - times[e] < pad:
            e2 += 1
        while times[e2] - times[s2] > max_len:        # a very long stretch: cut it into pieces
            cut = s2
            while cut < e2 and times[cut] - times[s2] < max_len:
                cut += 1
            pieces.append((s2, cut - 1))
            s2 = cut
        pieces.append((s2, e2))
    return pieces


# ------------------------------------------------------------ tracking
def track_video(path):
    """Run MediaPipe on every frame. Returns a dict of arrays plus the time of each frame (seconds)."""
    import cv2
    import mediapipe as mp
    import extract_landmarks as ex

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError("The video could not be opened. Try an MP4 or WebM file.")
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps_ok = 1.0 < fps <= 120.0
    hand, pose, _ = ex.make_landmarkers(use_face=False)
    L, R, P, T = [], [], [], []
    last_ms, i = -1, 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if fps_ok:
                ms = i * 1000.0 / fps
            else:                                     # webcam recordings often carry no frame rate
                ms = cap.get(cv2.CAP_PROP_POS_MSEC) or i * 1000.0 / 30.0
            ts = max(int(ms), last_ms + 1)
            last_ms = ts
            if T and ts / 1000.0 > MAX_SECONDS:
                raise ValueError(f"The video is longer than {MAX_SECONDS} seconds. Please use a shorter clip.")
            h, w = frame.shape[:2]
            if max(h, w) > MAX_SIDE:
                s = MAX_SIDE / max(h, w)
                frame = cv2.resize(frame, (int(w * s), int(h * s)))
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            left, right = ex.hand_vec(hand.detect_for_video(img, ts))
            L.append(left)
            R.append(right)
            P.append(ex.pose_vec(pose.detect_for_video(img, ts)))
            T.append(ts / 1000.0)
            i += 1
    finally:
        cap.release()
        hand.close()
        pose.close()
    if not T:
        raise ValueError("The video has no frames.")
    return {"left": np.stack(L), "right": np.stack(R), "pose": np.stack(P), "times": np.array(T)}


# ------------------------------------------------------------ the whole thing
def translate_video(path, net, bundle, sentence_fn=None):
    import live_demo as ld
    t0 = time.time()
    d = track_video(path)
    pieces = find_signs(d["times"], d["left"], d["right"])
    details, candidates = [], []
    for s, e in pieces:
        seg = {k: d[k][s:e + 1] for k in ("left", "right", "pose")}
        if int((seg["left"].any(1) | seg["right"].any(1)).sum()) < 5:
            continue
        guesses = ld.classify(net, bundle, seg)
        if not guesses:
            continue
        candidates.append(guesses[:3])
        details.append({
            "sign": guesses[0][0],
            "model_first_guess": guesses[0][0],
            "confidence": round(guesses[0][1], 3),
            "alternatives": [{"sign": g, "confidence": round(p, 3)} for g, p in guesses[1:3]],
            "start": round(float(d["times"][s]), 2),
            "end": round(float(d["times"][e]), 2),
        })
    sentence, method, signs = "", "none", []
    if candidates:
        if sentence_fn is None:
            from sentence_and_voice import build_sentence_ex as sentence_fn
        res = sentence_fn(candidates)
        signs, sentence, method = res["signs"], res["sentence"], res["method"]
        for item, chosen in zip(details, signs):
            item["sign"] = chosen                      # the language model may correct the first guess
    return {
        "signs": signs,
        "sentence": sentence,
        "sentence_method": method,
        "details": details,
        "video_seconds": round(float(d["times"][-1]), 1),
        "processing_seconds": round(time.time() - t0, 1),
    }