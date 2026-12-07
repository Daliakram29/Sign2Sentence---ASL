# ============================================================
# eval_my_clips.py - tests the recognizer on YOUR recorded clips
#
# Clips come from:  python live_demo.py --collect HELLO   (-> my_clips/HELLO/clip_01.mp4 ...)
# Run:              python eval_my_clips.py
#
# Every clip is processed at full frame rate, twice:
#   normal  = the camera picture as it is
#   flipped = picture mirrored left-right (what --mirror does)
# and the results are compared, so we can see objectively what helps.
# ============================================================
import glob
import os
import sys

import cv2
import mediapipe as mp
import numpy as np

import extract_landmarks as ex
from live_demo import classify, load_model


def landmarks_from_video(path, flip):
    hand, pose, _ = ex.make_landmarkers(use_face=False)
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    L, R, P = [], [], []
    i = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if flip:
                frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts = int(i * 1000 / fps)
            left, right = ex.hand_vec(hand.detect_for_video(img, ts))
            L.append(left); R.append(right)
            P.append(ex.pose_vec(pose.detect_for_video(img, ts)))
            i += 1
    finally:
        cap.release()
        hand.close(); pose.close()
    if not L:
        return None
    return {"left": np.stack(L), "right": np.stack(R), "pose": np.stack(P)}, fps


def main():
    model_path = sys.argv[1] if len(sys.argv) > 1 else "recognizer.pt"
    net, bundle = load_model(model_path)
    ex.ensure_models()

    clips = sorted(glob.glob("my_clips/*/*.mp4"))
    if not clips:
        raise SystemExit("No clips found. Record some first: python live_demo.py --collect HELLO")

    stats = {}      # label -> {"n":, "normal":[top1,top3], "flipped":[top1,top3]}
    print(f"Processing {len(clips)} clips (a few seconds each) ...\n")
    for path in clips:
        label = os.path.basename(os.path.dirname(path)).upper()
        st = stats.setdefault(label, {"n": 0, "normal": [0, 0], "flipped": [0, 0], "hands": []})
        st["n"] += 1
        line = f"{label:<10} {os.path.basename(path)}"
        for mode in ("normal", "flipped"):
            out = landmarks_from_video(path, flip=(mode == "flipped"))
            if out is None:
                line += f" | {mode}: unreadable"
                continue
            d, fps = out
            seen = float((d["left"].any(1) | d["right"].any(1)).mean())
            if mode == "normal":
                st["hands"].append(seen)
                line += f" | {len(d['left'])} frames @ {fps:.0f}fps, hands in {seen*100:.0f}%"
            res = classify(net, bundle, d) if (d["left"].any() or d["right"].any()) else None
            if res is None:
                line += f" | {mode}: no hands"
                continue
            names = [r[0] for r in res]
            st[mode][0] += names[0] == label
            st[mode][1] += label in names[:3]
            line += f" | {mode}: {res[0][0]} {res[0][1]*100:.0f}%"
        print(line)

    print("\n================ SUMMARY (per sign) ================")
    print(f"{'sign':<10}{'clips':>6}   {'NORMAL top1/top3':>18}   {'FLIPPED top1/top3':>18}   hands seen")
    tot = {"n": 0, "normal": [0, 0], "flipped": [0, 0]}
    for label, st in sorted(stats.items()):
        n = st["n"]
        print(f"{label:<10}{n:>6}   {st['normal'][0]:>8}/{st['normal'][1]:<9}   "
              f"{st['flipped'][0]:>8}/{st['flipped'][1]:<9}   {np.mean(st['hands'])*100:.0f}%")
        tot["n"] += n
        for m in ("normal", "flipped"):
            for k in (0, 1):
                tot[m][k] += st[m][k]
    n = tot["n"]
    print(f"\nTOTAL {n} clips")
    print(f"  normal : top-1 {tot['normal'][0]/n*100:.0f}%   top-3 {tot['normal'][1]/n*100:.0f}%")
    print(f"  flipped: top-1 {tot['flipped'][0]/n*100:.0f}%   top-3 {tot['flipped'][1]/n*100:.0f}%")
    print("\n(The model scored 77% top-1 / 87% top-3 on the official test videos.)")


if __name__ == "__main__":
    main()
