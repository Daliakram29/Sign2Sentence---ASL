# ============================================================
# extract_landmarks.py   (new project: sign recognition, ASL Citizen)
#
# What it does (safe to stop and re-run - it skips finished videos):
#   1. Picks only the videos of our 46 signs from the ASL Citizen CSVs
#   2. Extracts just those videos from ASL_Citizen.zip
#   3. Runs MediaPipe (hands + pose + face blendshapes) on each video
#   4. Saves one small .npz per video + data/manifest.csv
#
# Colab usage:
#   !pip install -q mediapipe opencv-python
#   !python extract_landmarks.py --limit 5     # quick test first!
#   !python extract_landmarks.py               # then the full run
#
# Raw landmarks are saved on purpose. Normalization is done later,
# in the training step, so we can change it without re-running MediaPipe.
# ============================================================
import argparse
import multiprocessing as mp_proc
import os
import re
import time
import urllib.request
import zipfile

import numpy as np
import pandas as pd

ZIP_PATH = "ASL_Citizen.zip"
ROOT = "ASL_Citizen"
VIDEO_DIR = f"{ROOT}/videos"
OUT_DIR = "data"
LM_DIR = f"{OUT_DIR}/landmarks"
MODEL_DIR = "models"

MODEL_URLS = {
    "hand_landmarker.task": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    "pose_landmarker_full.task": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task",
    "face_landmarker.task": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
}

# label -> ASL Citizen sign names that belong to it (numbers like WANT1/WANT2 are merged)
VOCAB = {
    "HELLO": ["HELLO"], "GOODBYE": ["BYE"], "THANK-YOU": ["THANKYOU"],
    "PLEASE": ["PLEASE"], "SORRY": ["SORRY"], "YES": ["YES"], "NO": ["NO"],
    "ME": ["ME"], "YOU": ["YOU"], "WE": ["WE"], "FRIEND": ["FRIEND"], "FAMILY": ["FAMILY"],
    "WHAT": ["WHAT"], "WHERE": ["WHERE"], "WHO": ["WHO"], "WHEN": ["WHEN"],
    "WHY": ["WHY"], "HOW": ["HOW"],
    "WANT": ["WANT"], "NEED": ["NEED"], "HELP": ["HELP"], "GO": ["GO"], "COME": ["COME"],
    "EAT": ["EAT"], "DRINK": ["DRINK"], "LIKE": ["LIKE"], "LOVE": ["LOVE"],
    "KNOW": ["KNOW"], "UNDERSTAND": ["UNDERSTAND"], "WORK": ["WORK"],
    "SLEEP": ["SLEEP"], "BUY": ["BUY"],
    "WATER": ["WATER"], "HOME": ["HOME"], "SCHOOL": ["SCHOOL"],
    "BATHROOM": ["BATHROOM", "TOILET"], "PHONE": ["PHONE"], "MONEY": ["MONEY"],
    "GOOD": ["GOOD"], "BAD": ["BAD"], "SICK": ["SICK"], "HAPPY": ["HAPPY"], "TIRED": ["TIRED"],
    "NOW": ["NOW"], "TODAY": ["TODAY"], "TOMORROW": ["TOMORROW"],
}
GLOSS_TO_LABEL = {g: label for label, gl in VOCAB.items() for g in gl}


def base_gloss(g):
    return re.sub(r"\s*\d+$", "", str(g).strip().upper())


def load_vocab_file(path):
    """CSV with columns label, glosses (several sign names separated by |) -> {sign name: label}."""
    df = pd.read_csv(path)
    mapping = {}
    for r in df.itertuples():
        for g in str(r.glosses).split("|"):
            mapping[g.strip().upper()] = r.label
    return mapping


# ---------------------------------------------------------------- step 1
def build_manifest(gloss_to_label=None):
    gloss_to_label = gloss_to_label or GLOSS_TO_LABEL
    rows = []
    for split in ["train", "val", "test"]:
        df = pd.read_csv(f"{ROOT}/splits/{split}.csv")
        for _, r in df.iterrows():
            label = gloss_to_label.get(base_gloss(r["Gloss"]))
            if label:
                rows.append({
                    "video_file": r["Video file"],
                    "gloss": r["Gloss"],
                    "label": label,
                    "split": split,
                    "participant": r["Participant ID"],
                })
    m = pd.DataFrame(rows)
    print(f"Selected {len(m)} videos, {m['label'].nunique()} labels")
    print(m.groupby("split").size().to_string(), "\n")
    return m


# ---------------------------------------------------------------- step 2
def extract_videos(manifest, lm_dir=LM_DIR):
    os.makedirs(VIDEO_DIR, exist_ok=True)
    todo = [v for v in manifest["video_file"]
            if not os.path.exists(f"{VIDEO_DIR}/{v}")
            and not os.path.exists(f"{lm_dir}/{os.path.splitext(v)[0]}.npz")]
    print(f"Videos to extract from zip: {len(todo)} (others already on disk or already processed)")
    if not todo:
        return
    with zipfile.ZipFile(ZIP_PATH) as zf:
        names = set(zf.namelist())
        for i, v in enumerate(todo, 1):
            member = f"{ROOT}/videos/{v}"
            if member not in names:
                print("  not in zip:", v)
                continue
            zf.extract(member, ".")
            if i % 200 == 0:
                print(f"  extracted {i}/{len(todo)}")


# ---------------------------------------------------------------- step 3
def ensure_models():
    os.makedirs(MODEL_DIR, exist_ok=True)
    for name, url in MODEL_URLS.items():
        path = f"{MODEL_DIR}/{name}"
        if not os.path.exists(path):
            print("Downloading", name)
            urllib.request.urlretrieve(url, path)


def make_landmarkers(use_face=True, hand_conf=0.5):
    import mediapipe as mp
    vis, base = mp.tasks.vision, mp.tasks.BaseOptions
    run = vis.RunningMode.VIDEO
    hand = vis.HandLandmarker.create_from_options(vis.HandLandmarkerOptions(
        base_options=base(model_asset_path=f"{MODEL_DIR}/hand_landmarker.task"),
        running_mode=run, num_hands=2,
        min_hand_detection_confidence=hand_conf,
        min_hand_presence_confidence=hand_conf,
        min_tracking_confidence=hand_conf))
    pose = vis.PoseLandmarker.create_from_options(vis.PoseLandmarkerOptions(
        base_options=base(model_asset_path=f"{MODEL_DIR}/pose_landmarker_full.task"),
        running_mode=run))
    face = None
    if use_face:
        face = vis.FaceLandmarker.create_from_options(vis.FaceLandmarkerOptions(
            base_options=base(model_asset_path=f"{MODEL_DIR}/face_landmarker.task"),
            running_mode=run, output_face_blendshapes=True, num_faces=1))
    return hand, pose, face


def hand_vec(res):
    left = np.zeros(63, np.float32)
    right = np.zeros(63, np.float32)
    for i, lms in enumerate(res.hand_landmarks):
        coords = np.array([[l.x, l.y, l.z] for l in lms], np.float32).reshape(-1)
        label = None
        if i < len(res.handedness) and res.handedness[i]:
            label = res.handedness[i][0].category_name
        if label == "Left":
            left = coords
        elif label == "Right":
            right = coords
        elif not left.any():
            left = coords
        else:
            right = coords
    return left, right


def pose_vec(res):
    if not res.pose_landmarks:
        return np.zeros(99, np.float32)
    return np.array([[l.x, l.y, l.z] for l in res.pose_landmarks[0]], np.float32).reshape(-1)


def face_vec(res):
    out = np.zeros(52, np.float32)
    if res.face_blendshapes:
        s = np.array([c.score for c in res.face_blendshapes[0]], np.float32)[:52]
        out[: len(s)] = s
    return out


def extract_one(video_path, use_face=True, hand_conf=0.5):
    import cv2
    import mediapipe as mp
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("cannot open video")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    hand, pose, face = make_landmarkers(use_face, hand_conf)  # fresh detectors per video (timestamps!)
    L, R, P, F = [], [], [], []
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts = int(idx * 1000 / fps)
            l, r = hand_vec(hand.detect_for_video(img, ts))
            L.append(l); R.append(r)
            P.append(pose_vec(pose.detect_for_video(img, ts)))
            F.append(face_vec(face.detect_for_video(img, ts)) if face else np.zeros(52, np.float32))
            idx += 1
    finally:
        cap.release()
        hand.close(); pose.close()
        if face:
            face.close()
    if not L:
        raise RuntimeError("no frames")
    return {
        "left": np.stack(L), "right": np.stack(R),
        "pose": np.stack(P), "face": np.stack(F),
        "fps": np.float32(fps),
    }


# ---------------------------------------------------------------- main
def process_one(job):
    """Runs in a worker process. Returns a stats dict (or an error dict)."""
    video_file, use_face, hand_conf, lm_dir = job
    stem = os.path.splitext(video_file)[0]
    out = f"{lm_dir}/{stem}.npz"
    try:
        if os.path.exists(out):
            d = dict(np.load(out))
        else:
            d = extract_one(f"{VIDEO_DIR}/{video_file}", use_face, hand_conf)
            np.savez_compressed(out, **d)
        return {
            "video_file": video_file,
            "frames": len(d["left"]),
            "left_pct": float(d["left"].any(1).mean()),
            "right_pct": float(d["right"].any(1).mean()),
            "pose_pct": float(d["pose"].any(1).mean()),
            "face_pct": float(d["face"].any(1).mean()),
        }
    except Exception as e:  # keep going, log the problem
        return {"video_file": video_file, "error": str(e)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="only process first N videos (test run)")
    ap.add_argument("--workers", type=int, default=0,
                    help="parallel processes (default: half of the CPU cores, max 6)")
    ap.add_argument("--no-face", action="store_true",
                    help="skip the face model (faster; face columns are saved as zeros)")
    ap.add_argument("--hand-conf", type=float, default=0.5,
                    help="MediaPipe hand confidence thresholds (default 0.5; lower = detects more)")
    ap.add_argument("--vocab-file", default=None,
                    help="CSV made by build_vocab.py (default: the built-in 46 signs)")
    ap.add_argument("--manifest-out", default=None,
                    help="where to save the manifest (default data/manifest.csv)")
    ap.add_argument("--lm-dir", default=LM_DIR,
                    help="where to save the .npz files (use a different folder for experiments)")
    args = ap.parse_args()
    workers = args.workers or max(1, min(6, (os.cpu_count() or 2) // 2))

    os.makedirs(args.lm_dir, exist_ok=True)
    g2l = load_vocab_file(args.vocab_file) if args.vocab_file else GLOSS_TO_LABEL
    manifest = build_manifest(g2l)
    if args.limit:
        # take a few from different labels so the test is meaningful
        manifest = manifest.sample(frac=1, random_state=0).groupby("label").head(1).head(args.limit).reset_index(drop=True)
    extract_videos(manifest, args.lm_dir)
    ensure_models()

    jobs = [(v, not args.no_face, args.hand_conf, args.lm_dir) for v in manifest["video_file"]]
    print(f"Processing {len(jobs)} videos with {workers} worker(s), "
          f"face model {'OFF' if args.no_face else 'ON'}, hand-conf {args.hand_conf}, "
          f"saving to {args.lm_dir}")

    stats, failures = [], []
    t0 = time.time()
    if workers > 1:
        ctx = mp_proc.get_context("spawn")
        with ctx.Pool(workers) as pool:
            results = pool.imap_unordered(process_one, jobs, chunksize=2)
            for done, res in enumerate(results, 1):
                (failures if "error" in res else stats).append(res)
                if done % 25 == 0 or done == len(jobs):
                    el = time.time() - t0
                    print(f"{done}/{len(jobs)} videos  |  {el/60:.1f} min elapsed  |  "
                          f"~{el/done*(len(jobs)-done)/60:.0f} min left", flush=True)
    else:
        for done, job in enumerate(jobs, 1):
            res = process_one(job)
            (failures if "error" in res else stats).append(res)
            if done % 25 == 0 or done == len(jobs):
                el = time.time() - t0
                print(f"{done}/{len(jobs)} videos  |  {el/60:.1f} min elapsed  |  "
                      f"~{el/done*(len(jobs)-done)/60:.0f} min left", flush=True)

    full = manifest.merge(pd.DataFrame(stats), on="video_file", how="inner") if stats else pd.DataFrame()
    if len(full):
        out = args.manifest_out or f"{OUT_DIR}/manifest{'_test' if args.limit else ''}.csv"
        full.to_csv(out, index=False)
        print("Manifest saved to", out)
    if failures:
        pd.DataFrame(failures).to_csv(f"{OUT_DIR}/failures.csv", index=False)
    print(f"\nDone: {len(full)} ok, {len(failures)} failed")
    if len(full):
        print("Average frames per video:", round(full["frames"].mean(), 1))
        print("Frames with detection (average):")
        for c in ["left_pct", "right_pct", "pose_pct", "face_pct"]:
            print(f"  {c[:-4]:<6} {full[c].mean()*100:5.1f}%")
        print("\nLowest hand detection by sign (best of left/right hand):")
        full["hand_best"] = full[["left_pct", "right_pct"]].max(axis=1)
        print((full.groupby("label")["hand_best"].mean() * 100).round(0).sort_values().head(10).to_string())


if __name__ == "__main__":
    main()
