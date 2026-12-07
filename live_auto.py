# ============================================================
# live_auto.py  -  HANDS-FREE demo: no SPACE key while signing
#
#   python live_auto.py --model recognizer_v2.pt
#
# How it works
#   * Start with your hands DOWN, out of the camera picture (in your lap).
#   * Raise your hands and sign  -> it starts recording by itself.
#   * Lower your hands out of view for ~0.7 s -> the sign is recognized
#     (in the background) and added to the sentence. Then sign the next one.
#   * Keys (only for corrections):  1 2 3 = pick another guess for the last sign,
#     BACKSPACE = delete last sign, C = clear, ENTER = speak, ESC = quit.
#   * Optional:  --auto-speak 3   speaks the sentence by itself after 3 s of rest.
#
# Needs the same folder as live_demo.py (it reuses its functions).
# ============================================================
import argparse
import queue
import threading
import time

import live_demo as ld
from sentence_and_voice import build_sentence, speak


class Segmenter:
    """Cuts the camera stream into signs using 'are hands visible?' checks. No camera needed to test."""

    def __init__(self, pre_roll=0.5, start_checks=4, hold=0.7, post_roll=0.3, min_active=0.3, max_len=8.0):
        self.pre_roll, self.start_checks, self.hold = pre_roll, start_checks, hold
        self.post_roll, self.min_active, self.max_len = post_roll, min_active, max_len
        self.reset()

    def reset(self):
        self.buf, self.state, self.run = [], "idle", 0
        self.last_active_t = self.start_t = self.trigger_t = 0.0

    @property
    def recording(self):
        return self.state == "rec"

    def push(self, t, frame, active):
        """active: True / False / None (None = not checked on this frame). Returns a finished segment or None."""
        self.buf.append((t, frame))
        if self.state == "idle":
            while self.buf and self.buf[0][0] < t - self.pre_roll:
                self.buf.pop(0)
            if active is True:
                self.run += 1
            elif active is False:
                self.run = 0
            if self.run >= self.start_checks:
                self.state, self.last_active_t, self.start_t = "rec", t, self.buf[0][0]
                self.trigger_t = t
            return None

        if active is True:
            self.last_active_t = t
        if t - self.last_active_t > self.hold or t - self.start_t > self.max_len:
            end_t = self.last_active_t + self.post_roll
            seg = [(tt, f) for tt, f in self.buf if tt <= end_t]
            active_len = self.last_active_t - self.trigger_t
            self.reset()
            if len(seg) > 8 and active_len >= self.min_active:
                return seg
        return None


class HoldGesture:
    """Fires once when 'both open palms' is held still for `hold` seconds."""

    def __init__(self, hold=1.2, max_move=0.06, grace=0.25):
        self.hold, self.max_move, self.grace = hold, max_move, grace
        self.start = self.anchor = None
        self.last_present = -1e9

    def progress(self, t):
        return 0.0 if self.start is None else min(1.0, (t - self.start) / self.hold)

    def update(self, t, present, center):
        if present:
            self.last_present = t
        elif t - self.last_present > self.grace:
            self.start = self.anchor = None
            return False
        else:
            return False
        if self.start is None or abs(center[0] - self.anchor[0]) > self.max_move \
                or abs(center[1] - self.anchor[1]) > self.max_move:
            self.start, self.anchor = t, center
            return False
        if t - self.start >= self.hold:
            self.start = self.anchor = None
            return True
        return False


# ------------------------------------------------------------ hand analysis
def make_detector():
    import mediapipe as mp
    import extract_landmarks as ex
    ex.ensure_models()
    vis = mp.tasks.vision
    opts = vis.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=f"{ex.MODEL_DIR}/hand_landmarker.task"),
        running_mode=vis.RunningMode.IMAGE, num_hands=2)
    return vis.HandLandmarker.create_from_options(opts), mp


def is_open_hand(lms):
    """Four fingers pointing up (fingertips above their middle joints)."""
    return all(lms[tip].y < lms[pip].y - 0.01 for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18)))


def is_thumbs_up(lms):
    """Fist with the thumb sticking out and pointing up. Everything is measured relative to the
    hand's own size, so it works at any distance from the camera."""
    def dist(a, b):
        return ((lms[a].x - lms[b].x) ** 2 + (lms[a].y - lms[b].y) ** 2) ** 0.5

    size = dist(0, 9)                                   # wrist -> base of the middle finger
    if size < 1e-4:
        return False
    fingers_curled = all(dist(0, tip) < 1.35 * size for tip in (8, 12, 16, 20))
    thumb_out = dist(0, 4) > 1.3 * size
    up = lms[0].y - lms[4].y                            # positive = thumb tip is above the wrist
    thumb_up = up > 0.9 * abs(lms[4].x - lms[0].x) and up > 0.8 * size
    return fingers_curled and thumb_out and thumb_up


def analyze_hands(det, mp, cv2, frame, rest_y, mode="thumbs"):
    """-> (any hand raised?, both hands showing the end gesture?, centre of the wrists, hands seen, hands showing the gesture)."""
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (320, max(1, int(h * 320 / w))))
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    hands = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)).hand_landmarks
    raised = [l for l in hands if l[0].y < rest_y]
    active = len(raised) > 0
    test = is_thumbs_up if mode == "thumbs" else is_open_hand
    both_gesture = len(raised) == 2 and all(test(l) for l in raised)
    center = (0.0, 0.0)
    if raised:
        center = (sum(l[0].x for l in raised) / len(raised), sum(l[0].y for l in raised) / len(raised))
    return active, both_gesture, center, len(raised), sum(1 for l in raised if test(l))


# ------------------------------------------------------------ background workers
def recognizer_worker(jobs, results, net, bundle):
    while True:
        job = jobs.get()
        if job is None:
            return
        seg_id, frames, fps = job
        try:
            d = ld.track_frames(frames, fps)
            seen = int((d["left"].any(1) | d["right"].any(1)).sum())
            res = ld.classify(net, bundle, d) if seen >= 5 else None
            results.put((seg_id, res, seen / len(frames) * 100, None))
        except Exception as e:  # keep the demo alive
            results.put((seg_id, None, 0.0, str(e)))


def speech_worker(signs, out):
    sentence, how = build_sentence(signs)
    print(f"Signs: {' '.join(signs)}  ->  {sentence}   ({how})")
    out.put(sentence)
    ld.play(speak(sentence))


# ------------------------------------------------------------ main loop
def run(net, bundle, args):
    import cv2
    det, mp = make_detector()
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit("Cannot open the webcam. Try --camera 1")

    seg = Segmenter(hold=args.hold)
    gesture = HoldGesture(hold=args.end_hold)
    jobs, results, speech_q = queue.Queue(), queue.Queue(), queue.Queue()
    if not args.collect:
        threading.Thread(target=recognizer_worker, args=(jobs, results, net, bundle), daemon=True).start()

    signs, cands, sentence = [], [], ""
    msg = "Hands down, out of view. Raise them to start signing."
    submitted = received = frame_no = saved = 0
    last_hands_t = last_result_t = time.time()
    key_block_until = 0.0
    n_hands = n_gesture = 0
    blocked, rest_start = False, None            # after the end gesture: wait until hands are lowered
    speak_requested = sentence_done = False

    def start_speaking():
        nonlocal sentence_done, msg
        sentence_done = True
        msg = "Building the sentence ..."
        threading.Thread(target=speech_worker, args=(signs.copy(), speech_q), daemon=True).start()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        now = time.time()
        frame_no += 1
        check = None
        if frame_no % 2 == 0:                                     # cheap hand check on every 2nd frame
            active, both_open, center, n_hands, n_gesture = analyze_hands(det, mp, cv2, frame, args.rest_y, args.end_mode)
            check = active
            if active:
                last_hands_t = now
            if not args.collect and args.end_gesture and not blocked:
                if gesture.update(now, both_open, center):        # end-of-sentence gesture
                    seg.reset()
                    blocked, rest_start = True, None
                    if signs and not sentence_done:
                        speak_requested = True
            if blocked:
                if not active:
                    rest_start = rest_start or now
                    if now - rest_start > 0.6:
                        blocked, rest_start = False, None
                else:
                    rest_start = None
                check = False
            if now < key_block_until:                             # hand is probably on the keyboard
                check = False

        done = seg.push(now, frame.copy(), check)
        if done:
            times = [t for t, _ in done]
            fps = (len(done) - 1) / max(times[-1] - times[0], 0.1)
            if args.collect:
                path = ld.save_clip([f for _, f in done], fps, args.collect)
                saved += 1
                msg = f"Saved {path}"
                print(msg)
            else:
                submitted += 1
                jobs.put((submitted, [f for _, f in done], fps))
                print(f"Segment {submitted}: {times[-1]-times[0]:.1f} s, {len(done)} frames, {fps:.0f} fps")

        while not results.empty():                                # finished recognitions
            _, res, pct, err = results.get()
            received += 1
            last_result_t = time.time()
            if sentence_done and res is not None:                 # a new sentence begins
                signs, cands, sentence, sentence_done = [], [], "", False
            if err:
                msg = f"Error: {err}"
            elif res is None:
                msg = "No hands found in that sign - try again"
            else:
                cands = res
                signs.append(res[0][0])
                sentence = ""
                msg = (f"NOT SURE: {res[0][0]} ({res[0][1]*100:.0f}%) - press 1-3 for another guess"
                       if res[0][1] < 0.30 else f"Added {res[0][0]} ({res[0][1]*100:.0f}%), hands seen {pct:.0f}%")
        while not speech_q.empty():
            sentence = speech_q.get()

        idle = not seg.recording and received == submitted
        if speak_requested and idle:
            speak_requested = False
            start_speaking()
        elif args.auto_speak > 0 and signs and not sentence_done and idle \
                and now - max(last_hands_t, last_result_t) > args.auto_speak:
            start_speaking()

        # ---------------- drawing
        disp = cv2.flip(frame, 1)
        h, w = disp.shape[:2]

        def put(text, y, color=(255, 255, 255), scale=0.7):
            cv2.putText(disp, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4)
            cv2.putText(disp, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)

        prog = gesture.progress(now)
        if prog > 0.15:
            put(f"Hold still to finish the sentence ... {prog*100:.0f}%", 30, (255, 200, 0))
        elif seg.recording:
            put("SIGNING ... (lower your hands when done)", 30, (0, 0, 255))
        elif submitted > received:
            put(f"Recognizing ... ({submitted - received})", 30, (0, 255, 255))
        else:
            put("WAITING - raise your hands", 30, (0, 255, 0))
        put(f"COLLECTING {args.collect}: {saved} saved" if args.collect else "Signs: " + " ".join(signs), 62)
        if cands and not args.collect:
            put("Guesses: " + "  ".join(f"{i+1}:{c[0]} {c[1]*100:.0f}%" for i, c in enumerate(cands[:3])), 94,
                (0, 255, 255), 0.6)
        if sentence:
            put(sentence, 126, (255, 200, 0))
        put(f"hands seen: {n_hands} | showing the end gesture: {n_gesture}/2", h - 66, (160, 160, 160), 0.5)
        put(msg, h - 40, (200, 200, 200), 0.5)
        put("End: BOTH THUMBS UP or press SPACE | 1-3 fix | BKSP del | C clear | ESC quit", h - 14,
            (200, 200, 200), 0.45)
        cv2.imshow("Sign2Sentence (hands-free)", disp)

        key = cv2.waitKey(1) & 0xFF
        if 65 <= key <= 90:
            key += 32
        if key in (ord("q"), 27):
            break
        if cv2.getWindowProperty("Sign2Sentence (hands-free)", cv2.WND_PROP_VISIBLE) < 1:
            break
        if key != 255:
            key_block_until = time.time() + 1.5
        if args.collect:
            continue
        if key in (ord("1"), ord("2"), ord("3")) and cands and signs:
            signs[-1] = cands[key - ord("1")][0]
            sentence, msg = "", f"Changed last sign to {signs[-1]}"
        elif key == 8 and signs:
            msg, sentence = f"Removed {signs.pop()}", ""
        elif key == ord("c"):
            signs, cands, sentence, msg, sentence_done = [], [], "", "Cleared", False
        elif key in (13, 10, 32) and signs:                   # ENTER or SPACE
            speak_requested = True

    jobs.put(None)
    cap.release()
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="recognizer_v2.pt")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--hold", type=float, default=0.7, help="seconds with hands down that end a sign")
    ap.add_argument("--rest-y", type=float, default=0.85,
                    help="hands lower than this (0=top, 1=bottom of the picture) count as resting")
    ap.add_argument("--end-mode", choices=["thumbs", "palms"], default="thumbs",
                    help="end-of-sentence gesture: both thumbs up (default) or both open palms")
    ap.add_argument("--end-hold", type=float, default=1.2, help="seconds to hold the end gesture")
    ap.add_argument("--no-end-gesture", dest="end_gesture", action="store_false",
                    help="turn the end gesture off (use ENTER)")
    ap.add_argument("--auto-speak", type=float, default=0.0,
                    help="OPTIONAL: also speak after this many seconds of rest (0 = off, recommended)")
    ap.add_argument("--collect", default=None, metavar="SIGN",
                    help="hands-free recording of your own clips into my_clips/SIGN/")
    args = ap.parse_args()
    if args.collect:
        net, bundle = None, None
    else:
        net, bundle = ld.load_model(args.model)
        print(f"Loaded model with {len(bundle['labels'])} signs")
    run(net, bundle, args)


if __name__ == "__main__":
    main()
