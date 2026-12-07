# ============================================================
# train_v2.py  -  the "accuracy pass"
#
# Ideas tested (each can be switched on/off):
#   --mirror      mirrored copies of the training videos (left<->right swap)
#   --strong-aug  time warping, small shifts/scaling, simulated missed hands
#   --seeds K     train K models and average them (ensemble)
#   --trainval    final model: train on train+val (no epoch selection)
#
# STEP 1  (about 20-40 min on a laptop CPU): compare the ideas fairly
#     python train_v2.py --ablation
# STEP 2  (final model): use the best settings, e.g.
#     python train_v2.py --mirror --strong-aug --seeds 5 --trainval --out recognizer_v2.pt
#
# Needs: data/manifest.csv and data/landmarks/*.npz (from data_backup.zip),
#        train_recognizer.py and recognizer_net.py in the same folder.
# Nothing is tuned on the TEST split; test is only used to report results.
# ============================================================
import argparse
import os
import time

import numpy as np
import pandas as pd

import train_recognizer as tr

T_OUT = tr.T_OUT
HAND_BASES = (50, 113)          # start columns of the left / right hand blocks (63 columns each)

# MediaPipe pose: swap left <-> right landmarks when mirroring
POSE_SWAP = list(range(33))
for a, b in [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16),
             (17, 18), (19, 20), (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]:
    POSE_SWAP[a], POSE_SWAP[b] = b, a


# ------------------------------------------------------------ data
def mirror_landmarks(d):
    """Left-right mirror of one video's raw landmarks (a right-handed signer becomes left-handed)."""
    def flip_hand(h):
        h = h.reshape(len(h), 21, 3).copy()
        present = h.reshape(len(h), -1).any(axis=1)
        h[present, :, 0] = 1.0 - h[present, :, 0]
        return h.reshape(len(h), 63)

    pose = d["pose"].reshape(-1, 33, 3).copy()[:, POSE_SWAP]
    pose[:, :, 0] = 1.0 - pose[:, :, 0]
    return {"left": flip_hand(d["right"]), "right": flip_hand(d["left"]), "pose": pose.reshape(-1, 99)}


def load_all(manifest, lm_dir, use_cache=True, tag="manifest"):
    cache = f"data/features_v2_{tag}.npz"
    labels = sorted(manifest["label"].unique())
    if use_cache and os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        if list(z["labels"]) == labels and int(z["n"]) == len(manifest):
            print("Loaded cached features")
            return labels, z["data"].item()
    l2i = {l: i for i, l in enumerate(labels)}
    missing = [v for v in manifest["video_file"]
               if not os.path.exists(f"{lm_dir}/{os.path.splitext(v)[0]}.npz")]
    if missing:
        raise SystemExit(
            f"{len(missing)} of {len(manifest)} landmark files are missing in '{lm_dir}' "
            f"(for example {missing[0]}).\n"
            "Run extract_landmarks.py again with the same --vocab-file: it skips finished videos "
            "and only processes the missing ones.")
    data = {s: {"x": [], "xm": [], "y": []} for s in ["train", "val", "test"]}
    for k, r in enumerate(manifest.itertuples(), 1):
        stem = os.path.splitext(r.video_file)[0]
        d = dict(np.load(f"{lm_dir}/{stem}.npz"))
        d = {key: d[key] for key in ("left", "right", "pose")}
        data[r.split]["x"].append(tr.video_features(d))
        data[r.split]["xm"].append(tr.video_features(mirror_landmarks(d)))
        data[r.split]["y"].append(l2i[r.label])
        if k % 400 == 0:
            print(f"  features {k}/{len(manifest)}")
    np.savez_compressed(cache, labels=np.array(labels), n=len(manifest), data=np.array(data, dtype=object))
    return labels, data


# ------------------------------------------------------------ augmentation
def resample_warp(x, n_out, rng, warp):
    """Resample to n_out frames, randomly trimming the ends; warp=True also changes speed smoothly."""
    n = len(x)
    lo, hi = rng.uniform(0, 0.12), 1.0 - rng.uniform(0, 0.12)
    if warp:
        inc = np.clip(1.0 + rng.normal(0, 0.25, n_out - 1), 0.3, None)
        t = np.concatenate([[0.0], np.cumsum(inc)])
        t = t / t[-1]
    else:
        t = np.linspace(0, 1, n_out)
    pos = (lo + t * (hi - lo)) * (n - 1)
    i0 = np.floor(pos).astype(int)
    i1 = np.minimum(i0 + 1, n - 1)
    w = (pos - i0)[:, None].astype(np.float32)
    return x[i0] * (1 - w) + x[i1] * w


def strong_augment(x, rng):
    x = x.copy()
    T = len(x)
    s = rng.uniform(0.9, 1.1)
    off = rng.normal(0, 0.05, 2)
    x[:, :50] = (x[:, :50].reshape(T, 25, 2) * s + off).reshape(T, 50)       # body points
    for base in HAND_BASES:
        present = x[:, base + 62] > 0.5
        x[present, base + 60:base + 62] = x[present, base + 60:base + 62] * s + off   # wrist position
        if rng.random() < 0.3:                                               # a hand "disappears" for a moment
            L = int(rng.integers(3, 9))
            st = int(rng.integers(0, max(1, T - L)))
            x[st:st + L, base:base + 63] = 0
        x[rng.random(T) < 0.03, base:base + 63] = 0                          # random single missed frames
    return x


# ------------------------------------------------------------ training
def train_one(data, n_cls, cfg, seed, args, device):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from recognizer_net import Net

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    train_splits = ["train", "val"] if cfg["trainval"] else ["train"]

    base = np.stack([tr.add_delta(tr.resample(x, T_OUT)) for x in data["train"]["x"]])
    mean = base.reshape(-1, base.shape[-1]).mean(0)
    std = base.reshape(-1, base.shape[-1]).std(0) + 1e-6
    d_in = base.shape[-1]

    def epoch_set():
        xs, ys = [], []
        for sp in train_splits:
            for x, xm, y in zip(data[sp]["x"], data[sp]["xm"], data[sp]["y"]):
                f = xm if (cfg["mirror"] and rng.random() < 0.5) else x
                r = resample_warp(f, T_OUT, rng, warp=cfg["strong"])
                if cfg["strong"]:
                    r = strong_augment(r, rng)
                xs.append(tr.add_delta(r))
                ys.append(y)
        X = (np.stack(xs) - mean) / std
        X = X + rng.normal(0, 0.05, X.shape)
        return torch.tensor(X, dtype=torch.float32), torch.tensor(ys)

    def eval_set(split):
        X = np.stack([tr.add_delta(tr.resample(x, T_OUT)) for x in data[split]["x"]])
        return torch.tensor((X - mean) / std, dtype=torch.float32), torch.tensor(data[split]["y"])

    Xva, yva = eval_set("val")
    Xte, yte = eval_set("test")
    model = Net(d_in, n_cls, h=args.hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    def logits_of(X):
        model.eval()
        with torch.no_grad():
            return torch.cat([model(X[i:i + 128].to(device)).cpu() for i in range(0, len(X), 128)])

    best_val, best_state = -1.0, None
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        Xtr, ytr = epoch_set()
        perm = torch.randperm(len(Xtr))
        model.train()
        for i in range(0, len(Xtr), args.batch):
            idx = perm[i:i + args.batch]
            loss = F.cross_entropy(model(Xtr[idx].to(device)), ytr[idx].to(device), label_smoothing=0.1)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        val_acc = (logits_of(Xva).argmax(1) == yva).float().mean().item()
        if cfg["trainval"] or val_acc > best_val:           # trainval: no honest val -> keep the last epoch
            best_val = val_acc if not cfg["trainval"] else float("nan")
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep % 10 == 0 or ep == 1:
            print(f"    epoch {ep:3d}/{args.epochs}  val acc {val_acc*100:5.1f}%  {time.time()-t0:.0f}s", flush=True)

    model.load_state_dict(best_state)
    te_logits = logits_of(Xte)
    return {"state": best_state, "val": best_val, "test_logits": te_logits, "yte": yte,
            "mean": mean, "std": std, "d_in": d_in}


def accuracy(logits, y):
    top1 = (logits.argmax(1) == y).float().mean().item()
    top5 = (logits.topk(min(5, logits.shape[1]), 1).indices == y[:, None]).any(1).float().mean().item()
    return top1, top5


# ------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/manifest.csv")
    ap.add_argument("--lm-dir", default="data/landmarks")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--threads", type=int, default=0,
                    help="CPU threads for training (0 = half of the cores; lower = cooler laptop)")
    ap.add_argument("--hidden", type=int, default=128, help="model width (128 = the 46-sign model)")
    ap.add_argument("--mirror", action="store_true")
    ap.add_argument("--strong-aug", action="store_true")
    ap.add_argument("--trainval", action="store_true")
    ap.add_argument("--ablation", action="store_true", help="compare the ideas one by one")
    ap.add_argument("--out", default="recognizer_v2.pt")
    args = ap.parse_args()

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    n_threads = args.threads or max(1, (os.cpu_count() or 2) // 2)
    torch.set_num_threads(n_threads)
    print("Device:", device, "| CPU threads:", n_threads)
    if not os.path.exists(args.manifest):
        raise SystemExit(f"{args.manifest} not found. Unzip data_backup.zip into this folder first.")
    manifest = pd.read_csv(args.manifest)
    tag = os.path.splitext(os.path.basename(args.manifest))[0]
    labels, data = load_all(manifest, args.lm_dir, tag=tag)
    n_cls = len(labels)
    print(f"{n_cls} classes | train {len(data['train']['x'])}  val {len(data['val']['x'])}  "
          f"test {len(data['test']['x'])}\n")

    # ---------------------------------------------------- ablation
    if args.ablation:
        configs = [
            ("A baseline", dict(mirror=False, strong=False, trainval=False)),
            ("B + mirror", dict(mirror=True, strong=False, trainval=False)),
            ("C + strong aug", dict(mirror=False, strong=True, trainval=False)),
            ("D mirror + strong aug", dict(mirror=True, strong=True, trainval=False)),
        ]
        rows = []
        for name, cfg in configs:
            vals, t1s, t5s = [], [], []
            for seed in range(args.seeds):
                print(f"[{name}] seed {seed}")
                r = train_one(data, n_cls, cfg, seed, args, device)
                t1, t5 = accuracy(r["test_logits"], r["yte"])
                vals.append(r["val"]); t1s.append(t1); t5s.append(t5)
            rows.append({"config": name, "val_top1": np.mean(vals) * 100,
                         "test_top1": np.mean(t1s) * 100, "test_top5": np.mean(t5s) * 100})
            print(f"  -> val {rows[-1]['val_top1']:.1f}%  TEST top-1 {rows[-1]['test_top1']:.1f}%  "
                  f"top-5 {rows[-1]['test_top5']:.1f}%\n")
        df = pd.DataFrame(rows)
        df.to_csv("ablation_results.csv", index=False)
        print("================ ABLATION (each row: mean over", args.seeds, "seed(s)) ================")
        print(df.round(1).to_string(index=False))
        print("\nNote: with 656 test videos, differences smaller than about 2 points are within noise.")
        print("Pick the best settings, then run the final model (see the top of this file).")
        return

    # ---------------------------------------------------- final model(s) / ensemble
    cfg = dict(mirror=args.mirror, strong=args.strong_aug, trainval=args.trainval)
    print("Settings:", cfg, "| seeds:", args.seeds, "| epochs:", args.epochs, "| hidden:", args.hidden, "\n")
    results = []
    for seed in range(args.seeds):
        print(f"Model {seed + 1}/{args.seeds}")
        r = train_one(data, n_cls, cfg, seed, args, device)
        t1, t5 = accuracy(r["test_logits"], r["yte"])
        print(f"  single model TEST top-1 {t1*100:.1f}%  top-5 {t5*100:.1f}%\n")
        results.append(r)

    import torch.nn.functional as F
    probs = torch.stack([F.softmax(r["test_logits"], 1) for r in results]).mean(0)
    yte = results[0]["yte"]
    t1, t5 = accuracy(torch.log(probs + 1e-9), yte)
    print(f"ENSEMBLE of {len(results)}: TEST top-1 {t1*100:.1f}%   top-5 {t5*100:.1f}%")

    pred = probs.argmax(1).numpy()
    cm = np.zeros((n_cls, n_cls), dtype=int)
    for t, p in zip(yte.numpy(), pred):
        cm[t, p] += 1
    per_class = cm.diagonal() / np.maximum(cm.sum(1), 1)
    print("\nWorst signs:")
    for i in np.argsort(per_class)[:10]:
        print(f"  {labels[i]:<11} {per_class[i]*100:5.1f}%  ({cm[i].sum()} videos)")
    off = sorted([(cm[i, j], labels[i], labels[j]) for i in range(n_cls) for j in range(n_cls)
                  if i != j and cm[i, j] > 0], reverse=True)
    print("\nMost common mix-ups (true -> predicted):")
    for c, a, b in off[:10]:
        print(f"  {a:<11} -> {b:<11} {c}x")

    torch.save({"state_dicts": [r["state"] for r in results], "labels": labels,
                "mean": results[0]["mean"], "std": results[0]["std"],
                "t_out": T_OUT, "d_in": results[0]["d_in"], "hidden": args.hidden}, args.out)
    pd.DataFrame(cm, index=labels, columns=labels).to_csv("confusion_matrix_v2.csv")
    print(f"\nSaved {args.out} and confusion_matrix_v2.csv")


if __name__ == "__main__":
    main()
