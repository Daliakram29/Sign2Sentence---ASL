# ============================================================
# train_recognizer.py   (new project: sign recognition, ASL Citizen)
#
# Run AFTER extract_landmarks.py has finished (it needs data/manifest.csv):
#   !python train_recognizer.py
#
# Steps:
#   1. Turn raw MediaPipe landmarks into normalized features
#      (centered on the shoulders, scaled by shoulder width, hand shape
#       relative to the wrist) and cache them in data/features.npz
#   2. Train a small Conv + BiGRU classifier on the train split
#   3. Pick the best epoch on the val split
#   4. Report accuracy ONCE on the test split (different signers!)
#   5. Save recognizer.pt (model + labels + normalization stats)
# ============================================================
import argparse
import os
import time

import numpy as np
import pandas as pd

T_OUT = 48            # every video is resampled to this many frames
CROP_MARGIN = 6       # frames kept around the first/last detected hand
POSE_POINTS = 25      # upper body + hands points from MediaPipe pose (0..24)


# ------------------------------------------------------------ features
def hand_block(h, center, width):
    """h: (T,63) raw hand landmarks -> (T,63) = shape(60) + wrist_pos(2) + present(1)."""
    T = len(h)
    h = h.reshape(T, 21, 3)
    present = h.reshape(T, -1).any(axis=1)
    wrist = h[:, 0]
    rel = h[:, 1:] - wrist[:, None, :]                       # (T,20,3)
    size = np.linalg.norm(h[:, 9] - h[:, 0], axis=1)         # wrist -> middle-finger base
    size = np.where(size < 1e-4, 1.0, size)
    shape = (rel / size[:, None, None]).reshape(T, 60)
    wpos = (wrist[:, :2] - center) / width                   # (T,2)
    out = np.concatenate([shape, wpos, present[:, None].astype(np.float32)], axis=1)
    out[~present] = 0.0
    return out.astype(np.float32), present


def video_features(d, crop=True):
    """d: dict from one .npz -> (T', 176) float32 features."""
    pose = d["pose"].reshape(-1, 33, 3)[:, :POSE_POINTS, :2]  # x,y only
    T = len(pose)
    sh_l, sh_r = pose[:, 11], pose[:, 12]
    center = (sh_l + sh_r) / 2
    width = np.median(np.linalg.norm(sh_l - sh_r, axis=1))
    if not np.isfinite(width) or width < 1e-3:
        width = 1.0
    pose_n = ((pose - center[:, None, :]) / width).reshape(T, -1)   # (T,50)

    left, lp = hand_block(d["left"], center, width)
    right, rp = hand_block(d["right"], center, width)
    feat = np.concatenate([pose_n, left, right], axis=1).astype(np.float32)  # (T,176)

    if crop:
        active = np.where(lp | rp)[0]
        if len(active):
            s = max(0, active[0] - CROP_MARGIN)
            e = min(T, active[-1] + CROP_MARGIN + 1)
            feat = feat[s:e]
    return feat


def resample(x, n_out, jitter=False, rng=None):
    """Linear resample (T,D) -> (n_out,D). jitter=True randomly trims the ends a bit."""
    n = len(x)
    lo, hi = 0.0, 1.0
    if jitter:
        lo = rng.uniform(0, 0.12)
        hi = 1.0 - rng.uniform(0, 0.12)
    pos = np.linspace(lo, hi, n_out) * (n - 1)
    i0 = np.floor(pos).astype(int)
    i1 = np.minimum(i0 + 1, n - 1)
    w = (pos - i0)[:, None].astype(np.float32)
    return x[i0] * (1 - w) + x[i1] * w


def add_delta(x):
    d = np.zeros_like(x)
    d[1:] = x[1:] - x[:-1]
    return np.concatenate([x, d], axis=1)       # (T, 2D)


def build_features(manifest, lm_dir):
    labels = sorted(manifest["label"].unique())
    l2i = {l: i for i, l in enumerate(labels)}
    data = {s: {"x": [], "y": []} for s in ["train", "val", "test"]}
    for k, r in enumerate(manifest.itertuples(), 1):
        stem = os.path.splitext(r.video_file)[0]
        d = dict(np.load(f"{lm_dir}/{stem}.npz"))
        data[r.split]["x"].append(video_features(d))
        data[r.split]["y"].append(l2i[r.label])
        if k % 400 == 0:
            print(f"  features {k}/{len(manifest)}")
    return labels, data


# ------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/manifest.csv")
    ap.add_argument("--lm-dir", default="data/landmarks")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-cache", action="store_true", help="recompute features")
    args = ap.parse_args()

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    if not os.path.exists(args.manifest):
        raise SystemExit(f"{args.manifest} not found. Wait until extract_landmarks.py has finished.")
    manifest = pd.read_csv(args.manifest)
    print(f"{len(manifest)} videos in manifest")

    # ---- features (cached)
    cache = "data/features.npz"
    if os.path.exists(cache) and not args.no_cache:
        z = np.load(cache, allow_pickle=True)
        labels = list(z["labels"])
        data = z["data"].item()
        print("Loaded cached features")
    else:
        print("Building features ...")
        labels, data = build_features(manifest, args.lm_dir)
        np.savez_compressed(cache, labels=np.array(labels), data=np.array(data, dtype=object))
    n_cls = len(labels)
    print(f"{n_cls} classes | train {len(data['train']['x'])}  val {len(data['val']['x'])}  "
          f"test {len(data['test']['x'])}")

    # ---- normalization stats from train (after resample + delta)
    train_fixed = np.stack([add_delta(resample(x, T_OUT)) for x in data["train"]["x"]])
    mean = train_fixed.reshape(-1, train_fixed.shape[-1]).mean(0)
    std = train_fixed.reshape(-1, train_fixed.shape[-1]).std(0) + 1e-6
    d_in = train_fixed.shape[-1]

    def make_set(split, augment):
        xs = []
        for x in data[split]["x"]:
            r = resample(x, T_OUT, jitter=augment, rng=rng)
            xs.append(add_delta(r))
        X = (np.stack(xs) - mean) / std
        if augment:
            X = X + rng.normal(0, 0.05, X.shape)
        return torch.tensor(X, dtype=torch.float32), torch.tensor(data[split]["y"])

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

        def forward(self, x):                       # x: (B,T,D)
            z = x.transpose(1, 2)
            z = self.drop(F.relu(self.b1(self.c1(z))))
            z = F.relu(self.b2(self.c2(z)))
            z = z.transpose(1, 2)
            z, _ = self.gru(z)                      # (B,T,2h)
            z = torch.cat([z.mean(1), z.max(1).values], dim=1)
            return self.fc(self.drop(z))

    model = Net(d_in, n_cls).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    Xva, yva = make_set("val", False)
    Xte, yte = make_set("test", False)

    def predict(X):
        model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(X), 128):
                out.append(model(X[i:i + 128].to(device)).cpu())
        return torch.cat(out)

    best_val, best_state = -1.0, None
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        Xtr, ytr = make_set("train", True)           # fresh augmentation each epoch
        perm = torch.randperm(len(Xtr))
        model.train()
        tot = 0.0
        for i in range(0, len(Xtr), args.batch):
            idx = perm[i:i + args.batch]
            xb, yb = Xtr[idx].to(device), ytr[idx].to(device)
            loss = F.cross_entropy(model(xb), yb, label_smoothing=0.1)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(idx)
        sched.step()
        val_acc = (predict(Xva).argmax(1) == yva).float().mean().item()
        if val_acc > best_val:
            best_val = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep % 5 == 0 or ep == 1:
            print(f"Epoch {ep:3d}  train loss {tot/len(Xtr):.3f}  val acc {val_acc*100:5.1f}%  "
                  f"(best {best_val*100:.1f}%)  {time.time()-t0:.0f}s")

    # ---- final evaluation on TEST (signers never seen in training)
    model.load_state_dict(best_state)
    logits = predict(Xte)
    pred = logits.argmax(1)
    top1 = (pred == yte).float().mean().item()
    top5 = (logits.topk(min(5, n_cls), 1).indices == yte[:, None]).any(1).float().mean().item()
    print(f"\nTEST  top-1 {top1*100:.1f}%   top-5 {top5*100:.1f}%   (best val {best_val*100:.1f}%)")

    cm = np.zeros((n_cls, n_cls), dtype=int)
    for t, p in zip(yte.numpy(), pred.numpy()):
        cm[t, p] += 1
    per_class = cm.diagonal() / np.maximum(cm.sum(1), 1)
    order = np.argsort(per_class)
    print("\nWorst signs (test accuracy):")
    for i in order[:10]:
        print(f"  {labels[i]:<11} {per_class[i]*100:5.1f}%  ({cm[i].sum()} videos)")
    off = [(cm[i, j], labels[i], labels[j]) for i in range(n_cls) for j in range(n_cls) if i != j and cm[i, j] > 0]
    off.sort(reverse=True)
    print("\nMost common mix-ups (true -> predicted):")
    for c, a, b in off[:10]:
        print(f"  {a:<11} -> {b:<11} {c}x")

    torch.save({"state_dict": best_state, "labels": labels, "mean": mean, "std": std,
                "t_out": T_OUT, "d_in": d_in}, "recognizer.pt")
    pd.DataFrame(cm, index=labels, columns=labels).to_csv("confusion_matrix.csv")
    print("\nSaved recognizer.pt and confusion_matrix.csv")


if __name__ == "__main__":
    main()
