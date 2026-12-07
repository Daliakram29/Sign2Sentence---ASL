# ============================================================
# fetch_videos.py  -  download ONLY our ~1,628 videos (about 1 GB)
# instead of the whole 43 GB ASL_Citizen.zip.
#
#   pip install remotezip
#   python fetch_videos.py
#
# Needs extract_landmarks.py in the same folder. Safe to re-run:
# files that already exist are skipped.
# If a local ASL_Citizen.zip exists, it is used instead of the internet.
# ============================================================
import os
import sys
import time
import zipfile

URL = "https://download.microsoft.com/download/b/8/8/b88c0bae-e6c1-43e1-8726-98cf5af36ca4/ASL_Citizen.zip"
ROOT = "ASL_Citizen"


def open_zip():
    if os.path.exists("ASL_Citizen.zip"):
        print("Using local ASL_Citizen.zip")
        return zipfile.ZipFile("ASL_Citizen.zip")
    try:
        from remotezip import RemoteZip
    except ImportError:
        raise SystemExit("Run first:  pip install remotezip")
    print("Reading the zip index from the server (no full download) ...")
    try:
        return RemoteZip(URL)
    except Exception as e:
        raise SystemExit(
            f"The server did not allow partial downloads ({e}).\n"
            "Fallback: download the full zip once (43 GB), then run this script again."
        )


def main():
    import argparse
    from extract_landmarks import build_manifest, load_vocab_file  # uses ASL_Citizen/splits/*.csv
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab-file", default=None, help="CSV made by build_vocab.py (default: the 46 signs)")
    ap.add_argument("--lm-dir", default="data/landmarks")
    ap.add_argument("--splits-only", action="store_true", help="only download the 3 CSV files, no videos")
    args = ap.parse_args()

    z = open_zip()
    for s in ["train", "val", "test"]:
        member = f"{ROOT}/splits/{s}.csv"
        if not os.path.exists(member):
            z.extract(member, ".")
    if args.splits_only:
        print("Downloaded the split files into ASL_Citizen/splits/")
        return
    manifest = build_manifest(load_vocab_file(args.vocab_file) if args.vocab_file else None)

    os.makedirs(f"{ROOT}/videos", exist_ok=True)
    todo = [v for v in manifest["video_file"]
            if not os.path.exists(f"{ROOT}/videos/{v}")
            and not os.path.exists(f"{args.lm_dir}/{os.path.splitext(v)[0]}.npz")]
    print(f"{len(todo)} videos to fetch ({len(manifest) - len(todo)} already on disk or already processed)")

    failed = []
    t0 = time.time()
    for i, v in enumerate(todo, 1):
        for attempt in range(3):
            try:
                z.extract(f"{ROOT}/videos/{v}", ".")
                break
            except Exception as e:
                if attempt == 2:
                    failed.append((v, str(e)))
                time.sleep(2)
        if i % 100 == 0 or i == len(todo):
            el = time.time() - t0
            print(f"  {i}/{len(todo)}  |  {el/60:.1f} min  |  ~{el/i*(len(todo)-i)/60:.0f} min left",
                  flush=True)
    print(f"\nDone. {len(todo) - len(failed)} fetched, {len(failed)} failed")
    for v, e in failed[:5]:
        print("  failed:", v, e)
    if failed:
        print("Run the script again to retry the failed ones.")
        sys.exit(1)


if __name__ == "__main__":
    main()
