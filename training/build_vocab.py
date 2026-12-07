# ============================================================
# build_vocab.py - picks bigger vocabularies automatically
#
#   pip install wordfreq
#   python build_vocab.py --sizes 150 300 500
#
# Needs ASL_Citizen/splits/{train,val,test}.csv (fetch_videos.py downloads them).
# Rule: the 46 signs you already use are always included; then the MOST COMMON
# English words that exist as signs (>= 25 videos, >= 10 training videos) are added.
# Tiers are nested (150 inside 300 inside 500), so each step reuses the earlier extraction.
# Output: vocab_150.csv, vocab_300.csv, ... and vocab_all_candidates.csv
# ============================================================
import argparse
import re

import pandas as pd

import extract_landmarks as ex

DEFAULT_EXCLUDE = {"US", "HOUSE", "BYE", "TOILET", "RESTROOM"}   # near-duplicates of signs already in the core set

# Grammar words and pointing pronouns: very frequent in English, but poor vocabulary for this tool
# (not real standalone signs, or pointing signs that look like ME/YOU).
STOPWORDS = {
    "TO", "AND", "IN", "THAT", "FOR", "ON", "WITH", "AT", "FROM", "BUT", "OR", "SO", "IF", "ABOUT",
    "WHICH", "THAN", "THERE", "AS", "BY", "OF", "THE", "AN", "THIS", "THESE", "THOSE", "THEN",
    "HE", "SHE", "IT", "HIM", "HER", "THEM", "THEY", "HIS", "THEIR", "ITS",
    "IS", "ARE", "AM", "WAS", "WERE", "BE", "BEEN", "DID", "DOES", "WOULD", "COULD", "SHOULD",
    "MAY", "MIGHT", "ALSO", "JUST", "INTO", "ONTO", "OVER", "UPON", "WHILE", "WHEN", "WHERE", "WHAT",
    # vague words that are hard to use in a short signed sentence
    "EVEN", "ANY", "WAY", "WELL", "REALLY", "OFF", "MOST", "MUCH",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="ASL_Citizen")
    ap.add_argument("--sizes", type=int, nargs="+", default=[150, 300, 500])
    ap.add_argument("--min-videos", type=int, default=25)
    ap.add_argument("--min-train", type=int, default=10)
    ap.add_argument("--min-zipf", type=float, default=3.0, help="word commonness (3 = common, 5 = very common)")
    ap.add_argument("--sec-per-video", type=float, default=2.0, help="your extraction speed, for the time estimate")
    ap.add_argument("--exclude", nargs="*", default=sorted(DEFAULT_EXCLUDE))
    ap.add_argument("--no-stoplist", action="store_true", help="also allow grammar words like TO, AND, IN")
    args = ap.parse_args()

    try:
        from wordfreq import zipf_frequency
    except ImportError:
        raise SystemExit("Run first:  pip install wordfreq")

    parts = []
    for s in ["train", "val", "test"]:
        d = pd.read_csv(f"{args.root}/splits/{s}.csv")[["Gloss"]].copy()
        d["split"] = s
        parts.append(d)
    allv = pd.concat(parts)
    allv["base"] = allv["Gloss"].astype(str).str.strip().str.upper().map(ex.base_gloss)
    stats = allv.groupby("base").agg(n_total=("split", "size"),
                                     n_train=("split", lambda x: int((x == "train").sum())))

    core_bases = {g for gl in ex.VOCAB.values() for g in gl}
    excluded = set(args.exclude) | (set() if args.no_stoplist else STOPWORDS)
    rows = []
    for base, r in stats.iterrows():
        if base in core_bases or base in excluded or not re.fullmatch(r"[A-Z]{2,}", base):
            continue
        if r.n_total < args.min_videos or r.n_train < args.min_train:
            continue
        z = zipf_frequency(base.lower(), "en")
        if z >= args.min_zipf:
            rows.append({"label": base, "glosses": base, "n_videos": int(r.n_total), "zipf": round(z, 2)})
    cand = pd.DataFrame(rows).sort_values(["zipf", "n_videos"], ascending=False).reset_index(drop=True)
    cand.to_csv("vocab_all_candidates.csv", index=False)
    print(f"{len(cand)} candidate words found (common English words that exist as signs).")

    core = pd.DataFrame([{"label": k, "glosses": "|".join(v),
                          "n_videos": int(sum(stats.n_total.get(g, 0) for g in v)), "zipf": 9.0}
                         for k, v in ex.VOCAB.items()])
    for size in sorted(args.sizes):
        extra = max(0, size - len(core))
        if extra > len(cand):
            print(f"  only {len(cand)} extra words available, so size {size} becomes {len(core) + len(cand)}")
            extra = len(cand)
        tier = pd.concat([core, cand.head(extra)], ignore_index=True)
        tier.to_csv(f"vocab_{size}.csv", index=False)
        videos = int(tier["n_videos"].sum())
        print(f"\nvocab_{size}.csv: {len(tier)} signs, about {videos} videos "
              f"(~{videos * args.sec_per_video / 3600:.1f} hours of extraction at {args.sec_per_video}s/video, "
              f"minus the {int(core['n_videos'].sum())} you already have)")
    if len(cand):
        print("\nFirst new words (most common):", ", ".join(cand["label"].head(40)))
        print("Some from the end of the largest tier:", ", ".join(cand["label"].iloc[max(0, extra - 15):extra]))
    print("\nLook at the lists. If a word looks wrong (not a real sign / ambiguous), add it to --exclude and run again.")


if __name__ == "__main__":
    main()
