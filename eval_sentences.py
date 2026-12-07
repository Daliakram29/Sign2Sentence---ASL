# ============================================================
# eval_sentences.py - does language-model context improve whole sentences?
#
#   py eval_sentences.py --model recognizer_150_final.pt --manifest data/manifest_150.csv --reps 5
#   py eval_sentences.py ... --no-llm          (only the recognizer, no key needed, no cost)
#
# How the test works (no webcam needed):
#   * It takes target messages (one per line in sentences.txt, signs separated by spaces).
#   * For every sign it picks a RANDOM TEST video (a signer never seen in training) and runs the
#     real recognizer on it, exactly as the web demo does.
#   * It compares:  (A) the recognizer's first guesses
#                   (B) the language model choosing among the top-3 guesses using sentence context
#   * Result: how many signs and how many whole messages are right with and without context.
# The language-model replies are cached in llm_cache.json, so re-running costs nothing.
# Needs data/landmarks and the manifest (from data_150.zip), the model file, and for (B) an LLM key.
# ============================================================
import argparse
import json
import os
import random

import numpy as np
import pandas as pd

import sentence_and_voice as sv

DEFAULT_SENTENCES = """ME WANT WATER
ME NEED HELP NOW
YOU WANT WHAT
WHERE BATHROOM
WHERE YOUR FAMILY
ME HAVE MONEY
ME NOT UNDERSTAND
THANK-YOU FRIEND
MY FAMILY HAPPY
ME GO HOME TODAY
YOU KNOW WHO
ME TIRED NOW
WHY YOU TIRED
ME LOVE MY FAMILY
YOU WANT DRINK
ME NEED WATER NOW
WE GO SCHOOL TOMORROW
MY FRIEND SICK
HELLO MY FRIEND
ME WORK TODAY
YOU HAVE PHONE
WHEN YOU COME
ME CAN HELP YOU
PLEASE HELP ME
ME WILL GO HOME
YOU WANT MORE WATER
ME THINK YOU TIRED
ME SEE YOU TOMORROW
ME LIKE MY SCHOOL
YOU NEED MONEY"""


def cached_llm(path):
    """Wrap sv.llm_text so that every reply is stored on disk and never paid for twice."""
    cache = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    original = sv.llm_text
    stats = {"calls": 0, "hits": 0}

    def wrapper(prompt, max_tokens=250):
        if prompt in cache:
            stats["hits"] += 1
            return cache[prompt]
        stats["calls"] += 1
        reply = original(prompt, max_tokens)
        cache[prompt] = reply
        json.dump(cache, open(path, "w", encoding="utf-8"), ensure_ascii=False)
        return reply

    sv.llm_text = wrapper
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="recognizer_150_final.pt")
    ap.add_argument("--manifest", default="data/manifest_150.csv")
    ap.add_argument("--lm-dir", default="data/landmarks")
    ap.add_argument("--sentences", default="sentences.txt", help="one message per line (default: built-in list)")
    ap.add_argument("--reps", type=int, default=5, help="how many random signer combinations per message")
    ap.add_argument("--top", type=int, default=3, help="how many guesses per sign the language model sees")
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import live_demo as ld
    net, bundle = ld.load_model(args.model)
    labels = set(bundle["labels"])
    manifest = pd.read_csv(args.manifest)
    test = manifest[manifest["split"] == "test"]
    by_label = {lab: g["video_file"].tolist() for lab, g in test.groupby("label")}

    text = open(args.sentences, encoding="utf-8").read() if os.path.exists(args.sentences) else DEFAULT_SENTENCES
    sentences, skipped = [], []
    for line in text.splitlines():
        signs = line.upper().split()
        if not signs:
            continue
        (sentences if all(s in labels and s in by_label for s in signs) else skipped).append(signs)
    if skipped:
        print(f"Skipped {len(skipped)} messages with signs outside the vocabulary: "
              + "; ".join(" ".join(s) for s in skipped[:5]))
    print(f"{len(sentences)} messages x {args.reps} signer combinations = {len(sentences) * args.reps} tests\n")

    use_llm = (not args.no_llm) and sv.llm_available()
    stats = cached_llm("llm_cache.json") if use_llm else None
    if not args.no_llm and not use_llm:
        print("No language-model key found in keys.txt: running without it (A only).\n")

    rng = random.Random(args.seed)
    rows = []
    for target in sentences:
        for rep in range(args.reps):
            candidates = []
            for sign in target:
                video = rng.choice(by_label[sign])
                stem = os.path.splitext(video)[0]
                with np.load(f"{args.lm_dir}/{stem}.npz") as z:
                    d = {k: z[k] for k in ("left", "right", "pose")}
                guesses = ld.classify(net, bundle, d) or [("?", 1.0)]
                candidates.append(guesses[:args.top])
            first = [c[0][0] for c in candidates]
            row = {
                "target": " ".join(target),
                "first_guesses": " ".join(first),
                "signs_right_first": sum(a == b for a, b in zip(first, target)),
                "n_signs": len(target),
                "message_right_first": first == target,
                "reachable": all(t in [g for g, _ in c] for t, c in zip(target, candidates)),
            }
            if use_llm:
                try:
                    chosen, sentence = sv.llm_choose(candidates)
                except Exception as e:
                    chosen, sentence = first, f"(failed: {e})"
                row.update(llm_signs=" ".join(chosen), sentence=sentence,
                           signs_right_llm=sum(a == b for a, b in zip(chosen, target)),
                           message_right_llm=chosen == target)
            rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv("sentence_eval.csv", index=False)
    n, total_signs = len(df), int(df["n_signs"].sum())
    print("=" * 66)
    print(f"{'':30}{'first guesses':>16}{'with LLM context':>20}")
    print(f"{'signs correct':30}{df['signs_right_first'].sum() / total_signs * 100:>15.1f}%", end="")
    print(f"{df['signs_right_llm'].sum() / total_signs * 100:>19.1f}%" if use_llm else f"{'-':>20}")
    print(f"{'whole messages correct':30}{df['message_right_first'].mean() * 100:>15.1f}%", end="")
    print(f"{df['message_right_llm'].mean() * 100:>19.1f}%" if use_llm else f"{'-':>20}")
    print("=" * 66)
    print(f"Upper limit (every right sign is among the top-{args.top}): {df['reachable'].mean() * 100:.1f}% of messages")
    if use_llm:
        fixed = int(((~df["message_right_first"]) & df["message_right_llm"]).sum())
        broken = int((df["message_right_first"] & (~df["message_right_llm"])).sum())
        print(f"Context FIXED {fixed} messages and BROKE {broken} (of {n}).   "
              f"LLM calls: {stats['calls']} new, {stats['hits']} from cache")
        shown = df[df["message_right_first"] != df["message_right_llm"]].head(8)
        if len(shown):
            print("\nExamples where context changed the result:")
            for r in shown.itertuples():
                print(f"  target: {r.target:28} first: {r.first_guesses:28} -> LLM: {r.llm_signs:28} {r.sentence}")
    print("\nSaved sentence_eval.csv (every test, for your report).")


if __name__ == "__main__":
    main()
