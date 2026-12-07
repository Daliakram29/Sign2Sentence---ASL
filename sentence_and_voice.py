# ============================================================
# sentence_and_voice.py   (new project: signs -> sentence -> voice)
#
# Usage (Colab or terminal):
#   !python sentence_and_voice.py ME WANT WATER
#   !python sentence_and_voice.py YOU WANT WHAT
#   !python sentence_and_voice.py WHERE BATHROOM
#
# Sentence step:  LLM if ANTHROPIC_API_KEY is set, otherwise simple rules.
# Voice step:     ElevenLabs if ELEVENLABS_API_KEY is set, otherwise gTTS
#                 (free, no key; needs: pip install gTTS), otherwise text only.
# Keys are read from environment variables, or from a local keys.txt file.
# Never paste keys into the code or share them.
# ============================================================
import hashlib
import json
import os
import sys

WH = {"WHAT", "WHERE", "WHO", "WHEN", "WHY", "HOW"}
PRONOUN = {"ME": "I", "YOU": "you", "WE": "we"}
VERBS = {"WANT": "want", "NEED": "need", "LIKE": "like", "LOVE": "love", "KNOW": "know",
         "UNDERSTAND": "understand", "EAT": "eat", "DRINK": "drink", "BUY": "buy",
         "WORK": "work", "GO": "go", "COME": "come", "SLEEP": "sleep"}
ADJ = {"SICK", "TIRED", "HAPPY", "GOOD", "BAD"}
BE = {"I": "am", "you": "are", "we": "are"}
NOUNS = {"WATER", "HOME", "SCHOOL", "BATHROOM", "PHONE", "MONEY", "FRIEND", "FAMILY"}


def get_key(name):
    """Environment variable, then a local keys.txt file (lines like NAME=value)."""
    v = os.environ.get(name)
    if v:
        return v
    try:
        here = os.path.dirname(os.path.abspath(__file__))
        with open(os.path.join(here, "keys.txt"), encoding="utf-8") as f:
            for line in f:
                if "=" in line and not line.strip().startswith("#"):
                    k, val = line.strip().split("=", 1)
                    if k.strip() == name and val.strip():
                        return val.strip().strip('"').strip("'")
    except OSError:
        pass
    return None


# ------------------------------------------------------------ sentence
def rule_sentence(signs, emotion=None):
    """Very simple fallback. Good enough for testing, not for natural English."""
    s = [x.upper() for x in signs]
    if not s:
        return ""
    wh = [x for x in s if x in WH]
    rest = [x for x in s if x not in WH]

    if wh:
        w = wh[0].lower()
        subj = next((PRONOUN[x] for x in rest if x in PRONOUN), None)
        verb = next((VERBS[x] for x in rest if x in VERBS), None)
        noun = next((x.lower() for x in rest if x in NOUNS), None)
        adj = next((x.lower() for x in rest if x in ADJ), None)
        if subj and adj:
            return f"{w.capitalize()} {BE[subj]} {subj} {adj}?"
        if subj and verb:
            return f"{w.capitalize()} do {subj} {verb}?".replace("Do I", "do I")
        if noun:
            return f"{w.capitalize()} is the {noun}?"
        return f"{w.capitalize()}?"

    words = []
    for i, x in enumerate(s):
        if x in PRONOUN:
            words.append(PRONOUN[x])
            if i + 1 < len(s) and s[i + 1] in ADJ:
                words.append(BE[PRONOUN[x]])
        elif x in VERBS:
            words.append(VERBS[x])
        elif x == "THANK-YOU":
            words.append("thank you")
        else:
            words.append(x.lower())
    text = " ".join(words)
    text = text[0].upper() + text[1:]
    return text + ("?" if emotion == "question" else ".")


def llm_available():
    return bool(get_key("ANTHROPIC_API_KEY") or get_key("OPENAI_COMPAT_KEY"))


def llm_text(prompt, max_tokens=250):
    """Ask a language model. Keys come from keys.txt (or environment variables):
         ANTHROPIC_API_KEY=...                         (model: LLM_MODEL, default claude-haiku-5-5)
       or any OpenAI-compatible service (many providers have one, some with a free tier):
         OPENAI_COMPAT_KEY=...  OPENAI_COMPAT_URL=https://.../v1  OPENAI_COMPAT_MODEL=...
    """
    import requests
    key = get_key("ANTHROPIC_API_KEY")
    if key:
        model = get_key("LLM_MODEL") or "claude-haiku-5-5"
        r = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
            json={"model": model, "max_tokens": max_tokens, "messages": [{"role": "user", "content": prompt}]},
            timeout=40,
        )
        r.raise_for_status()
        return r.json()["content"][0]["text"].strip()
    key = get_key("OPENAI_COMPAT_KEY")
    if key:
        base = (get_key("OPENAI_COMPAT_URL") or "https://api.openai.com/v1").rstrip("/")
        model = get_key("OPENAI_COMPAT_MODEL") or "gpt-4o-mini"
        r = requests.post(
            base + "/chat/completions",
            headers={"Authorization": f"Bearer {key}", "content-type": "application/json"},
            json={"model": model, "max_tokens": max_tokens, "messages": [{"role": "user", "content": prompt}]},
            timeout=40,
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()
    raise RuntimeError("No language-model key found (see keys.txt instructions).")


def llm_sentence(signs, emotion=None):
    """Signs -> one natural sentence (no re-ranking)."""
    hint = f" The signer's expression suggests: {emotion}." if emotion else ""
    prompt = (
        "Below are ASL signs (English glosses, in sign order). Turn them into ONE short, natural "
        "English sentence. Use only what the signs mean; do not add new facts. ASL grammar differs "
        "from English, so reorder and add small words (a, the, is, do) as needed. "
        f"Output only the sentence.{hint}\n\nSigns: {' '.join(signs)}"
    )
    return llm_text(prompt, 100)


def _parse_json(text):
    a, b = text.find("{"), text.rfind("}")
    if a < 0 or b < a:
        raise ValueError("no JSON in the reply")
    return json.loads(text[a:b + 1])


def llm_choose(candidates, emotion=None):
    """candidates: one list per signed word, best guess first: [[("WANT", .41), ("WHAT", .39)], ...].
    The language model picks ONE sign per position so the whole utterance makes sense, and writes the sentence.
    Returns (signs, sentence). Raises ValueError if the reply is unusable."""
    lines = [f"{i}: " + ", ".join(f"{sign} {prob * 100:.0f}%" for sign, prob in cands)
             for i, cands in enumerate(candidates, 1)]
    hint = f"\nThe signer's expression suggests: {emotion}." if emotion else ""
    prompt = (
        "You help turn American Sign Language (ASL) signs into English. A sign recognizer listened to a signed "
        "message and gave, for each signed word in order, its best guesses with confidence. The recognizer is "
        "sometimes wrong, mostly between look-alike signs (for example WANT/WHAT, ME/MY, MONEY/BUY).\n\n"
        "Task: choose exactly ONE of the listed guesses for every position so that the whole message is the most "
        "plausible, meaningful thing a person would sign. Use the confidence as evidence: keep the first guess unless "
        "another listed guess clearly makes the message make sense. Never choose a sign that is not listed. Then write "
        "ONE short, natural English sentence from the chosen signs. ASL grammar differs from English, so reorder and add "
        "small words (a, the, is, do) as needed, but do not add content that was not signed.\n"
        f"{hint}\nGuesses by position:\n" + "\n".join(lines) +
        "\n\nReply with JSON only, for example: {\"signs\": [\"ME\", \"WANT\", \"WATER\"], \"sentence\": \"I want water.\"}"
    )
    data = _parse_json(llm_text(prompt))
    signs = [str(x).strip().upper() for x in data["signs"]]
    allowed = [[sign.upper() for sign, _ in cands] for cands in candidates]
    if len(signs) != len(candidates) or any(sg not in al for sg, al in zip(signs, allowed)):
        raise ValueError("the reply chose signs that were not in the candidate lists")
    sentence = str(data["sentence"]).strip()
    if not sentence:
        raise ValueError("empty sentence")
    return signs, sentence


def build_sentence_ex(candidates, emotion=None, use_context=True):
    """Best available way to go from recognizer guesses to a sentence.
    Returns {"signs": [...], "sentence": "...", "method": "LLM+context" | "LLM" | "rules"}."""
    top1 = [cands[0][0] for cands in candidates]
    if llm_available():
        if use_context and any(len(c) > 1 for c in candidates):
            try:
                signs, sentence = llm_choose(candidates, emotion)
                return {"signs": signs, "sentence": sentence, "method": "LLM+context"}
            except Exception as e:
                print("LLM choice failed, using the first guesses instead:", e)
        try:
            return {"signs": top1, "sentence": llm_sentence(top1, emotion), "method": "LLM"}
        except Exception as e:
            print("LLM failed, using rules instead:", e)
    return {"signs": top1, "sentence": rule_sentence(top1, emotion), "method": "rules"}


def build_sentence(signs, emotion=None):
    """Simple interface used by the live demo: a list of signs -> (sentence, how it was made)."""
    r = build_sentence_ex([[(s, 1.0)] for s in signs], emotion, use_context=False)
    return r["sentence"], r["method"]


# ------------------------------------------------------------ voice
def play_audio(path):
    """Play an audio file inside the program (no player window). Falls back to the system player."""
    if not path:
        return
    try:
        os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
        import pygame
        if not pygame.mixer.get_init():
            pygame.mixer.init()
        pygame.mixer.music.load(path)
        pygame.mixer.music.play()               # plays in the background
        return
    except Exception as e:
        print("In-app audio needs:  pip install pygame   (using the system player instead).", e)
    try:
        import subprocess
        if sys.platform.startswith("win"):
            os.startfile(os.path.abspath(path))
        elif sys.platform == "darwin":
            subprocess.Popen(["afplay", path])
        else:
            subprocess.Popen(["xdg-open", path])
    except Exception as e:
        print("Could not play audio:", e, "| file:", path)


def speak(text, out_dir="audio", allow_paid=True):
    """Returns the path of an .mp3 file, or None. Caches by text so credits are not wasted."""
    if not text:
        return None
    os.makedirs(out_dir, exist_ok=True)
    key = get_key("ELEVENLABS_API_KEY") if allow_paid else None
    engine = "eleven" if key else "gtts"
    path = f"{out_dir}/{engine}_{hashlib.md5(text.encode()).hexdigest()[:12]}.mp3"
    if os.path.exists(path):
        print(f"Voice:    {engine} (reused saved audio, no credits used)")
        return path
    if not key:
        print("Note: no ELEVENLABS_API_KEY found, using the free voice. "
              "Put your key in keys.txt (see instructions).")

    if key:
        try:
            import requests
            voice = os.environ.get("ELEVEN_VOICE_ID", "JBFqnCBsd6RMkjVDRZzb")  # a premade voice
            r = requests.post(
                f"https://api.elevenlabs.io/v1/text-to-speech/{voice}",
                headers={"xi-api-key": key, "content-type": "application/json"},
                json={"text": text, "model_id": "eleven_flash_v2_5"},
                timeout=30,
            )
            r.raise_for_status()
            with open(path, "wb") as f:
                f.write(r.content)
            print("Voice:    ElevenLabs")
            return path
        except Exception as e:
            print("ElevenLabs failed, trying free voice instead:", e)
    try:
        from gtts import gTTS
        gTTS(text, lang="en").save(path.replace("eleven_", "gtts_"))
        print("Voice:    free Google voice (gTTS)")
        return path.replace("eleven_", "gtts_")
    except Exception as e:
        print("No voice available (install gTTS or set ELEVENLABS_API_KEY):", e)
        return None


if __name__ == "__main__":
    signs = sys.argv[1:] or ["ME", "WANT", "WATER"]
    sentence, how = build_sentence(signs)
    print(f"Signs:    {' '.join(signs)}")
    print(f"Sentence: {sentence}   (made by {how})")
    audio = speak(sentence)
    print("Audio:   ", audio)
    if audio:
        play_audio(audio)
        import time
        time.sleep(3)                           # keep the program alive while the sound plays