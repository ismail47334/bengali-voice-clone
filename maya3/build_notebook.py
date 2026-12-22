#!/usr/bin/env python3
"""Builds maya3_bengali_voice_clone.ipynb (Maya 2 Native / package maya3) on free Colab T4."""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))

MD_TITLE = """# 🎙️ বাংলা ভয়েস + ক্লোনিং — Maya 2 Native (`maya3`)

**মডেল:** [maya-research/maya2-native](https://huggingface.co/maya-research/maya2-native) — ১২টি ভারতীয় ভাষা + ইংরেজি, ২৪ kHz, **২০টি বিল্ট-ইন ভয়েস**, zero-shot ভয়েস ক্লোনিং, **Apache-2.0**।
প্যাকেজ ও ক্লাসের নাম `maya3` / `Maya3TTS`।

**চালানোর নিয়ম**
1. `Runtime → Change runtime type → T4 GPU`
2. সেলগুলো উপর থেকে নিচে চালান (প্রথমবার ~৫ GB ওয়েট + ডিপেন্ডেন্সি নামবে)
3. `4 · Generate` সেলে বিল্ট-ইন ভয়েসে ৩ বাক্যের বাংলা নমুনা; `6 · Clone` সেলে নিজের রেফারেন্স দিয়ে ক্লোন

**ইমোশন:** Maya-তে আলাদা `exaggeration` নেই — ইমোশন আসে ভয়েস-পারসোনা ও রেফারেন্স ক্লিপের টোন থেকে
(দুঃখ/রাগ/ফিসফিসের জন্য আলাদা রেফারেন্স ক্লিপ দিলে সেটার ভাব কপি হয়)।
"""

C_CHECK = r'''#@title 0 · Environment check
import os, sys, subprocess, importlib.metadata as md

def sh(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)

print("python:", sys.version.split()[0])
gpu = sh(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]).stdout.strip()
print("gpu:", gpu or "NONE - Runtime > Change runtime type > T4 GPU")
for pkg in ["torch", "torchaudio", "transformers", "maya3", "speechbrain"]:
    try:
        print("  installed", pkg, md.version(pkg))
    except Exception:
        print("  installed", pkg, "-")
print("torch already imported in this kernel:", "torch" in sys.modules)
print("nvidia cuda version:", sh(["nvidia-smi"]).stdout.split("CUDA Version:")[-1].split()[0] if "CUDA Version" in sh(["nvidia-smi"]).stdout else "?")
'''

C_INSTALL = r'''#@title 1 · Install maya3 (torch 2.8.0+cu128, transformers 5.6.2)
import subprocess, sys, importlib.metadata as md, os, glob, shutil, site, time

os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"


def pip(*args):
    r = subprocess.run([sys.executable, "-m", "pip", *args], capture_output=True, text=True)
    return r.returncode, (r.stderr or "")[-800:]


# Colab ships torchvision/torchcodec built for its own preinstalled torch. transformers
# imports torchvision lazily while loading MimiModel, so a mismatched build breaks the load
# ('operator torchvision::nms does not exist' / 'partially initialized module torchvision').
# Remove both first, then let the maya3 pins pull the matching torch 2.8 stack.
rc, err = pip("uninstall", "-y", "-q", "torchcodec", "torchvision")
print("uninstall rc:", rc)
if rc:
    print(err)

sp = site.getsitepackages()[0]
for p in glob.glob(os.path.join(sp, "torchvision*")) + glob.glob(os.path.join(sp, "torchcodec*")):
    try:
        shutil.rmtree(p, ignore_errors=True) if os.path.isdir(p) else os.remove(p)
        print("  removed", os.path.basename(p))
    except Exception:
        pass

rc, err = pip("install", "-q",
              "maya3[server] @ git+https://github.com/MayaResearch/maya2-native",
              "torchvision==0.23.0",
              "--extra-index-url", "https://download.pytorch.org/whl/cu128")
print("install rc:", rc)
if rc:
    print(err)

for pkg in ["torch", "torchaudio", "torchvision", "transformers", "tokenizers", "speechbrain", "maya3"]:
    try:
        print(" ", pkg, md.version(pkg))
    except Exception:
        print(" ", pkg, "missing")

# a subprocess is the only trustworthy check: the live kernel keeps half-imported modules
t0 = time.time()
r = subprocess.run([sys.executable, "-c",
                    "from transformers import MimiModel; print('MimiModel subprocess OK')"],
                   capture_output=True, text=True)
ok = (r.stdout or "").strip()
bad = [l for l in (r.stderr or "").strip().splitlines() if l.strip()]
print(ok or ("MimiModel subprocess FAIL :: " + (bad[-1][:220] if bad else "?")), "| %.0fs" % (time.time() - t0))
print("next: Runtime > Restart session ONLY if a cell already imported torch/torchvision in this kernel")
'''

C_LOAD = r'''#@title 2 · Load Maya 2 Native (T4: ~9 GB peak, 1–2 min first time)
import os, time, traceback
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

t0 = time.time()
try:
    import torch
    from maya3 import Maya3TTS
    print("torch", torch.__version__, "| cuda", torch.cuda.is_available(),
          "| device", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
    tts = Maya3TTS.from_pretrained("maya-research/maya2-native", max_seats=1)
    print("LOADED %.1fs | cuda mem %.2f GB" % (time.time() - t0, torch.cuda.memory_allocated() / 1e9))
except Exception as e:
    print("LOAD FAIL", type(e).__name__, "::", str(e)[:400])
    for line in traceback.format_exc().strip().splitlines()[-10:]:
        print("   ", line.strip()[:180])
print("DONE")
'''

C_GEN = r'''#@title 3 · Script + voices
import os
OUT = "/content/out"
os.makedirs(OUT, exist_ok=True)

# ---- narration script (Bengali). Each entry = one subtitle / chunk ----
SCRIPT = [
    "১৯৮৫ সালের শীত। সাইবেরিয়ার এক নির্জন কারাগার, যেখানে ঠান্ডা এতটাই যে শ্বাস নিলেই বাতাস বরফ হয়ে ঝরে।",
    "সে দরজা ভেঙে বেরিয়ে এলো — একা, খালি হাতে, আর চোখে একটাই প্রশ্ন।",
    "কিন্তু ওই রাতে ঠিক কী ঘটেছিল, সেটা আজও কেউ জানে না।",
]

# ---- voices to compare (all trained on Bengali, narrator style) ----
VOICES = ["Anirban", "Vasant", "Siddhant", "Malini"]
LANG = "bn"
GAP_MS = 250
NORMALIZE = True      # numbers / dates / currency -> spoken form
print("script: %d lines, %d words" % (len(SCRIPT), sum(len(s.split()) for s in SCRIPT)))
print("voices:", VOICES)
'''

C_RUN = r'''#@title 4 · Generate samples + mp3 + download link
import os, re, time, json, subprocess
import numpy as np, soundfile as sf

def join_and_export(pieces, name):
    gap = np.zeros(int(24000 * GAP_MS / 1000), dtype=np.float32)
    parts = []
    for p in pieces:
        parts.append(p.astype(np.float32)); parts.append(gap)
    joined = np.concatenate(parts)
    raw = os.path.join(OUT, name + "_raw.wav")
    wav = os.path.join(OUT, name + ".wav")
    mp3 = os.path.join(OUT, name + ".mp3")
    sf.write(raw, joined, 24000)
    subprocess.run(["ffmpeg", "-y", "-i", raw, "-af", "loudnorm=I=-16:TP=-1.5:LRA=11",
                    "-ar", "24000", "-ac", "1", wav], capture_output=True)
    subprocess.run(["ffmpeg", "-y", "-i", wav, "-b:a", "192k", mp3], capture_output=True)
    return joined, wav, mp3

def upload_tmpfiles(path):
    r = subprocess.run(["curl", "-s", "-m", "300", "-F", "file=@" + path,
                        "https://tmpfiles.org/api/v1/upload"], capture_output=True, text=True)
    m = re.search(r'"(https://tmpfiles\.org/\w+/[^"]+)"', r.stdout or "")
    if not m:
        return None
    page = m.group(1)
    r2 = subprocess.run(["curl", "-sL", "-m", "180", page.replace("tmpfiles.org/", "tmpfiles.org/dl/")],
                        capture_output=True, text=True)
    m2 = re.search(r'(https://tmpfiles\.org/dl/[^"\'\\ ]+\.(?:mp3|wav))', r2.stdout or "")
    return m2.group(1) if m2 else page

results = {}
t_all = time.time()
for voice in VOICES:
    pieces, t_voice = [], time.time()
    try:
        for i, text in enumerate(SCRIPT):
            t0 = time.time()
            audio = tts.generate(text, lang=LANG, voice=voice, normalize=NORMALIZE)
            audio = np.asarray(audio, dtype=np.float32)
            dur = len(audio) / 24000
            print("%-9s line %d  %.2fs audio  %.1fs gen" % (voice, i, dur, time.time() - t0))
            pieces.append(audio)
    except Exception as e:
        print("GEN FAIL", voice, type(e).__name__, str(e)[:200])
        continue
    joined, wav, mp3 = join_and_export(pieces, "maya3_" + voice)
    url = upload_tmpfiles(mp3)
    results[voice] = {"dur": round(len(joined) / 24000, 2), "mp3": mp3, "url": url,
                      "gen_sec": round(time.time() - t_voice, 1)}
    print("EXPORTED %-9s %.1fs audio  mp3 %.2f MB  gen %.1fs" % (voice, len(joined) / 24000,
          os.path.getsize(mp3) / 1e6, time.time() - t_voice))
    print("URL", voice, url)
json.dump(results, open(os.path.join(OUT, "maya3_samples.json"), "w"), ensure_ascii=False, indent=1)
print("total %.1fs" % (time.time() - t_all))
print("DONE")
'''

C_TAGS = r'''#@title 5 · Tag / emotion A\B test (optional)
import os, gc, subprocess
import numpy as np, soundfile as sf

tts = globals().get("tts", None)
if tts is None:
    print("model: loading fresh (run cell 2 to reuse)")
    tts = Maya3TTS.from_pretrained("maya-research/maya2-native", max_seats=1)
else:
    print("model: reused")

TESTS = [
    ("01_plain",   "সে দরজা ভেঙে বেরিয়ে এলো একা খালি হাতে।"),
    ("02_excited", "[excited] সে দরজা ভেঙে বেরিয়ে এলো একা খালি হাতে!"),
    ("03_sad",     "[sad] সে দরজা ভেঙে বেরিয়ে এলো একা খালি হাতে।"),
    ("04_whisper", "[whispers] সে দরজা ভেঙে বেরিয়ে এলো একা খালি হাতে।"),
    ("05_angry",   "[angry] সে দরজা ভেঙে বেরিয়ে এলো একা খালি হাতে!"),
    ("06_sigh",    "[sighs] সে দরজা ভেঙে বেরিয়ে এলো একা খালি হাতে।"),
]

VOICE = "Anirban"
files = []
for name, text in TESTS:
    try:
        a = tts.generate(text, lang="bn", voice=VOICE, normalize=True)
        a = np.asarray(a, dtype=np.float32).ravel()
        p = os.path.join(OUT, name + ".wav")
        sf.write(p, a, 24000)
        rms = float(np.sqrt((a.astype(np.float64) ** 2).mean()))
        files.append((name, len(a) / 24000.0, rms, p))
        print("%-11s %5.2fs  rms %.4f" % (name, len(a) / 24000.0, rms))
        del a
        gc.collect()
    except Exception as e:
        print("%-11s FAILED %s: %s" % (name, type(e).__name__, str(e)[:90]))

gap = np.zeros(int(0.6 * 24000), dtype=np.float32)
parts = []
for name, dur, rms, p in files:
    x, _ = sf.read(p, dtype="float32")
    parts.append(x); parts.append(gap)
if parts:
    cat = np.concatenate(parts)
    w = os.path.join(OUT, "tags_all.wav")
    sf.write(w, cat, 24000)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", w,
                    "-af", "loudnorm=I=-16:TP=-1.5:LRA=11", "-ar", "48000", "-b:a", "192k",
                    os.path.join(OUT, "maya3_tags.mp3")], check=False)
    print("MERGED %.1fs -> maya3_tags.mp3" % (len(cat) / 24000.0))
print("DONE")
'''

C_UPLOAD = r'''#@title 6a · Write reference clips from base64 (self-contained, no file picker)
import base64, os
REFS = "/content/refs"
os.makedirs(REFS, exist_ok=True)

# Filled automatically: {"neutral": "<base64 mp3>", ...}
REFS_B64 = globals().get("REFS_B64", {})

for nm, b64 in REFS_B64.items():
    raw = base64.b64decode(b64)
    p = os.path.join(REFS, nm + ".mp3")
    open(p, "wb").write(raw)
    print("wrote", p, len(raw), "bytes")
print("refs:", sorted(os.listdir(REFS)))
print("DONE")
'''

C_REFS = r'''#@title 6 · Reference clips -> register cloned voices
# Put neutral / sad / angry / whisper / excited (mp3, m4a or wav) in /content/refs/
import os, glob, subprocess
import numpy as np, soundfile as sf

REFS = "/content/refs"
os.makedirs(REFS, exist_ok=True)

# exact transcripts — MUST match what was said in each clip
TEXTS = {
 "neutral": "১৯৮৫ সালের শীত। সাইবেরিয়ার এক নির্জন কারাগার, যেখানে ঠান্ডা এতটাই যে শ্বাস নিলেই বাতাস বরফ হয়ে ঝরে।",
 "sad":     "মেয়েটা ফিরে তাকাল না। শুধু একটা কথা বলল — আমাকে খুঁজো না।",
 "angry":   "তুমি আমার সব কিছু নিয়ে নিয়েছ। এখন আমি তোমার সব কিছু জ্বালিয়ে দেব।",
 "whisper": "দরজার ওপাশে কেউ দাঁড়িয়ে আছে... আর সে জানে, আমি এখানেই আছি।",
 "excited": "দুনিয়ার সবচেয়ে বড় চুরিটা ঘটেছিল ঠিক এখানেই — আর কেউ জানত না!",
}

found = {}
for f in sorted(glob.glob(os.path.join(REFS, "*"))):
    base = os.path.splitext(os.path.basename(f))[0].lower()
    if base in TEXTS and not f.endswith(".wav"):
        found[base] = f
for nm in TEXTS:
    w = os.path.join(REFS, nm + ".wav")
    if os.path.exists(w):
        found[nm] = w
print("refs found:", sorted(found))

tts = globals().get("tts", None)
if tts is None:
    print("model: loading fresh (run cell 2 to reuse)")
    tts = Maya3TTS.from_pretrained("maya-research/maya2-native", max_seats=1)
else:
    print("model: reused")

CLONES = {}
for nm, src in found.items():
    dst = os.path.join(REFS, nm + "_24k.wav")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src,
                    "-ac", "1", "-ar", "24000", "-af", "highpass=f=60", dst], check=False)
    a, sr = sf.read(dst, dtype="float32")
    rms = float(np.sqrt((a.astype(np.float64) ** 2).mean()))
    print("REF %-8s %.2fs  rms %.4f" % (nm, len(a) / sr, rms))
    if len(a) / sr < 2.5:
        print("  skip: too short")
        continue
    try:
        tts.register_voice(nm, ref_audio=dst, ref_text=TEXTS[nm], lang="bn")
        CLONES[nm] = TEXTS[nm]
        print("  REGISTERED", nm)
    except Exception as e:
        print("  REG FAIL %s %s: %s" % (nm, type(e).__name__, str(e)[:120]))
print("clones ready:", list(CLONES))
print("DONE")
'''

C_RUN_CLONE = r'''#@title 7 · Movie-explainer demo with cloned voice + emotion tags
import os, gc, time
import numpy as np

CLONE_VOICE = "neutral"          # which registered voice to speak with
USE_TAGS = True                  # prepend [emotion] tags to the text

CLONES = globals().get("CLONES", {})
voice_name = CLONE_VOICE if CLONE_VOICE in CLONES else (next(iter(CLONES), "Anirban"))
print("voice:", voice_name, "| tagged:", USE_TAGS)

# (emotion, line) — emotion is applied as a tag, voice stays the cloned one
DEMO = [
 ("neutral", "১৯৮৫ সালের শীত। সাইবেরিয়ার এক নির্জন কারাগার, যেখানে ঠান্ডা এতটাই যে শ্বাস নিলেই বাতাস বরফ হয়ে ঝরে।"),
 ("whisper", "কিন্তু ওই রাতে ঠিক কী ঘটেছিল, সেটা আজও কেউ জানে না।"),
 ("excited", "আর সত্যিটা জানলে আপনার মাথা ঘুরে যাবে!"),
 ("sad",     "কারণ যে মানুষটা বাইরে ছিল, সে আর কখনো ফিরে আসেনি।"),
 ("angry",   "তুমি আমার সব কিছু নিয়ে নিয়েছ। এখন আমি তোমার সব কিছু জ্বালিয়ে দেব।"),
]

pieces, rows, t_all = [], [], time.time()
for i, (emo, text) in enumerate(DEMO):
    t0 = time.time()
    speak = ("[%s] " % ("whispers" if emo == "whisper" else emo)) + text if USE_TAGS else text
    try:
        a = tts.generate(speak, lang=LANG, voice=voice_name, normalize=NORMALIZE)
        a = np.asarray(a, dtype=np.float32).ravel()
        pieces.append(a)
        pieces.append(np.zeros(int(0.35 * 24000), dtype=np.float32))
        rows.append((emo, len(a) / 24000.0, round(time.time() - t0, 1)))
        print("line %d %-8s %.2fs audio  %.1fs gen" % (i, emo, len(a) / 24000.0, time.time() - t0))
        del a
        gc.collect()
    except Exception as e:
        print("line %d FAILED %s: %s" % (i, type(e).__name__, str(e)[:90]))

if pieces:
    cat = np.concatenate(pieces)
    joined, wav, mp3 = join_and_export([cat], "maya3_clone_demo")
    url = upload_tmpfiles(mp3)
    print("MERGED %.1fs total  mp3 %.2f MB  gen %.1fs" % (
        len(cat) / 24000.0, os.path.getsize(mp3) / 1e6, time.time() - t_all))
    print("URL", voice_name, url)
print("DONE")
'''

C_WORDS = r'''#@title 7 · (optional) word-level timestamps for karaoke captions
%pip -q install faster-whisper
from faster_whisper import WhisperModel
import json, os
WHISPER_MODEL = "medium"
m = WhisperModel(WHISPER_MODEL, device="cuda", compute_type="int8_float16")
segs, info = m.transcribe(os.path.join(OUT, "maya3_Anirban.wav"), language="bn", word_timestamps=True, vad_filter=True)
words = []
for s in segs:
    for w in (s.words or []):
        words.append({"word": w.word.strip(), "start": round(w.start, 3), "end": round(w.end, 3)})
json.dump(words, open(os.path.join(OUT, "words.json"), "w"), ensure_ascii=False, indent=0)
print(len(words), "words -> words.json | lang:", info.language, round(info.language_probability, 2))
'''


def code(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": src.splitlines(True)}


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(True)}


nb = {
    "nbformat": 4, "nbformat_minor": 0,
    "metadata": {
        "colab": {"provenance": [], "gpuType": "T4", "toc_visible": True},
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "language_info": {"name": "python"},
        "accelerator": "GPU",
    },
    "cells": [md(MD_TITLE), code(C_CHECK), code(C_INSTALL), code(C_LOAD), code(C_GEN),
              code(C_RUN), code(C_TAGS), code(C_UPLOAD), code(C_REFS), code(C_RUN_CLONE), code(C_WORDS)],
}

out = os.path.join(HERE, "maya3_bengali_voice_clone.ipynb")
with open(out, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print("wrote", out, len(nb["cells"]), "cells")
