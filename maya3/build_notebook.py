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

C_CLONE = r'''#@title 5 · (optional) clone a voice — register 3–10 s reference + exact transcript
import os, time
# Upload your clip to /content/refs/<name>.wav (or .mp3) and edit below.
CLONES = {
    # "my_voice": {"audio": "/content/refs/neutral.wav",
    #              "text": "<exact Bengali transcript of neutral.wav>", "lang": "bn"},
}

for name, cfg in CLONES.items():
    t0 = time.time()
    tts.register_voice(name, ref_audio=cfg["audio"], ref_text=cfg["text"], lang=cfg.get("lang", "bn"))
    print("registered", name, "in %.1fs" % (time.time() - t0))
print("clones ready:", list(CLONES))
'''

C_RUN_CLONE = r'''#@title 6 · Generate with cloned voice (uses CLONES from cell 5, else falls back to Anirban)
import os, json, time
import numpy as np

voice_name = next(iter(CLONES), "Anirban")
pieces, t0 = [], time.time()
for i, text in enumerate(SCRIPT):
    t1 = time.time()
    audio = np.asarray(tts.generate(text, lang=LANG, voice=voice_name, normalize=NORMALIZE), dtype=np.float32)
    print("%s line %d  %.2fs audio  %.1fs gen" % (voice_name, i, len(audio) / 24000, time.time() - t1))
    pieces.append(audio)
joined, wav, mp3 = join_and_export(pieces, "maya3_" + voice_name.replace(" ", "_"))
url = upload_tmpfiles(mp3)
print("EXPORTED %.1fs  mp3 %.2f MB" % (len(joined) / 24000, os.path.getsize(mp3) / 1e6))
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
              code(C_RUN), code(C_CLONE), code(C_RUN_CLONE), code(C_WORDS)],
}

out = os.path.join(HERE, "maya3_bengali_voice_clone.ipynb")
with open(out, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print("wrote", out, len(nb["cells"]), "cells")
