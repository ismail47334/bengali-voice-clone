#!/usr/bin/env python3
"""Builds bengali_voice_clone.ipynb from readable cell sources."""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))

MD_TITLE = """# 🎙️ বাংলা ভয়েস ক্লোন + ইমোশন (BanglaBox)

**মডেল:** [BanglaBox](https://huggingface.co/EMTIAZZ/banglabox-bangladeshi-bangla-tts) — Chatterbox + বাংলা LoRA, **MIT লাইসেন্স**, zero-shot ক্লোনিং (৩–১০ সেকেন্ড রেফারেন্স)।

**চালানোর নিয়ম**
1. `Runtime → Change runtime type → T4 GPU` (CPU-তেও চলবে, শুধু ধীর)
2. সেলগুলো উপর থেকে নিচে চালান
3. Colab কেটে গেলে শুধু আবার চালান — যেসব সেগমেন্ট তৈরি হয়েছে সেগুলো স্কিপ হবে

**ইমোশন কীভাবে কাজ করে:** প্রতি ইমোশনের জন্য আলাদা রেফারেন্স ক্লিপ + `exaggeration` প্যারামিটার।
ক্লিপ না দিলে BanglaBox-এর ডিফল্ট ভয়েস ব্যবহার হবে।
"""

C_SETUP = """#@title 1 · Setup — GPU check + install
import os, sys, subprocess, json, re, shutil, glob, time

def sh(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)

gpu = sh(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]).stdout.strip()
print("GPU:", gpu if gpu else "⚠️  NO GPU — Runtime > Change runtime type > T4 GPU (CPU-তে ৫–১০x ধীর)")
print(sh(["python", "-V"]).stdout.strip())

%pip -q install "peft==0.17.1" "conformer==0.3.2" "s3tokenizer==0.3.0" "omegaconf==2.3.1" \\
    "einops==0.8.2" "librosa==0.11.0" "soundfile==0.13.1" "bnnumerizer" "bnunicodenormalizer" \\
    "transformers==4.46.3" "huggingface_hub[cli]"

import torch, transformers, peft
print("torch", torch.__version__, "| transformers", transformers.__version__, "| peft", peft.__version__)
print("✅ install done (যদি import error আসে: Runtime > Restart session, তারপর সেল ১ থেকে আবার)")
"""

C_DOWNLOAD = """#@title 2 · Download BanglaBox kit (~2–3 GB, প্রথমবার ২–৪ মিনিট)
from huggingface_hub import snapshot_download

KIT = "/content/banglabox"
os.makedirs(KIT, exist_ok=True)

snapshot_download(
    "EMTIAZZ/banglabox-bangladeshi-bangla-tts",
    local_dir=KIT,
    max_workers=8,
    allow_patterns=[
        "inference/*", "checkpoint/adapter/*", "checkpoint/NEW_VOCAB_SIZE.txt",
        "pretrained_models/*", "voices/*", "MANIFEST.json",
    ],
)

# infer.py expects pretrained_models / adapter / voices / NEW_VOCAB_SIZE.txt next to itself
for name, target in [("pretrained_models", "../pretrained_models"),
                     ("adapter", "../checkpoint/adapter"),
                     ("voices", "../voices")]:
    link = os.path.join(KIT, "inference", name)
    if not os.path.exists(link):
        os.symlink(target, link)

need = ["inference/infer.py", "inference/bn_norm.py", "inference/NEW_VOCAB_SIZE.txt",
        "inference/adapter/adapter_model.safetensors", "inference/pretrained_models/t3_cfg.safetensors"]
for rel in need:
    p = os.path.join(KIT, rel)
    print(("✅ " if os.path.exists(p) else "❌ ") + rel, round(os.path.getsize(p)/1e6, 1) if os.path.exists(p) else "")
print("kit size:", round(sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(KIT) for f in fs)/1e9, 2), "GB")
"""

C_CONFIG = """#@title 3 · Script + emotion map
import os, json, glob

# ---- যা বলতে চান (প্রতি লাইনে একটা বাক্য বা ছোট প্যারাগ্রাফ) ----
SCRIPT = [
    {"text": "১৯৮৫ সালের শীত। সাইবেরিয়ার এক নির্জন কারাগার, যেখানে ঠান্ডা এতটাই যে শ্বাস নিলেই বাতাস বরফ হয়ে ঝরে।", "emotion": "neutral"},
    {"text": "সে দরজা ভেঙে বেরিয়ে এলো — একা, খালি হাতে, আর চোখে একটাই প্রশ্ন।", "emotion": "angry"},
    {"text": "কিন্তু ওই রাতে ঠিক কী ঘটেছিল, সেটা আজও কেউ জানে না।", "emotion": "whisper"},
]

# ---- ইমোশন → রেফারেন্স ক্লিপ + exaggeration (০.৩ শান্ত … ১.২ নাটকীয়) ----
EMOTION = {
    "neutral": {"ref": "neutral.wav", "exaggeration": 0.50, "cfg": 0.50},
    "sad":     {"ref": "sad.wav",     "exaggeration": 0.35, "cfg": 0.50},
    "angry":   {"ref": "angry.wav",   "exaggeration": 0.90, "cfg": 0.50},
    "whisper": {"ref": "whisper.wav", "exaggeration": 0.30, "cfg": 0.55},
    "excited": {"ref": "excited.wav", "exaggeration": 1.10, "cfg": 0.45},
}

DEFAULT_REF = f"{KIT}/voices/reference_merged.wav"   # BanglaBox-এর নিজস্ব ভয়েস
OUT = "/content/out"
GAP_MS = 260          # বাক্যের মাঝে নীরবতা
BEST_OF = 1           # 2 দিলে দুবার বানিয়ে লম্বাটা রাখে (দ্বিগুণ সময়)
MAX_CHARS = 220       # এর চেয়ে বড় লাইন ভেঙে ফেলা হবে

# ---- আপনার রেফারেন্স ক্লিপ খোঁজা (Files প্যানেলে refs/ ফোল্ডার বানিয়ে আপলোড করুন) ----
CANDIDATE_DIRS = ["/content/refs", "/content/drive/MyDrive/voice_clone/refs", "/content"]

def find_refs():
    found = {}
    for d in CANDIDATE_DIRS:
        for f in glob.glob(os.path.join(d, "**", "*.wav"), recursive=True) + \\
                 glob.glob(os.path.join(d, "**", "*.m4a"), recursive=True) + \\
                 glob.glob(os.path.join(d, "**", "*.mp3"), recursive=True):
            name = os.path.splitext(os.path.basename(f))[0].lower()
            if name in EMOTION and name not in found:
                found[name] = f
    return found

REF_SRC = find_refs()
os.makedirs(OUT, exist_ok=True)
print("রেফারেন্স পাওয়া গেছে:", REF_SRC if REF_SRC else "কিছু নেই → ডিফল্ট ভয়েস ব্যবহার হবে")
print("সেগমেন্ট:", len(SCRIPT), "| মোট শব্দ:", sum(len(s["text"].split()) for s in SCRIPT))
"""

C_REFS = """#@title 4 · Reference QC (mono / 24 kHz / loudness / silence trim)
import numpy as np, soundfile as sf

REFS = {}   # emotion -> prepared wav path

def prep_ref(src, name):
    wav, sr = sf.read(src, always_2d=False)
    if getattr(wav, "ndim", 1) > 1:
        wav = wav.mean(axis=1)
    wav = wav.astype(np.float32)
    if sr != 24000:
        import librosa
        wav = librosa.resample(wav, orig_sr=sr, target_sr=24000)
    # silence trim (leading/trailing)
    n = int(24000 * 0.01)
    env = np.array([np.sqrt((wav[i:i+n]**2).mean()) for i in range(0, max(n, len(wav)-n), n)])
    idx = np.where(env > 0.01)[0]
    if len(idx):
        a, b = max(0, idx[0]*n - int(0.05*24000)), min(len(wav), (idx[-1]+1)*n + int(0.08*24000))
        wav = wav[a:b]
    # loudness to -20 dBFS RMS
    rms = float(np.sqrt((wav**2).mean()) + 1e-9)
    wav = wav * (10 ** (-20/20) / rms)
    peak = float(np.abs(wav).max() + 1e-9)
    if peak > 0.97:
        wav = wav * (0.97 / peak)
    dst = os.path.join(OUT, f"ref_{name}.wav")
    sf.write(dst, wav, 24000)
    dur = len(wav) / 24000
    flag = "✅" if 3.0 <= dur <= 15.0 else ("⚠️ ছোট" if dur < 3 else "⚠️ বড়")
    print(f"{flag} {name:8s} {dur:5.2f}s  {os.path.basename(src)}")
    return dst

for emo, path in REF_SRC.items():
    try:
        REFS[emo] = prep_ref(path, emo)
    except Exception as e:
        print("❌", emo, e)

for emo in EMOTION:
    REFS.setdefault(emo, DEFAULT_REF)
print("\\nব্যবহৃত রেফ:", {k: os.path.basename(v) for k, v in REFS.items()})
"""

C_LOAD = """#@title 5 · Load model
import os, sys, time
sys.path.insert(0, f"{KIT}/inference")
os.chdir(f"{KIT}/inference")
import infer
from infer import BanglaTTS

t0 = time.time()
tts = BanglaTTS(f"{KIT}/inference")
print(f"✅ model loaded in {time.time()-t0:.1f}s on {tts.device} | sr={tts.sr}")
print("locked GEN:", infer.GEN)
"""

C_GEN = """#@title 6 · Generate voice (resumable)
import os, json, re, time
import soundfile as sf
import infer

def split_long(text, maxlen=MAX_CHARS):
    if len(text) <= maxlen:
        return [text]
    parts = re.split(r'(?<=[।!?…])\\s+', text.strip())
    out, cur = [], ""
    for p in parts:
        if len(cur) + len(p) + 1 <= maxlen:
            cur = (cur + " " + p).strip()
        else:
            if cur: out.append(cur)
            cur = p
    if cur: out.append(cur)
    return out

SEG_DIR = os.path.join(OUT, "segments")
os.makedirs(SEG_DIR, exist_ok=True)
meta_path = os.path.join(OUT, "segments.json")
meta = json.load(open(meta_path)) if os.path.exists(meta_path) else []

# flatten SCRIPT -> speech chunks
chunks = []
for si, seg in enumerate(SCRIPT):
    emo = seg.get("emotion", "neutral")
    for part in split_long(seg["text"]):
        chunks.append({"script_index": si, "emotion": emo, "text": part})

done = {m["i"] for m in meta if os.path.exists(os.path.join(SEG_DIR, f"seg_{m['i']:03d}.wav"))}
print(f"{len(done)}/{len(chunks)} সেগমেন্ট আগেই তৈরি")

for i, ch in enumerate(chunks):
    if i in done:
        continue
    emo = ch["emotion"]
    e = EMOTION.get(emo, EMOTION["neutral"])
    infer.GEN["exaggeration"] = e["exaggeration"]
    infer.GEN["cfg_weight"] = e["cfg"]
    t0 = time.time()
    try:
        wav, sr = tts.tts(ch["text"], REFS.get(emo, DEFAULT_REF), best_of=BEST_OF)
    except Exception as ex:
        print(f"❌ seg {i} ({emo}): {ex}")
        continue
    path = os.path.join(SEG_DIR, f"seg_{i:03d}.wav")
    sf.write(path, wav, sr)
    dur = len(wav) / sr
    meta = [m for m in meta if m["i"] != i]
    meta.append({"i": i, "emotion": emo, "text": ch["text"], "dur": round(dur, 3),
                 "exaggeration": e["exaggeration"], "ref": os.path.basename(REFS.get(emo, DEFAULT_REF)),
                 "gen_sec": round(time.time()-t0, 2)})
    meta.sort(key=lambda m: m["i"])
    json.dump(meta, open(meta_path, "w"), ensure_ascii=False, indent=1)
    print(f"✅ {i:03d} {emo:8s} {dur:5.2f}s  ({time.time()-t0:.1f}s gen)  {ch['text'][:46]}…")

print(f"\\nশেষ: {len(meta)}/{len(chunks)}")
"""

C_JOIN = """#@title 7 · Join + SRT (exact timings from the TTS itself)
import numpy as np, soundfile as sf, subprocess, json

meta = sorted(json.load(open(os.path.join(OUT, "segments.json"))), key=lambda m: m["i"])
raw = os.path.join(OUT, "voice_raw.wav")
voice = os.path.join(OUT, "voice.wav")
gap = int(24000 * GAP_MS / 1000)

pieces, t, srt, entries = [], 0.0, [], []
for m in meta:
    wav, sr = sf.read(os.path.join(OUT, "segments", f"seg_{m['i']:03d}.wav"), always_2d=False)
    start, end = t, t + len(wav) / sr
    entries.append({"start": round(start, 3), "end": round(end, 3), "text": m["text"], "emotion": m["emotion"]})
    pieces.append(wav.astype(np.float32))
    pieces.append(np.zeros(gap, dtype=np.float32))
    t = end + gap / 24000

joined = np.concatenate(pieces)
sf.write(raw, joined, 24000)

# loudness normalise to -16 LUFS (YouTube-ish)
subprocess.run(["ffmpeg", "-y", "-i", raw, "-af", "loudnorm=I=-16:TP=-1.5:LRA=11",
                "-ar", "24000", "-ac", "1", voice], capture_output=True)

def ts(x):
    h, r = divmod(x, 3600); m, s = divmod(r, 60)
    return f"{int(h):02d}:{int(m):02d}:{s:06.3f}".replace(".", ",")

with open(os.path.join(OUT, "voice.srt"), "w", encoding="utf-8") as f:
    for n, e in enumerate(entries, 1):
        f.write(f"{n}\\n{ts(e['start'])} --> {ts(e['end'])}\\n{e['text']}\\n\\n")

json.dump(entries, open(os.path.join(OUT, "voice_timing.json"), "w"), ensure_ascii=False, indent=1)
print(f"✅ voice.wav  {t:.1f}s  ({t/60:.2f} min) | সেগমেন্ট {len(entries)} | voice.srt লেখা হয়েছে")
print("শব্দ/মিনিট:", round(sum(len(e['text'].split()) for e in entries) / max(t/60, 0.1)))
"""

C_EXPORT = """#@title 8 · Export MP3 + upload link (chat-এ ডাউনলোড করার জন্য)
import subprocess, os, json
mp3 = os.path.join(OUT, "voice.mp3")
subprocess.run(["ffmpeg", "-y", "-i", os.path.join(OUT, "voice.wav"), "-b:a", "192k", mp3], capture_output=True)
print("mp3:", round(os.path.getsize(mp3)/1e6, 2), "MB")

url = None
for host in ["https://catbox.moe/user/api.php", "https://0x0.st"]:
    try:
        if "catbox" in host:
            r = subprocess.run(["curl", "-s", "-m", "120", "-F", "reqtype=fileupload",
                                "-F", f"fileToUpload=@{mp3}", host], capture_output=True, text=True)
        else:
            r = subprocess.run(["curl", "-s", "-m", "120", "-F", f"file=@{mp3}", host], capture_output=True, text=True)
        out = (r.stdout or "").strip()
        if out.startswith("http"):
            url = out
            break
    except Exception as e:
        print("upload fail", host, e)

print("🔗 AUDIO_URL:", url if url else "(upload ব্যর্থ — Files প্যানেল থেকে voice.mp3 ডাউনলোড করুন)")
"""

C_DRIVE = """#@title 9 · (ঐচ্ছিক) Drive-এ সেভ
from google.colab import drive
import shutil, os
drive.mount('/content/drive')
dst = '/content/drive/MyDrive/voice_clone/out'
os.makedirs(dst, exist_ok=True)
for f in ["voice.wav", "voice.mp3", "voice.srt", "segments.json", "voice_timing.json"]:
    p = os.path.join(OUT, f)
    if os.path.exists(p):
        shutil.copy(p, dst)
print("✅ Drive:", dst)
"""

C_WORDS = """#@title 10 · (ঐচ্ছিক) Word-level timestamps — শব্দে শব্দে ক্যাপশনের জন্য
# ধীর (মডেল ডাউনলোড ~১.৫ GB) কিন্তু ক্যাপশন সিঙ্ক নিখুঁত হয়
%pip -q install faster-whisper
from faster_whisper import WhisperModel
import json, os

WHISPER_MODEL = "medium"   # বাংলার জন্য "large-v3" সবচেয়ে ভালো, কিন্তু ৩ GB
m = WhisperModel(WHISPER_MODEL, device="cuda", compute_type="int8_float16")
segs, info = m.transcribe(os.path.join(OUT, "voice.wav"), language="bn", word_timestamps=True, vad_filter=True)
words = []
for s in segs:
    for w in (s.words or []):
        words.append({"word": w.word.strip(), "start": round(w.start, 3), "end": round(w.end, 3)})
json.dump(words, open(os.path.join(OUT, "words.json"), "w"), ensure_ascii=False, indent=0)
print("✅", len(words), "words → words.json | ভাষা:", info.language, round(info.language_probability, 2))
"""

def code(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src.splitlines(True)}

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
    "cells": [md(MD_TITLE), code(C_SETUP), code(C_DOWNLOAD), code(C_CONFIG), code(C_REFS),
              code(C_LOAD), code(C_GEN), code(C_JOIN), code(C_EXPORT), code(C_DRIVE), code(C_WORDS)],
}

out = os.path.join(HERE, "bengali_voice_clone.ipynb")
with open(out, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print("wrote", out, len(nb["cells"]), "cells")
