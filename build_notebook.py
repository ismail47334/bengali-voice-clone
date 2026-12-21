#!/usr/bin/env python3
"""Builds bengali_voice_clone.ipynb from readable cell sources.

Every fix discovered while running this on Colab (2026-12) is baked in:
  * diffusers 0.29 needs huggingface_hub 0.25.x  (0.26+ removed FLAX_WEIGHTS_NAME)
  * the watermarker package "perth" must come from resemble-ai GitHub, not PyPI
  * Colab pre-imports libraries, so sys.modules must be purged instead of restarting
  * rich/traceback output renders inside a cross-origin iframe, so cells print plain text
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))

MD_TITLE = """# 🎙️ বাংলা ভয়েস ক্লোন + ইমোশন (BanglaBox)

**মডেল:** [BanglaBox](https://huggingface.co/EMTIAZZ/banglabox-bangladeshi-bangla-tts) — Chatterbox + বাংলা LoRA, **MIT লাইসেন্স**, zero-shot ক্লোনিং (৩–১০ সেকেন্ড রেফারেন্স)।

**চালানোর নিয়ম**
1. `Runtime → Change runtime type → T4 GPU`
2. সেলগুলো উপর থেকে নিচে চালান (১ নম্বর সেল নিজেই সব ভার্সন ঠিক করে নেয়, রিস্টার্ট লাগে না)
3. কেটে গেলে শুধু আবার চালান — তৈরি হওয়া সেগমেন্ট স্কিপ হবে

**ইমোশন কীভাবে কাজ করে:** প্রতি ইমোশনের জন্য আলাদা রেফারেন্স ক্লিপ + `exaggeration` প্যারামিটার।
ক্লিপ না দিলে BanglaBox-এর ডিফল্ট ভয়েস ব্যবহার হবে।

**ফলাফল:** `/content/out/voice.wav`, `voice.mp3`, `voice.srt`, `segments.json`, `voice_timing.json`
"""

C_SETUP = r'''#@title 1 · Setup — exact versions + no restart needed
import os, sys, subprocess, importlib

os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

def sh(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)

gpu = sh(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]).stdout.strip()
print("GPU:", gpu if gpu else "NO GPU - Runtime > Change runtime type > T4 GPU (CPU is 5-10x slower)")

# --- versions BanglaBox was validated with ---
# diffusers 0.29 imports FLAX_WEIGHTS_NAME from huggingface_hub.utils -> hub must be < 0.26
r = sh([sys.executable, "-m", "pip", "install", "-q",
        "huggingface_hub==0.25.2", "tokenizers==0.20.3", "transformers==4.46.3",
        "diffusers==0.29.0", "peft==0.17.1", "conformer==0.3.2", "s3tokenizer==0.3.0",
        "omegaconf==2.3.1", "einops==0.8.2", "librosa==0.11.0", "soundfile==0.13.1",
        "bnnumerizer", "bnunicodenormalizer"])
print("pip rc:", r.returncode, ((r.stderr or "").strip().splitlines() or [""])[-1][:120])

# --- the audio watermarker: GitHub package, the PyPI "perth" is a different project ---
w = sh([sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir",
        "git+https://github.com/resemble-ai/perth.git"])
print("perth rc:", w.returncode)

# --- Colab pre-imports these; dropping them applies the pinned versions in-place ---
for name in list(sys.modules):
    if name.split(".")[0] in ("diffusers", "huggingface_hub", "transformers", "tokenizers",
                              "peft", "accelerate", "safetensors", "perth"):
        del sys.modules[name]
importlib.invalidate_caches()

import torch, diffusers, transformers, huggingface_hub
print("torch", torch.__version__, "| transformers", transformers.__version__,
      "| diffusers", diffusers.__version__, "| hub", huggingface_hub.__version__,
      "| cuda", torch.cuda.is_available())
print("setup done")
'''

C_DOWNLOAD = r'''#@title 2 · Model kit (~3 GB, first run only)
from huggingface_hub import snapshot_download
import os

KIT = "/content/banglabox"
os.makedirs(KIT, exist_ok=True)

snapshot_download(
    "EMTIAZZ/banglabox-bangladeshi-bangla-tts",
    local_dir=KIT,
    max_workers=8,
    allow_patterns=[
        "inference/*", "checkpoint/adapter/*", "checkpoint/NEW_VOCAB_SIZE.txt",
        "pretrained_models/*", "voices/reference_merged.wav", "MANIFEST.json",
    ],
)

# infer.py expects pretrained_models / adapter / voices / NEW_VOCAB_SIZE.txt beside itself
for name, target in [("pretrained_models", "../pretrained_models"),
                     ("adapter", "../checkpoint/adapter"),
                     ("voices", "../voices")]:
    link = os.path.join(KIT, "inference", name)
    if not os.path.exists(link):
        os.symlink(target, link)

need = ["inference/infer.py", "inference/bn_norm.py", "inference/NEW_VOCAB_SIZE.txt",
        "inference/adapter/adapter_model.safetensors", "inference/pretrained_models/t3_cfg.safetensors",
        "inference/voices/reference_merged.wav"]
missing = [p for p in need if not os.path.exists(os.path.join(KIT, p))]
print("missing:", missing if missing else "none")
size = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(KIT) for f in fs)
print("kit size: %.2f GB" % (size / 1e9))
'''

C_CONFIG = r'''#@title 3 · Script + emotion map
import os, glob

# ---- what to say (one sentence or short paragraph per line) ----
SCRIPT = [
    {"text": "১৯৮৫ সালের শীত। সাইবেরিয়ার এক নির্জন কারাগার, যেখানে ঠান্ডা এতটাই যে শ্বাস নিলেই বাতাস বরফ হয়ে ঝরে।", "emotion": "neutral"},
    {"text": "সে দরজা ভেঙে বেরিয়ে এলো — একা, খালি হাতে, আর চোখে একটাই প্রশ্ন।", "emotion": "angry"},
    {"text": "কিন্তু ওই রাতে ঠিক কী ঘটেছিল, সেটা আজও কেউ জানে না।", "emotion": "whisper"},
]

# ---- emotion -> reference clip + exaggeration (0.3 calm ... 1.2 dramatic) ----
EMOTION = {
    "neutral": {"ref": "neutral.wav", "exaggeration": 0.50, "cfg": 0.50},
    "sad":     {"ref": "sad.wav",     "exaggeration": 0.35, "cfg": 0.50},
    "angry":   {"ref": "angry.wav",   "exaggeration": 0.90, "cfg": 0.50},
    "whisper": {"ref": "whisper.wav", "exaggeration": 0.30, "cfg": 0.55},
    "excited": {"ref": "excited.wav", "exaggeration": 1.10, "cfg": 0.45},
}

DEFAULT_REF = f"{KIT}/voices/reference_merged.wav"   # BanglaBox's own voice
OUT = "/content/out"
GAP_MS = 250          # silence between sentences
BEST_OF = 1           # 2 = generate twice, keep the longer take (2x slower)
MAX_CHARS = 220       # longer lines are split

# ---- your clips: upload neutral/sad/angry/whisper/excited .wav|.mp3|.m4a into /content/refs ----
CANDIDATE_DIRS = ["/content/refs", "/content/drive/MyDrive/voice_clone/refs", "/content"]

def find_refs():
    found = {}
    for d in CANDIDATE_DIRS:
        for ext in ("wav", "mp3", "m4a", "flac", "ogg"):
            for f in glob.glob(os.path.join(d, "**", "*." + ext), recursive=True):
                name = os.path.splitext(os.path.basename(f))[0].lower()
                if name in EMOTION and name not in found:
                    found[name] = f
    return found

REF_SRC = find_refs()
os.makedirs(OUT, exist_ok=True)
print("refs found:", REF_SRC if REF_SRC else "none -> using BanglaBox default voice")
print("segments:", len(SCRIPT), "| words:", sum(len(s["text"].split()) for s in SCRIPT))
'''

C_REFS = r'''#@title 4 · Reference QC (mono / 24 kHz / loudness / silence trim)
import numpy as np, soundfile as sf

REFS = {}

def prep_ref(src, name):
    wav, sr = sf.read(src, always_2d=False)
    if getattr(wav, "ndim", 1) > 1:
        wav = wav.mean(axis=1)
    wav = wav.astype(np.float32)
    if sr != 24000:
        import librosa
        wav = librosa.resample(wav, orig_sr=sr, target_sr=24000)
    n = int(24000 * 0.01)
    env = np.array([np.sqrt((wav[i:i + n] ** 2).mean()) for i in range(0, max(n, len(wav) - n), n)])
    idx = np.where(env > 0.01)[0]
    if len(idx):
        a = max(0, idx[0] * n - int(0.05 * 24000))
        b = min(len(wav), (idx[-1] + 1) * n + int(0.08 * 24000))
        wav = wav[a:b]
    rms = float(np.sqrt((wav ** 2).mean()) + 1e-9)
    wav = wav * (10 ** (-20 / 20) / rms)
    peak = float(np.abs(wav).max() + 1e-9)
    if peak > 0.97:
        wav = wav * (0.97 / peak)
    dst = os.path.join(OUT, f"ref_{name}.wav")
    sf.write(dst, wav, 24000)
    dur = len(wav) / 24000
    flag = "OK" if 3.0 <= dur <= 15.0 else ("SHORT" if dur < 3 else "LONG")
    print("%-5s %-8s %5.2fs  %s" % (flag, name, dur, os.path.basename(src)))
    return dst

for emo, path in REF_SRC.items():
    try:
        REFS[emo] = prep_ref(path, emo)
    except Exception as e:
        print("FAIL", emo, type(e).__name__, str(e)[:120])

for emo in EMOTION:
    REFS.setdefault(emo, DEFAULT_REF)
print("using:", {k: os.path.basename(v) for k, v in REFS.items()})
'''

C_LOAD = r'''#@title 5 · Load model (~25 s on T4)
import os, sys, time, traceback

sys.path.insert(0, f"{KIT}/inference")
os.chdir(f"{KIT}/inference")

t0 = time.time()
try:
    import infer
    from infer import BanglaTTS
    tts = BanglaTTS(f"{KIT}/inference")
    print("LOADED %.1fs  device=%s  sr=%s" % (time.time() - t0, tts.device, tts.sr))
    print("locked GEN:", infer.GEN)
except Exception as e:
    print("LOAD FAIL", type(e).__name__, "::", str(e)[:300])
    for line in traceback.format_exc().strip().splitlines()[-8:]:
        print("   ", line.strip()[:170])
'''

C_GEN = r'''#@title 6 · Generate voice (resumable)
import os, json, re, time
import soundfile as sf
import infer

def split_long(text, maxlen=MAX_CHARS):
    if len(text) <= maxlen:
        return [text]
    parts = re.split(r'(?<=[।!?…])\s+', text.strip())
    out, cur = [], ""
    for p in parts:
        if len(cur) + len(p) + 1 <= maxlen:
            cur = (cur + " " + p).strip()
        else:
            if cur:
                out.append(cur)
            cur = p
    if cur:
        out.append(cur)
    return out

SEG_DIR = os.path.join(OUT, "segments")
os.makedirs(SEG_DIR, exist_ok=True)
meta_path = os.path.join(OUT, "segments.json")
meta = json.load(open(meta_path)) if os.path.exists(meta_path) else []

chunks = []
for si, seg in enumerate(SCRIPT):
    emo = seg.get("emotion", "neutral")
    for part in split_long(seg["text"]):
        chunks.append({"script_index": si, "emotion": emo, "text": part})

done = {m["i"] for m in meta if os.path.exists(os.path.join(SEG_DIR, "seg_%03d.wav" % m["i"]))}
print("%d/%d segments already done" % (len(done), len(chunks)))

t_all = time.time()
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
        print("FAIL seg %d (%s): %s %s" % (i, emo, type(ex).__name__, str(ex)[:120]))
        continue
    path = os.path.join(SEG_DIR, "seg_%03d.wav" % i)
    sf.write(path, wav, sr)
    dur = len(wav) / sr
    meta = [m for m in meta if m["i"] != i]
    meta.append({"i": i, "emotion": emo, "text": ch["text"], "dur": round(dur, 3),
                 "exaggeration": e["exaggeration"], "ref": os.path.basename(REFS.get(emo, DEFAULT_REF)),
                 "gen_sec": round(time.time() - t0, 2)})
    meta.sort(key=lambda m: m["i"])
    json.dump(meta, open(meta_path, "w"), ensure_ascii=False, indent=1)
    print("seg %03d %-8s %5.2fs audio  %5.1fs gen  %s" % (i, emo, dur, time.time() - t0, ch["text"][:40]))

print("done: %d/%d  total %.1fs" % (len(meta), len(chunks), time.time() - t_all))
'''

C_JOIN = r'''#@title 7 · Join + SRT (exact timings from the TTS itself)
import numpy as np, soundfile as sf, subprocess, json

meta = sorted(json.load(open(os.path.join(OUT, "segments.json"))), key=lambda m: m["i"])
raw = os.path.join(OUT, "voice_raw.wav")
voice = os.path.join(OUT, "voice.wav")
gap = int(24000 * GAP_MS / 1000)

pieces, t, entries = [], 0.0, []
for m in meta:
    wav, sr = sf.read(os.path.join(OUT, "segments", "seg_%03d.wav" % m["i"]), always_2d=False)
    start, end = t, t + len(wav) / sr
    entries.append({"start": round(start, 3), "end": round(end, 3), "text": m["text"], "emotion": m["emotion"]})
    pieces.append(wav.astype(np.float32))
    pieces.append(np.zeros(gap, dtype=np.float32))
    t = end + gap / 24000

joined = np.concatenate(pieces)
sf.write(raw, joined, 24000)

# -16 LUFS, true peak -1.5 dB (YouTube-ish)
subprocess.run(["ffmpeg", "-y", "-i", raw, "-af", "loudnorm=I=-16:TP=-1.5:LRA=11",
                "-ar", "24000", "-ac", "1", voice], capture_output=True)

def ts(x):
    h, r = divmod(x, 3600)
    m, s = divmod(r, 60)
    return ("%02d:%02d:%06.3f" % (int(h), int(m), s)).replace(".", ",")

with open(os.path.join(OUT, "voice.srt"), "w", encoding="utf-8") as f:
    for n, e in enumerate(entries, 1):
        f.write("%d\n%s --> %s\n%s\n\n" % (n, ts(e["start"]), ts(e["end"]), e["text"]))

json.dump(entries, open(os.path.join(OUT, "voice_timing.json"), "w"), ensure_ascii=False, indent=1)
print("voice.wav %.1fs (%.2f min) | segments %d | voice.srt written" % (t, t / 60, len(entries)))
print("words per minute:", round(sum(len(e["text"].split()) for e in entries) / max(t / 60, 0.1)))
'''

C_EXPORT = r'''#@title 8 · MP3 + a link you can open on the phone
import subprocess, os, re

mp3 = os.path.join(OUT, "voice.mp3")
subprocess.run(["ffmpeg", "-y", "-i", os.path.join(OUT, "voice.wav"), "-b:a", "192k", mp3], capture_output=True)
print("mp3: %.2f MB" % (os.path.getsize(mp3) / 1e6))

# catbox / litterbox / 0x0 block datacenter IPs; tmpfiles.org works but hands back a page
# that carries the real (signed) download link, so it has to be parsed twice.
def upload_tmpfiles(path):
    r = subprocess.run(["curl", "-s", "-m", "300", "-F", "file=@" + path,
                        "https://tmpfiles.org/api/v1/upload"], capture_output=True, text=True)
    m = re.search(r'"(https://tmpfiles\.org/\w+/[^"]+)"', r.stdout or "")
    if not m:
        return None, (r.stdout or "")[:160]
    page = m.group(1)
    r2 = subprocess.run(["curl", "-sL", "-m", "180", page.replace("tmpfiles.org/", "tmpfiles.org/dl/")],
                        capture_output=True, text=True)
    m2 = re.search(r'(https://tmpfiles\.org/dl/[^"\'\\ ]+\.mp3)', r2.stdout or "")
    return (m2.group(1) if m2 else page), None

url, err = upload_tmpfiles(mp3)
print("AUDIO_URL:", url if url else "upload failed: %s" % err)
print("(tmpfiles keeps the file for about an hour - save it to Drive or download it)")

# direct browser download of the file into the phone/PC
try:
    from google.colab import files
    files.download(mp3)
    print("files.download triggered")
except Exception as e:
    print("download skipped:", e)
'''

C_DRIVE = r'''#@title 9 · (optional) save to Drive
from google.colab import drive
import shutil, os

drive.mount('/content/drive')
dst = '/content/drive/MyDrive/voice_clone/out'
os.makedirs(dst, exist_ok=True)
for f in ["voice.wav", "voice.mp3", "voice.srt", "segments.json", "voice_timing.json"]:
    p = os.path.join(OUT, f)
    if os.path.exists(p):
        shutil.copy(p, dst)
print("saved to", dst)
'''

C_WORDS = r'''#@title 10 · (optional) word-level timestamps for karaoke captions
%pip -q install faster-whisper
from faster_whisper import WhisperModel
import json, os

WHISPER_MODEL = "medium"   # "large-v3" is best for Bangla but ~3 GB
m = WhisperModel(WHISPER_MODEL, device="cuda", compute_type="int8_float16")
segs, info = m.transcribe(os.path.join(OUT, "voice.wav"), language="bn", word_timestamps=True, vad_filter=True)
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
    "cells": [md(MD_TITLE), code(C_SETUP), code(C_DOWNLOAD), code(C_CONFIG), code(C_REFS),
              code(C_LOAD), code(C_GEN), code(C_JOIN), code(C_EXPORT), code(C_DRIVE), code(C_WORDS)],
}

out = os.path.join(HERE, "bengali_voice_clone.ipynb")
with open(out, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print("wrote", out, len(nb["cells"]), "cells")
