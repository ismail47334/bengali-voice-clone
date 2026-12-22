#!/usr/bin/env python3
"""Kaggle notebook: full-length Bengali movie-explainer narration (Maya 2 Native).

Differs from build_kaggle_venv_notebook.py only in the final cell(s):
  * the whole script (maya3/script_inception.py) is embedded
  * every line is generated with its emotion tag using the cloned voice
  * per-line wav + timings.json are written  -> feeds the SRT / clip-match stage
  * the master is loudness-normalised to -14 LUFS, 44.1 kHz, 192 kbps mp3

Cells:
  0 environment check
  1 clone repo + isolated venv (cu126 for T4)
  2 T4 sm_75 triton probe + auto-patch
  3 load model + Bengali smoke
  4 register the 5 cloned voices
  5 full narration  (~8-10 min audio, ~10-16 min on a T4)
"""
import base64
import importlib.util
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REFS_DIR = "/sdcard/Music/maya3/refs"
NAMES = ["neutral", "sad", "angry", "whisper", "excited"]

# ---- pull the script (and the reference transcripts) from the sibling module
spec = importlib.util.spec_from_file_location("script_inception",
                                              os.path.join(HERE, "script_inception.py"))
_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(_mod)
SEGMENTS = _mod.SEGMENTS

TEXTS = {
    "neutral": "১৯৮৫ সালের শীত। সাইবেরিয়ার এক নির্জন কারাগার, যেখানে ঠান্ডা এতটাই যে শ্বাস নিলেই বাতাস বরফ হয়ে ঝরে।",
    "sad": "মেয়েটা ফিরে তাকাল না। শুধু একটা কথা বলল — আমাকে খুঁজো না।",
    "angry": "তুমি আমার সব কিছু নিয়ে নিয়েছ। এখন আমি তোমার সব কিছু জ্বালিয়ে দেব।",
    "whisper": "দরজার ওপাশে কেউ দাঁড়িয়ে আছে... আর সে জানে, আমি এখানেই আছি।",
    "excited": "দুনিয়ার সবচেয়ে বড় চুরিটা ঘটেছিল ঠিক এখানেই — আর কেউ জানত না!",
}

# --------------------------------------------------------------------------- shared preamble
ENV = r'''
import os, sys, json, base64, subprocess

ENV = {
    "CUDA_VISIBLE_DEVICES": "0",
    "HF_HOME": "/tmp/hf_cache",
    "TRITON_CACHE_DIR": "/tmp/triton_cache",
    "PYTHONWARNINGS": "ignore",
    "HF_HUB_DISABLE_PROGRESS_BARS": "1",
    "TQDM_DISABLE": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "PYTHONPATH": "/tmp/maya3",
}
PY = "/tmp/maya_venv/bin/python"
WORK = "/kaggle/working"
STATE = os.path.join(WORK, "state")
OUT = os.path.join(WORK, "out")
REFS = os.path.join(WORK, "refs")


def run_py(code, timeout=None):
    env = os.environ.copy()
    env.update(ENV)
    p = subprocess.run([PY, "-c", code], env=env, capture_output=True, text=True, timeout=timeout)
    out = (p.stdout or "") + (p.stderr or "")
    print(out.strip()[-6000:])
    return p.returncode, out
'''

MD_TITLE = """# 🎙️ সম্পূর্ণ বাংলা মুভি-এক্সপ্লেইনার — Inception (ক্লোন কণ্ঠ + ইমোশন)

**মডেল:** [maya-research/maya2-native](https://huggingface.co/maya-research/maya2-native) — zero-shot ক্লোনিং, ২৪ kHz, Apache-2.0।

## চালানোর নিয়ম
1. **Settings ▸ Accelerator ▸ GPU T4 ×2** · **Internet ▸ On**
2. সেল **1 → 2 → 3 → 4 → 5 → 6** ক্রমে চালান (~২০ মিনিট)
3. সেল ৬ শেষে `out/narration_inception.mp3` (≈১০ মিনিট) + `out/timings.json` (SRT-এর জন্য)

**প্রতিটি সেল আলাদা subprocess** — তাই GPU মেমরি ফেরত আসে, kernel restart লাগে না।
"""

C_CHECK = r'''#@title 1 · Environment check
import os, sys, subprocess, shutil

print("python:", sys.version.split()[0])
smi = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                      "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
print("gpu:", smi or "NONE -> Settings > Accelerator > GPU T4")
print("internet:", subprocess.run(["bash", "-lc",
      "curl -s -m 8 -o /dev/null -w '%{http_code}' https://pypi.org/simple/"],
      capture_output=True, text=True).stdout.strip(), "(000 = Internet OFF)")
t, u, f = shutil.disk_usage("/kaggle/working")
print("disk /kaggle/working free: %.1f GB" % (f / 1e9))
print("ffmpeg:", shutil.which("ffmpeg") or "MISSING")
print("DONE")
'''

C_SETUP = r'''#@title 2 · Clone repo + isolated venv (torch cu126 for T4, ~4 min)
import os, subprocess

os.environ["HF_HOME"] = "/tmp/hf_cache"
os.environ["TRITON_CACHE_DIR"] = "/tmp/triton_cache"
os.environ["PYTHONWARNINGS"] = "ignore"

bash_script = r"""
set -e
mkdir -p /tmp/hf_cache /tmp/triton_cache

if [ ! -d /tmp/maya3 ]; then
    git clone -q --depth 1 https://github.com/MayaResearch/maya2-native /tmp/maya3
fi
cd /tmp/maya3

if [ ! -x /tmp/maya_venv/bin/python ]; then
    python3 -m venv /tmp/maya_venv || { pip install -q virtualenv && python3 -m virtualenv -q /tmp/maya_venv; }
fi

/tmp/maya_venv/bin/pip install -q --no-cache-dir -U pip setuptools wheel

# Kaggle's T4 driver predates R570, so cu126 (cu128 needs a newer driver)
PYTHONWARNINGS=ignore /tmp/maya_venv/bin/pip install -q --no-cache-dir \
    -e ".[server]" --extra-index-url https://download.pytorch.org/whl/cu126

PYTHONWARNINGS=ignore /tmp/maya_venv/bin/python -c "
import torch, transformers, speechbrain, maya3
print('torch:', torch.__version__, '| cuda:', torch.version.cuda, '| avail:', torch.cuda.is_available())
print('device:', torch.cuda.get_device_name(0), '| cap:', torch.cuda.get_device_capability(0))
print('transformers:', transformers.__version__, '| speechbrain:', speechbrain.__version__)
print('READY')
"
"""

proc = subprocess.run(["bash", "-lc", bash_script], stdout=subprocess.PIPE,
                      stderr=subprocess.STDOUT, text=True, timeout=1800)
print(proc.stdout.strip()[-5000:])
if proc.returncode != 0:
    raise RuntimeError("setup failed rc=%d" % proc.returncode)
print("DONE")
'''

C_PATCH = r'''#@title 3 · T4 (sm_75) triton bf16 check + auto-patch
import os, subprocess

PY = "/tmp/maya_venv/bin/python"
env = os.environ.copy()
env["PYTHONWARNINGS"] = "ignore"
env["CUDA_VISIBLE_DEVICES"] = "0"
env["PYTHONPATH"] = "/tmp/maya3"

check = r"""
import pathlib, torch, triton, triton.language as tl
print("GPU:", torch.cuda.get_device_name(0), "cap:", torch.cuda.get_device_capability(0))
a = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16)
_ = a @ a
torch.cuda.synchronize()
print("PyTorch bf16 matmul: OK")

ok = False
try:
    @triton.jit
    def _t(X, Y, N: tl.constexpr):
        i = tl.arange(0, N)
        tl.store(Y + i, tl.load(X + i).to(tl.float32).to(tl.bfloat16))
    x = torch.randn(128, device="cuda", dtype=torch.bfloat16)
    y = torch.empty_like(x)
    _t[(1,)](x, y, N=128)
    torch.cuda.synchronize()
    ok = True
    print("Triton tl.bfloat16: OK")
except Exception as e:
    print("Triton tl.bfloat16 skipped:", type(e).__name__)

p = pathlib.Path("/tmp/maya3/maya3/engine.py")
src = p.read_text()
if not ok and "fuse_rope: bool = False" not in src:
    src = src.replace("fuse_rope: bool = True", "fuse_rope: bool = False")
    src = src.replace('attention="triton"', 'attention="gather"')
    p.write_text(src)
    print("PATCHED engine.py -> fuse_rope=False, attention='gather'")
else:
    print("no patch needed")
print("PATCH_DONE")
"""

p = subprocess.run([PY, "-c", check], env=env, capture_output=True, text=True)
print(((p.stdout or "") + (p.stderr or "")).strip()[-3000:])
if p.returncode != 0:
    raise RuntimeError("t4 check failed")
print("DONE")
'''

C_LOAD = r'''#@title 4 · Load Maya 2 Native (downloads ~6 GB first time, ~2 min)
''' + ENV + r'''
os.makedirs(OUT, exist_ok=True)
os.makedirs(STATE, exist_ok=True)
os.makedirs(REFS, exist_ok=True)

code = r"""
import time, torch
from maya3 import Maya3TTS
t0 = time.time()
tts = Maya3TTS.from_pretrained("maya-research/maya2-native", max_seats=1)
print("LOADED %.1fs | cuda %.2f GB" % (time.time() - t0, torch.cuda.memory_allocated() / 1e9))
wav = tts.generate("হ্যালো বন্ধুরা! আজকের গল্পটা অনেক বড়।", lang="bn", voice="Anirban", normalize=True)
print("SMOKE %.2fs" % (len(wav) / 24000))
print("LOAD_DONE")
"""
rc, out = run_py(code, timeout=1800)
if "LOAD_DONE" not in out:
    raise RuntimeError("model load failed (see output above)")
print("DONE")
'''

C_REFS = r'''#@title 5 · Register 5 cloned voices (neutral/sad/angry/whisper/excited)
''' + ENV + r'''
os.makedirs(REFS, exist_ok=True)
os.makedirs(STATE, exist_ok=True)

REFS_B64 = globals().get("REFS_B64") or __REFS_B64__
globals()["REFS_B64"] = REFS_B64
for nm, b64 in REFS_B64.items():
    p = os.path.join(REFS, nm + ".mp3")
    if not os.path.exists(p):
        open(p, "wb").write(base64.b64decode(b64))

# transcripts live in the kernel too, so a fresh process / restarted kernel can reuse them
TEXTS = __TEXTS__
json.dump({"texts": TEXTS}, open(os.path.join(STATE, "voices.json"), "w"), ensure_ascii=False)
for nm in REFS_B64:
    print("ref %-8s %6d bytes" % (nm, os.path.getsize(os.path.join(REFS, nm + ".mp3"))))

code = r"""
import json, os, subprocess
import numpy as np, soundfile as sf
from maya3 import Maya3TTS

REFS = "/kaggle/working/refs"
TEXTS = __TEXTS__

tts = Maya3TTS.from_pretrained("maya-research/maya2-native", max_seats=1)
ok = []
for nm, txt in TEXTS.items():
    src = os.path.join(REFS, nm + ".mp3")
    dst = os.path.join(REFS, nm + "_24k.wav")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-ac", "1",
                    "-ar", "24000", "-af", "highpass=f=60", dst], check=False)
    a, sr = sf.read(dst, dtype="float32")
    print("REF %-8s %.2fs" % (nm, len(a) / sr))
    try:
        tts.register_voice(nm, ref_audio=dst, ref_text=txt, lang="bn")
        ok.append(nm)
        print("  REGISTERED", nm)
    except Exception as e:
        print("  FAIL", nm, type(e).__name__, str(e)[:140])
json.dump(sorted(ok), open("/kaggle/working/state/clones.json", "w"))
print("CLONES", sorted(ok))
print("REF_DONE")
"""
rc, out = run_py(code, timeout=1800)
if "REF_DONE" not in out:
    raise RuntimeError("register failed (see output above)")
print("DONE")
'''

C_NARR = r'''#@title 6 · Full narration: Inception ~10 min (ক্লোন কণ্ঠ, ৫ ইমোশন, −14 LUFS)
''' + ENV + r'''
os.makedirs(OUT, exist_ok=True)
SEG_DIR = os.path.join(OUT, "segments")
os.makedirs(SEG_DIR, exist_ok=True)

SEGMENTS = __SEGMENTS__
json.dump({"segments": SEGMENTS}, open(os.path.join(STATE, "script.json"), "w"), ensure_ascii=False)
print("script lines:", len(SEGMENTS), "| words:", sum(len(t.split()) for _, t in SEGMENTS))

voice = "neutral"
p = os.path.join(STATE, "clones.json")
clones = json.load(open(p)) if os.path.exists(p) else []
if voice not in clones:
    voice = clones[0] if clones else "Anirban"
print("voice:", voice, "| available:", clones)

code = r"""
import gc, os, time, json, subprocess
import numpy as np, soundfile as sf
from maya3 import Maya3TTS

VOICE = __VOICE__
OUT = "/kaggle/working/out"
SEG_DIR = os.path.join(OUT, "segments")
os.makedirs(SEG_DIR, exist_ok=True)

TEXTS = json.load(open("/kaggle/working/state/voices.json"))["texts"]
SCRIPT = json.load(open("/kaggle/working/state/script.json"))["segments"]
print("lines:", len(SCRIPT))

TAGS = {"neutral": "", "sad": "sad", "angry": "angry", "whisper": "whispers", "excited": "excited"}

tts = Maya3TTS.from_pretrained("maya-research/maya2-native", max_seats=1)
if VOICE in TEXTS:
    w = "/kaggle/working/refs/%s_24k.wav" % VOICE
    if not os.path.exists(w):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error",
                        "-i", "/kaggle/working/refs/%s.mp3" % VOICE,
                        "-ac", "1", "-ar", "24000", "-af", "highpass=f=60", w], check=False)
    tts.register_voice(VOICE, ref_audio=w, ref_text=TEXTS[VOICE], lang="bn")
    print("cloned voice ready:", VOICE)

lines, fails = [], []
t_start = time.time()
for i, (emo, text) in enumerate(SCRIPT):
    fp = os.path.join(SEG_DIR, "seg_%03d.wav" % i)
    if os.path.exists(fp):
        a, _ = sf.read(fp, dtype="float32")
        lines.append({"i": i, "emo": emo, "text": text, "file": fp,
                      "dur": len(a) / 24000.0, "cached": True})
        print("%3d/%d cached  %-8s %5.1fs" % (i + 1, len(SCRIPT), emo, len(a) / 24000.0))
        continue
    tag = TAGS.get(emo, "")
    prefix = ("[%s] " % tag) if tag else ""
    t0 = time.time()
    try:
        a = np.asarray(tts.generate(prefix + text, lang="bn", voice=VOICE, normalize=True),
                       dtype=np.float32).ravel()
    except Exception as e:
        print("%3d FAIL %s -> %s" % (i, emo, str(e)[:120]))
        fails.append(i)
        continue
    sf.write(fp, a, 24000)
    dur = len(a) / 24000.0
    lines.append({"i": i, "emo": emo, "text": text, "file": fp, "dur": dur, "cached": False})
    print("%3d/%d %-8s %5.1fs | gen %.1fs" % (i + 1, len(SCRIPT), emo, dur, time.time() - t0))
    del a
    gc.collect()

json.dump(lines, open("/kaggle/working/state/lines.json", "w"), ensure_ascii=False)
total = sum(l["dur"] for l in lines)
print("GENERATED %d/%d lines | %.1fs audio | %.1f min elapsed"
      % (len(lines), len(SCRIPT), total, (time.time() - t_start) / 60.0))
if fails:
    print("FAILED LINES:", fails)
print("NARR_DONE")
"""
code = code.replace("__VOICE__", json.dumps(voice))
rc, out = run_py(code, timeout=7200)
if "NARR_DONE" not in out:
    raise RuntimeError("narration failed (see output above)")
print("DONE")
'''

C_MIX = r'''#@title 7 · Merge → 0.35s pauses → −14 LUFS, 44.1 kHz, 192 kbps
''' + ENV + r'''
code = r"""
import json, os, subprocess
import numpy as np, soundfile as sf

OUT = "/kaggle/working/out"
SR = 24000
GAP = 0.35
lines = json.load(open("/kaggle/working/state/lines.json"))
print("lines:", len(lines))

pieces, timeline, t = [], [], 0.0
for l in lines:
    a, _ = sf.read(l["file"], dtype="float32")
    if a.ndim > 1:
        a = a.mean(axis=1)
    pieces.append(a)
    timeline.append({"i": l["i"], "emo": l["emo"], "start": round(t, 3),
                     "end": round(t + len(a) / SR, 3), "text": l["text"]})
    t += len(a) / SR
    pieces.append(np.zeros(int(GAP * SR), dtype=np.float32))
    t += GAP

cat = np.concatenate(pieces) if pieces else np.zeros(SR // 2, dtype=np.float32)
raw = os.path.join(OUT, "narration_raw.wav")
sf.write(raw, cat, SR)
print("RAW %.1fs (%.1f min)" % (len(cat) / SR, len(cat) / SR / 60))

master = os.path.join(OUT, "narration_inception.mp3")
# EBU R128 loudnorm -> -14 LUFS integrated, true peak -1.5 dBTP, then 44.1 kHz resample
cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", raw,
       "-af", "loudnorm=I=-14:TP=-1.5:LRA=11",
       "-ar", "44100", "-ac", "1", "-b:a", "192k", master]
subprocess.run(cmd, check=False)
json.dump({"voice": __VOICE__, "segments": timeline, "gap": GAP,
           "total": round(len(cat) / SR, 3)},
          open(os.path.join(OUT, "timings.json"), "w"), ensure_ascii=False, indent=1)
print("MASTER %.2f MB | %s" % (os.path.getsize(master) / 1e6, master))
print("TIMINGS /kaggle/working/out/timings.json")

# verify loudness
chk = subprocess.run(["ffmpeg", "-hide_banner", "-i", master, "-af",
                      "ebur128=peak=true", "-f", "null", "-"],
                     capture_output=True, text=True).stderr
for ln in chk.splitlines():
    if "I:" in ln and "LUFS" in ln:
        print(ln.strip())
print("MASTER_DONE")
"""
code = code.replace("__VOICE__", json.dumps(voice))
rc, out = run_py(code, timeout=1800)
if "MASTER_DONE" not in out:
    raise RuntimeError("merge/normalise failed (see output above)")
print("DONE")
'''

MD_END = """## আউটপুট
- `out/narration_inception.mp3` — সম্পূর্ণ বাংলা নেরেশন (ইমোশন সহ, −14 LUFS, 44.1 kHz)
- `out/timings.json` — প্রতিটি লাইনের start/end + টেক্সট → এরপর SRT / ক্লিপ-ম্যাচ
- `out/segments/seg_XXX.wav` — আলাদা লাইন (রি-টেক বা সাবটাইটেল টাইমিং ঠিক করতে)

ডান পাশের **Output** প্যানেল → `out/` → ডাউনলোড।
"""

# --------------------------------------------------------------------------- inject
refs_b64 = {}
for nm in NAMES:
    p = os.path.join(REFS_DIR, nm + ".mp3")
    if not os.path.exists(p):
        raise SystemExit("missing reference clip: " + p)
    refs_b64[nm] = base64.b64encode(open(p, "rb").read()).decode()
    print("embed %-8s %6d bytes" % (nm, os.path.getsize(p)))

C_REFS = C_REFS.replace("__REFS_B64__", json.dumps(refs_b64))
C_REFS = C_REFS.replace("__TEXTS__", json.dumps(TEXTS, ensure_ascii=False))
C_NARR = C_NARR.replace("__SEGMENTS__", json.dumps(SEGMENTS, ensure_ascii=False))


def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": src.splitlines(keepends=True)}


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


nb = {
    "nbformat": 4, "nbformat_minor": 0,
    "metadata": {
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
        "language_info": {"name": "python", "version": "3.11"},
        "accelerator": "GPU",
    },
    "cells": [md(MD_TITLE),
              code(C_CHECK), code(C_SETUP), code(C_PATCH), code(C_LOAD),
              code(C_REFS), code(C_NARR), code(C_MIX), md(MD_END)],
}

out = os.path.join(HERE, "kaggle_maya3_full_narration.ipynb")
with open(out, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print("wrote", out, len(nb["cells"]), "cells", os.path.getsize(out) // 1024, "KB")
