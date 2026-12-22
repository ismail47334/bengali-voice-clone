#!/usr/bin/env python3
"""Kaggle notebook v2 - venv-isolated Maya 2 Native + 5-emotion voice clone.

Pattern borrowed from maya2_kaggle_server.ipynb (the upstream Kaggle notebook):
  * isolated venv in /tmp/maya_venv  -> Kaggle's own broken torch/torchvision is never touched
  * `pip install -e ".[server]"`       -> all runtime deps resolved together
  * CUDA_VISIBLE_DEVICES=0             -> one T4 only; x2 cards caused the 14.5 GiB OOM
  * HF_HOME=/tmp/hf_cache              -> weights cached outside /kaggle/working
  * T4 sm_75 triton bf16 check + auto-patch (fuse_rope=False, attention="gather")

Every GPU step runs in a *subprocess* of that venv, so a kernel restart is never needed and
GPU memory is returned to the driver between cells. Cells hand state to the next step through
JSON files in /kaggle/working/state.

NOTE ON QUOTING: each cell is an outer r''' literal; any triple-quoted string *inside* a cell
uses r\"\"\" so the two never collide.
"""
import base64
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REFS_DIR = "/sdcard/Music/maya3/refs"
NAMES = ["neutral", "sad", "angry", "whisper", "excited"]

# Every reference clip is fed back to the model with its exact transcript.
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

MD_TITLE = """# 🎙️ বাংলা ভয়েস ক্লোন — Maya 2 Native · Kaggle (venv, এক GPU)

**মডেল:** [maya-research/maya2-native](https://huggingface.co/maya-research/maya2-native) — ২০টি বিল্ট-ইন ভয়েস, zero-shot ক্লোনিং, Apache-2.0, ২৪ kHz।

## চালানোর নিয়ম
1. **Settings ▸ Accelerator ▸ GPU T4 ×1** — P100 দেবেন না
2. **Settings ▸ Internet ▸ On**
3. সেল **0 → 1 → 2 → 3 → 4 → 5** ক্রমে চালান (~১৫ মিনিট)
4. সেল ৫ শেষে `maya3_clone_demo.mp3` → ডান পাশের **Output** প্যানেল থেকে ডাউনলোড

**কেন venv:** Kaggle-এর নিজের `torch`/`torchvision` build ভাঙা, আর সিস্টেম-পাইথনে রি-ইনস্টল করলে GPU মেমরি লিক হয়ে `CUDA out of memory` হয় (আমরা ঠিক এটাই পেয়েছি)।
**কেন এক GPU:** দুইটা T4 একসাথে দিলে PyTorch ৬ GiB রিজার্ভ করে ফেলে, ফলে ১৪.৫ GiB ব্যবহার হয়ে OOM হয়।
"""

C_CHECK = r'''#@title 0 · Environment check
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

C_SETUP = r'''#@title 1 · Clone repo + isolated venv (torch cu126 for T4, ~4 min)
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

C_PATCH = r'''#@title 2 · T4 (sm_75) triton bf16 check + auto-patch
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

C_LOAD = r'''#@title 3 · Load Maya 2 Native (downloads ~6 GB first time, ~2 min)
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

C_REFS = r'''#@title 4 · Register 5 cloned voices (neutral/sad/angry/whisper/excited)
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

C_DEMO = r'''#@title 5 · Movie-explainer demo with cloned voice + emotion tags
''' + ENV + r'''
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
TEXTS = json.load(open("/kaggle/working/state/voices.json"))["texts"]

DEMO = [
 ("neutral", "১৯৮৫ সালের শীত। সাইবেরিয়ার এক নির্জন কারাগার, যেখানে ঠান্ডা এতটাই যে শ্বাস নিলেই বাতাস বরফ হয়ে ঝরে।"),
 ("whisper", "কিন্তু ওই রাতে ঠিক কী ঘটেছিল, সেটা আজও কেউ জানে না।"),
 ("excited", "আর সত্যিটা জানলে আপনার মাথা ঘুরে যাবে!"),
 ("sad",     "কারণ যে মানুষটা বাইরে ছিল, সে আর কখনো ফিরে আসেনি।"),
 ("angry",   "তুমি আমার সব কিছু নিয়ে নিয়েছ। এখন আমি তোমার সব কিছু জ্বালিয়ে দেব।"),
]

tts = Maya3TTS.from_pretrained("maya-research/maya2-native", max_seats=1)
if VOICE in TEXTS:
    w = "/kaggle/working/refs/%s_24k.wav" % VOICE
    if not os.path.exists(w):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error",
                        "-i", "/kaggle/working/refs/%s.mp3" % VOICE,
                        "-ac", "1", "-ar", "24000", "-af", "highpass=f=60", w], check=False)
    tts.register_voice(VOICE, ref_audio=w, ref_text=TEXTS[VOICE], lang="bn")
    print("cloned voice ready:", VOICE)

pieces = []
for i, (emo, text) in enumerate(DEMO):
    tag = "" if emo == "neutral" else ("whispers" if emo == "whisper" else emo)
    prefix = ("[%s] " % tag) if tag else ""
    t0 = time.time()
    try:
        a = np.asarray(tts.generate(prefix + text, lang="bn", voice=VOICE, normalize=True),
                       dtype=np.float32).ravel()
    except Exception as e:
        print("line %d fail %s" % (i, e))
        continue
    print("line %d %-8s %.2fs audio | %.1fs gen" % (i, emo, len(a) / 24000.0, time.time() - t0))
    pieces.append(a)
    pieces.append(np.zeros(int(0.35 * 24000), dtype=np.float32))
    del a
    gc.collect()

cat = np.concatenate(pieces)
os.makedirs("/kaggle/working/out", exist_ok=True)
wav = "/kaggle/working/out/maya3_clone_demo.wav"
mp3 = "/kaggle/working/out/maya3_clone_demo.mp3"
sf.write(wav, cat, 24000)
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", wav, "-b:a", "128k", mp3], check=False)
n = len(cat) / 24000.0
print("MERGED %.1fs | mp3 %.2f MB" % (n, os.path.getsize(mp3) / 1e6))
print("FILE", mp3)
print("DEMO_DONE")
"""
code = code.replace("__VOICE__", json.dumps(voice))
rc, out = run_py(code, timeout=2400)
if "DEMO_DONE" not in out:
    raise RuntimeError("demo failed (see output above)")
print("DONE")
'''

MD_END = """## আউটপুট
`/kaggle/working/out/maya3_clone_demo.mp3` — ক্লোন করা কণ্ঠে ৫ ইমোশন-ট্যাগসহ বাংলা মুভি-এক্সপ্লেইনার ডেমো।
ডান পাশের **Output** প্যানেল → `out/` → ডাউনলোড।
"""

# --------------------------------------------------------------------------- inject references
refs_b64 = {}
for nm in NAMES:
    p = os.path.join(REFS_DIR, nm + ".mp3")
    if not os.path.exists(p):
        raise SystemExit("missing reference clip: " + p)
    refs_b64[nm] = base64.b64encode(open(p, "rb").read()).decode()
    print("embed %-8s %6d bytes" % (nm, os.path.getsize(p)))

C_REFS = C_REFS.replace("__REFS_B64__", json.dumps(refs_b64))
C_REFS = C_REFS.replace("__TEXTS__", json.dumps(TEXTS, ensure_ascii=False))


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
              code(C_REFS), code(C_DEMO), md(MD_END)],
}

out = os.path.join(HERE, "kaggle_maya3_venv_clone.ipynb")
with open(out, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print("wrote", out, len(nb["cells"]), "cells", os.path.getsize(out) // 1024, "KB")
