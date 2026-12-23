#!/usr/bin/env python3
"""Kaggle notebook: Bengali explainer narration with ONE cloned voice (neutral clip).

Design (agreed with the user):
  * only /sdcard/Music/maya3/refs/neutral.mp3 is cloned  (icl_spk, one registration)
  * every script line is spoken by that single cloned voice
  * emotion is carried by inline style tags       ([sad] [angry] [whispers] [excited])
    instead of by separate per-emotion reference clips
  * the reference clip is 9.12 s, but Maya 2 caps cloning refs at 30 s -> fine

Cells:
  0 environment check
  1 clone repo + isolated venv (cu126 for T4)
  2 T4 sm_75 triton probe + auto-patch
  3 load model + Bengali smoke
  4 register the single cloned voice (neutral only) + verify by re-cloning
  5 full narration (~8-10 min audio)
  6 merge -> 0.35 s pauses -> -14 LUFS, 44.1 kHz, 192 kbps
"""
import base64
import importlib.util
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REF_MP3 = "/sdcard/Music/maya3/refs/neutral.mp3"

VOICE = "narrator"

# transcript of neutral.mp3 (must match the recording exactly)
REF_TEXT = ("১৯৮৫ সালের শীত। সাইবেরিয়ার এক নির্জন কারাগার, "
            "যেখানে ঠান্ডা এতটাই যে শ্বাস নিলেই বাতাস বরফ হয়ে ঝরে।")

# ---- pull the script from the sibling module
spec = importlib.util.spec_from_file_location(
    "script_inception", os.path.join(HERE, "script_inception.py"))
_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(_mod)
SEGMENTS = _mod.SEGMENTS

# emotion -> inline style tag.  "neutral" gets NO tag (Maya 2 rejects [neutral]);
# it is not a style tag, so the model would just read it out loud.
TAGS = {"neutral": "", "sad": "sad", "angry": "angry",
        "whisper": "whispers", "excited": "excited"}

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

MD_TITLE = """# 🎙️ বাংলা মুভি-এক্সপ্লেইনার — Inception (একটাই ক্লোন কণ্ঠ)

**মডেল:** [maya-research/maya2-native](https://huggingface.co/maya-research/maya2-native) — zero-shot ক্লোনিং, ২৪ kHz, Apache-2.0।

**পদ্ধতি:** শুধু **`neutral.mp3`** একবার ক্লোন হয় (`icl_spk`)। ইমোশন আসে লাইনের ভেতরের স্টাইল ট্যাগ থেকে —
`[sad] [angry] [whispers] [excited]` — তাই আলাদা ইমোশন-ক্লিপ লাগে না।

## চালানোর নিয়ম
1. **Settings ▸ Accelerator ▸ GPU T4 ×2** · **Internet ▸ On**
2. সেল **1 → 2 → 3 → 4 → 5 → 6** ক্রমে চালান (~২০–২৫ মিনিট)
3. শেষে `out/narration_inception.mp3` (≈১০ মিনিট) + `out/timings.json`

প্রতিটি সেল আলাদা subprocess — GPU মেমরি ফেরত আসে, kernel restart লাগে না।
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

/tmp/maya_venv/bin/pip install -q --no-cache-dir -U pip setuptools wheel wrapt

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

C_LOAD = r'''#@title 4 · মডেল লোড + বাংলা স্মোক (~6 GB ডাউনলোড, প্রথমবার ~২ মিনিট)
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

C_VOICE = r'''#@title 5 · শুধু neutral.mp3 দিয়ে একবার ক্লোন (icl_spk) + ক্লোন পরীক্ষা
''' + ENV + r'''
os.makedirs(REFS, exist_ok=True)
os.makedirs(STATE, exist_ok=True)

REF_B64 = globals().get("REF_B64") or __REF_B64__
globals()["REF_B64"] = REF_B64
src_mp3 = os.path.join(REFS, "neutral.mp3")
if not os.path.exists(src_mp3):
    open(src_mp3, "wb").write(base64.b64decode(REF_B64))
print("ref mp3 %6d bytes" % os.path.getsize(src_mp3))

VOICE = @@VOICE@@
REF_TEXT = @@REF_TEXT@@
json.dump({"voice": VOICE, "ref_text": REF_TEXT},
          open(os.path.join(STATE, "voice.json"), "w"), ensure_ascii=False)

code = r"""
import json, os, subprocess, time
import numpy as np, soundfile as sf
from maya3 import Maya3TTS

VOICE = @@VOICE@@
REF_TEXT = @@REF_TEXT@@
REFS = "/kaggle/working/refs"
WAV24 = os.path.join(REFS, "neutral_24k.wav")

if not os.path.exists(WAV24):
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", os.path.join(REFS, "neutral.mp3"),
                        "-ac", "1", "-ar", "24000", "-af", "highpass=f=60", WAV24],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("ffmpeg ref convert failed: " + r.stderr[-400:])

a, sr = sf.read(WAV24, dtype="float32")
dur = len(a) / sr
peak = float(np.max(np.abs(a))) or 1.0
rms = float(np.sqrt(np.mean(a[:sr] ** 2)))
print("REF %.2fs @%d | peak %.3f | head-rms %.4f" % (dur, sr, peak, rms))
if dur < 3.0:
    raise RuntimeError("reference clip too short for cloning (%.2fs)" % dur)
if dur > 29.5:
    raise RuntimeError("reference clip too long (%.2fs); Maya 2 caps at 30 s" % dur)

tts = Maya3TTS.from_pretrained("maya-research/maya2-native", max_seats=1)
t0 = time.time()
tts.register_voice(VOICE, ref_audio=WAV24, ref_text=REF_TEXT, lang="bn", mode="icl_spk")
print("CLONE_REGISTERED %s in %.1fs" % (VOICE, time.time() - t0))

# --- verification: the clone must actually speak, in Bengali, with this voice
samples = [
    ("plain",  "সিনেমার ইতিহাসে এমন কিছু গল্প আছে, যা একবার দেখলে মাথা থেকে নামে না।"),
    ("excited", "[excited] কারণ এই সিনেমায় চুরি হয় স্বপ্ন, আর রোপণ করা হয় একটা পুরো আইডিয়া!"),
    ("sad",    "[sad] তার স্ত্রী আর বেঁচে নেই। আর পুলিশের চোখে খুনি হলো সে নিজেই।"),
]
durs = {}
for tag, text in samples:
    t1 = time.time()
    w = np.asarray(tts.generate(text, lang="bn", voice=VOICE, normalize=True),
                   dtype=np.float32).ravel()
    d = len(w) / 24000.0
    out_p = os.path.join(REFS, "check_%s.wav" % tag)
    sf.write(out_p, w, 24000)
    rms_w = float(np.sqrt(np.mean(w ** 2))) if len(w) else 0.0
    durs[tag] = round(d, 2)
    print("CHECK %-8s %5.2fs | peak %.3f | rms %.4f -> %s"
          % (tag, d, float(np.max(np.abs(w))) if len(w) else 0.0, rms_w, out_p))
    if d < 0.6:
        raise RuntimeError("clone produced %.2fs for %r - voice registration is broken" % (d, text[:40]))
    if rms_w < 0.005:
        print("  [warn] very quiet output for", tag)

json.dump({"voice": VOICE, "ref_dur": round(dur, 2), "checks": durs, "ok": True},
          open("/kaggle/working/state/clone.json", "w"))
print("CLONE_OK", durs)
print("VOICE_DONE")
"""

rc, out = run_py(code, timeout=1800)
if "VOICE_DONE" not in out:
    raise RuntimeError("voice clone failed (see output above)")
print("DONE")
'''

C_NARR = r'''#@title 6 · সম্পূর্ণ ন্যারেশন — Inception, ~১০ মিনিট (এক কণ্ঠ + ইমোশন ট্যাগ)
''' + ENV + r'''
os.makedirs(OUT, exist_ok=True)
SEG_DIR = os.path.join(OUT, "segments")
os.makedirs(SEG_DIR, exist_ok=True)

SEGMENTS = __SEGMENTS__
json.dump({"segments": SEGMENTS}, open(os.path.join(STATE, "script.json"), "w"), ensure_ascii=False)
print("script lines:", len(SEGMENTS), "| words:", sum(len(t.split()) for _, t in SEGMENTS))

info = json.load(open(os.path.join(STATE, "voice.json")))
VOICE = info["voice"]
print("voice:", VOICE)

code = r"""
import gc, os, time, json, subprocess
import numpy as np, soundfile as sf
from maya3 import Maya3TTS

VOICE = @@VOICE@@
TAGS = @@TAGS@@
OUT = "/kaggle/working/out"
SEG_DIR = os.path.join(OUT, "segments")
os.makedirs(SEG_DIR, exist_ok=True)

INFO = json.load(open("/kaggle/working/state/voice.json"))
REF_TEXT = INFO["ref_text"]
SCRIPT = json.load(open("/kaggle/working/state/script.json"))["segments"]
print("lines:", len(SCRIPT))

tts = Maya3TTS.from_pretrained("maya-research/maya2-native", max_seats=1)
tts.register_voice(VOICE, ref_audio="/kaggle/working/refs/neutral_24k.wav",
                   ref_text=REF_TEXT, lang="bn", mode="icl_spk")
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
    if len(a) < 24000 * 0.4:
        print("%3d SHORT %s -> %.2fs, retry once" % (i, emo, len(a) / 24000.0))
        try:
            a2 = np.asarray(tts.generate(prefix + text, lang="bn", voice=VOICE,
                                         normalize=True, seed=1234), dtype=np.float32).ravel()
            if len(a2) > len(a):
                a = a2
        except Exception as e:
            print("  retry failed:", str(e)[:100])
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
    raise SystemExit(1)
print("NARR_DONE")
"""

rc, out = run_py(code, timeout=9000)
if "NARR_DONE" not in out:
    raise RuntimeError("narration failed (see output above)")
print("DONE")
'''

C_MIX = r'''#@title 7 · মার্জ → ০.৩৫ সে বিরতি → −14 LUFS, 44.1 kHz, 192 kbps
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

def measure_lufs(path):
    import re
    err = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", path,
                          "-filter_complex", "ebur128=peak=true", "-f", "null", "-"],
                         capture_output=True, text=True).stderr
    k = err.rfind("Integrated loudness:")
    m = re.search(r"I:\s*(-?[\d.]+)\s*LUFS", err[k:] if k >= 0 else err)
    return float(m.group(1)) if m else None

raw_lufs = measure_lufs(raw)
print("RAW LUFS %.2f" % raw_lufs)
# TTS speech has a very high crest factor -> plain loudnorm lands ~-16.5.
# Gain + look-ahead limiter (iterated to hit -14.0 +/- 0.2 LUFS).
gain = max(8.0, min(28.0, (-14.0 - raw_lufs) + 12.0))
for step in range(5):
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", raw,
           "-af", "volume=%.2fdB,alimiter=limit=0.70:attack=4:release=100:level=false:latency=true" % gain,
           "-ar", "44100", "-ac", "1", "-b:a", "192k", master]
    subprocess.run(cmd, check=True)
    got = measure_lufs(master)
    print("MASTER try %d gain=%.2fdB -> %.2f LUFS" % (step + 1, gain, got))
    if got is None or abs(got + 14.0) <= 0.2:
        break
    gain = max(0.0, min(30.0, gain + (-14.0 - got) * 4.0))
json.dump({"voice": @@VOICE@@, "segments": timeline, "gap": GAP,
           "total": round(len(cat) / SR, 3)},
          open(os.path.join(OUT, "timings.json"), "w"), ensure_ascii=False, indent=1)
print("MASTER %.2f MB | %s" % (os.path.getsize(master) / 1e6, master))
print("TIMINGS /kaggle/working/out/timings.json")

chk = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", master, "-af",
                      "ebur128=peak=true", "-f", "null", "-"],
                     capture_output=True, text=True).stderr
k = chk.rfind("Summary:")
for ln in chk[k:].splitlines():
    if "I:" in ln or "Peak:" in ln or "LRA:" in ln:
        print(ln.strip())
print("MASTER_DONE")
"""
rc, out = run_py(code, timeout=1800)
if "MASTER_DONE" not in out:
    raise RuntimeError("merge/normalise failed (see output above)")
print("DONE")
'''

MD_END = """## আউটপুট
- `out/narration_inception.mp3` — সম্পূর্ণ বাংলা ন্যারেশন (এক ক্লোন কণ্ঠ, ইমোশন ট্যাগ, −14 LUFS, 44.1 kHz)
- `out/timings.json` — প্রতিটি লাইনের start/end + টেক্সট → SRT / ক্লিপ-ম্যাচ
- `out/segments/seg_XXX.wav` — আলাদা লাইন (রি-টেক বা টাইমিং ঠিক করতে)

ডান পাশের **Output** প্যানেল → `out/` → ডাউনলোড।
"""

# --------------------------------------------------------------------------- inject
if not os.path.exists(REF_MP3):
    raise SystemExit("missing reference clip: " + REF_MP3)
ref_b64 = base64.b64encode(open(REF_MP3, "rb").read()).decode()
print("embed neutral.mp3 %6d bytes" % os.path.getsize(REF_MP3))

C_VOICE = C_VOICE.replace("__REF_B64__", json.dumps(ref_b64))
C_VOICE = C_VOICE.replace("@@VOICE@@", json.dumps(VOICE))
C_VOICE = C_VOICE.replace("@@REF_TEXT@@", json.dumps(REF_TEXT, ensure_ascii=False))
C_VOICE = C_VOICE.replace("__REF_TEXT__", json.dumps(REF_TEXT, ensure_ascii=False))
C_NARR = C_NARR.replace("__SEGMENTS__", json.dumps(SEGMENTS, ensure_ascii=False))
C_NARR = C_NARR.replace("@@VOICE@@", json.dumps(VOICE))
C_NARR = C_NARR.replace("@@TAGS@@", json.dumps(TAGS))
C_MIX = C_MIX.replace("@@VOICE@@", json.dumps(VOICE))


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
              code(C_VOICE), code(C_NARR), code(C_MIX), md(MD_END)],
}

out = os.path.join(HERE, "kaggle_maya3_inception.ipynb")
with open(out, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print("wrote", out, len(nb["cells"]), "cells", os.path.getsize(out) // 1024, "KB")
