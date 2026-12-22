#!/usr/bin/env python3
"""Kaggle variant of maya3_bengali_voice_clone.ipynb.

Reuses the Colab cells from build_notebook.py and adapts them:
  * paths  /content/out   -> /kaggle/working/out
           /content/refs  -> /kaggle/working/refs
  * torch  cu128 -> cu126 (Kaggle's T4 driver is older than R570)
  * reference clips embedded as base64 so no file picker is needed
  * outputs land in /kaggle/working/out -> visible in Kaggle's Output panel
"""
import base64
import glob
import importlib.util
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REFS_DIR = "/sdcard/Music/maya3/refs"
NAMES = ["neutral", "sad", "angry", "whisper", "excited"]

# importing the Colab builder also (re)writes the Colab notebook - harmless
spec = importlib.util.spec_from_file_location("bn", os.path.join(HERE, "build_notebook.py"))
bn = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bn)

MD_TITLE = """# 🎙️ বাংলা ভয়েস + ক্লোনিং — Maya 2 Native (`maya3`) · Kaggle

**মডেল:** [maya-research/maya2-native](https://huggingface.co/maya-research/maya2-native) — ১২টি ভারতীয় ভাষা + ইংরেজি, ২৪ kHz, ২০টি বিল্ট-ইন ভয়েস, zero-shot ভয়েস ক্লোনিং, **Apache-2.0**।

## চালানোর নিয়ম (একবার সেট করুন)
1. ডান পাশের **Settings ▸ Accelerator ▸ GPU T4 ×2** (বা GPU T4) সেট করুন
2. **Settings ▸ Internet ▸ On** — না হলে pip/মডেল ডাউনলোড হবে না
3. সেলগুলো উপর থেকে নিচে চালান: **0 → 1 → 2 → 3 → 4 (রেফারেন্স লেখা) → 5 (রেজিস্টার) → 6 (ক্লোন ডেমো)**
4. সেল ৬ শেষে `maya3_clone_demo.mp3` তৈরি হবে → ডান পাশের **Output** প্যানেল থেকে ডাউনলোড করুন

**ইমোশন:** আলাদা `exaggeration` নেই — ইমোশন আসে ভয়েস-পারসোনা এবং রেফারেন্স ক্লিপের টোন থেকে;
ট্যাগ (`[sad]`, `[excited]`, `[whispers]`, `[angry]`) দিয়ে লাইন-ভিত্তিক ইমোশন নিয়ন্ত্রণ হয়।
"""

C_CHECK = r'''#@title 0 · Environment check
import os, sys, subprocess, importlib.metadata as md

print("python:", sys.version.split()[0])
gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                     capture_output=True, text=True).stdout.strip()
print("gpu:", gpu or "NONE  -> Settings > Accelerator > GPU T4")
print("internet:", subprocess.run(["bash", "-lc", "curl -s -m 8 -o /dev/null -w '%{http_code}' https://pypi.org/simple/"],
                                  capture_output=True, text=True).stdout.strip(),
      "(000 = Internet OFF in Settings)")
print("kaggle dir:", os.path.isdir("/kaggle/working"))
for pkg in ["torch", "torchaudio", "transformers", "maya3", "speechbrain"]:
    try:
        print("  installed", pkg, md.version(pkg))
    except Exception:
        print("  installed", pkg, "-")
print("DONE")
'''

C_INSTALL = r'''#@title 1 · Install maya3 (torch 2.8.0 + cu126, transformers 5.6.2)
import subprocess, sys, importlib.metadata as md, os, glob, shutil, site, time

os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"


def pip(*args):
    r = subprocess.run([sys.executable, "-m", "pip", *args], capture_output=True, text=True)
    return r.returncode, (r.stderr or "")[-900:]


# Kaggle ships torchvision/torchcodec built for its own preinstalled torch; transformers
# imports torchvision lazily while loading MimiModel, so a mismatched build breaks the load
# ("operator torchvision::nms does not exist"). Purge them, then install the matching 2.8 stack.
rc, err = pip("uninstall", "-y", "-q", "torchcodec", "torchvision", "torch", "torchaudio")
print("uninstall rc:", rc)

sp = site.getsitepackages()[0]
for pat in ("torch*",):
    for p in glob.glob(os.path.join(sp, pat)):
        b = os.path.basename(p)
        if any(b.startswith(k) for k in ("torch", "torchvision", "torchaudio", "torchcodec", "torchgen")):
            try:
                shutil.rmtree(p, ignore_errors=True) if os.path.isdir(p) else os.remove(p)
                print("  removed", b)
            except Exception:
                pass

rc, err = pip("install", "-q",
              "torch==2.8.0", "torchaudio==2.8.0", "torchvision==0.23.0",
              "--index-url", "https://download.pytorch.org/whl/cu126")
print("torch install rc:", rc)
if rc:
    print(err)

rc, err = pip("install", "-q", "maya3[server] @ git+https://github.com/MayaResearch/maya2-native")
print("maya3 install rc:", rc)
if rc:
    print(err)

for pkg in ["torch", "torchaudio", "torchvision", "transformers", "tokenizers", "speechbrain", "maya3"]:
    try:
        print(" ", pkg, md.version(pkg))
    except Exception:
        print(" ", pkg, "missing")

# a subprocess is the only trustworthy check: a live kernel keeps half-imported modules
t0 = time.time()
r = subprocess.run([sys.executable, "-c",
                    "import torch;print('torch cuda', torch.cuda.is_available(), torch.version.cuda);"
                    "from transformers import MimiModel; print('MimiModel OK')"],
                   capture_output=True, text=True)
print((r.stdout or "").strip() or "FAIL")
bad = [l for l in (r.stderr or "").strip().splitlines() if l.strip()]
if bad:
    print("stderr:", bad[-1][:260])
print("check %.0fs" % (time.time() - t0))
print("next: run cell 2 (do NOT restart after this cell unless torch was already imported)")
print("DONE")
'''

C_LOAD = bn.C_LOAD.replace('print("DONE")', 'print("DONE")')

C_GEN = bn.C_GEN.replace('OUT = "/content/out"', 'OUT = "/kaggle/working/out"')

# cell 4: keep tmpfiles fallback but the mp3 already sits in /kaggle/working/out for the Output panel
C_RUN = bn.C_RUN.replace(
    'print("URL", voice, url)',
    'print("URL", voice, url)\n    print("FILE", mp3)')

C_TAGS = bn.C_TAGS.replace('OUT', 'OUT')

C_UPLOAD_HEAD = '''

# ---- embedded reference clips (base64 mp3) ----
'''
refs_b64 = {}
for nm in NAMES:
    path = os.path.join(REFS_DIR, nm + ".mp3")
    refs_b64[nm] = base64.b64encode(open(path, "rb").read()).decode()
    print("embed", nm, os.path.getsize(path), "bytes")

C_UPLOAD = (r'''#@title 5a · Write reference clips (embedded, no upload needed)
import base64, os
REFS = "/kaggle/working/refs"
os.makedirs(REFS, exist_ok=True)

REFS_B64 = globals().get("REFS_B64", None)
if not REFS_B64:
    REFS_B64 = __REFS_B64__
    globals()["REFS_B64"] = REFS_B64

for nm, b64 in REFS_B64.items():
    raw = base64.b64decode(b64)
    p = os.path.join(REFS, nm + ".mp3")
    open(p, "wb").write(raw)
    print("wrote", p, len(raw), "bytes")
print("refs:", sorted(os.listdir(REFS)))
print("DONE")
''').replace("__REFS_B64__", json.dumps(refs_b64))

C_REFS = (bn.C_REFS
          .replace('REFS = "/content/refs"', 'REFS = "/kaggle/working/refs"')
          .replace('#@title 6 · Reference clips', '#@title 5 · Reference clips'))

C_RUN_CLONE = (bn.C_RUN_CLONE
               .replace('OUT', 'OUT')
               .replace('url = upload_tmpfiles(mp3)',
                        'try:\n        url = upload_tmpfiles(mp3)\n    except Exception as e:\n        url = "upload failed: %s" % e')
               .replace('print("URL", voice_name, url)',
                        'print("URL", voice_name, url)\n    print("FILE", mp3)')
               .replace('#@title 7 · Movie-explainer demo', '#@title 6 · Movie-explainer demo'))

C_WORDS = (bn.C_WORDS
           .replace('maya3_Anirban.wav', 'maya3_clone_demo.wav')
           .replace('device="cuda"', 'device="cuda"'))

nb = {
    "nbformat": 4, "nbformat_minor": 0,
    "metadata": {
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
        "language_info": {"name": "python", "version": "3.11"},
        "accelerator": "GPU",
    },
    "cells": [bn.md(MD_TITLE),
              bn.code(C_CHECK), bn.code(C_INSTALL), bn.code(C_LOAD),
              bn.code(C_GEN), bn.code(C_RUN), bn.code(C_TAGS),
              bn.code(C_UPLOAD), bn.code(C_REFS), bn.code(C_RUN_CLONE), bn.code(C_WORDS)],
}

out = os.path.join(HERE, "kaggle_maya3_voice_clone.ipynb")
with open(out, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print("wrote", out, len(nb["cells"]), "cells", os.path.getsize(out) // 1024, "KB")
