# Bengali Voice Clone (Colab)

Bangla zero-shot voice cloning with emotion on a free Colab T4 GPU.

Model: [BanglaBox](https://huggingface.co/EMTIAZZ/banglabox-bangladeshi-bangla-tts) — Chatterbox + Bangla LoRA, MIT.
Emotion = a separate reference clip per emotion + the `exaggeration` parameter
(`neutral 0.5`, `sad 0.35`, `angry 0.9`, `whisper 0.3`, `excited 1.1`).
Without your own clips it falls back to BanglaBox's default voice (`voices/reference_merged.wav`).

Open in Colab:
https://colab.research.google.com/github/ismail47334/bengali-voice-clone/blob/main/bengali_voice_clone.ipynb

## Run order

1. `Runtime → Change runtime type → T4 GPU`
2. Cell 1 (setup) — pins the versions, no restart needed
3. Cell 2 (download ~3 GB, once per session)
4. Cell 3–8: config → reference QC → load → generate → join → mp3 + link
5. Cell 9–10 optional: save to Drive, word timestamps

## Gotchas that are already handled in the notebook

| problem | fix |
|---|---|
| `ImportError: cannot import name 'FLAX_WEIGHTS_NAME' from 'diffusers.utils.constants'` | `diffusers==0.29.0` needs `huggingface_hub==0.25.2` (0.26+ removed the constant) |
| `module 'perth' has no attribute 'PerthImplicitWatermarker'` | the PyPI package `perth` is unrelated — install `git+https://github.com/resemble-ai/perth.git` |
| pinned versions install but Python still imports the pre-loaded Colab ones | delete `diffusers/transformers/huggingface_hub/tokenizers/peft/perth` from `sys.modules` and re-import (a "Restart session" keeps the old modules' files but resets globals) |
| `chatterbox` cached the old `perth` module object | reload `chatterbox` modules too (a fresh runtime does this for you) |
| tracebacks render inside a cross-origin `<iframe>` in Colab, so scraping the cell DOM returns nothing | cells print plain-text summaries / wrapped exceptions |
| `catbox`, `litterbox`, `0x0.st`, `bashupload`, `uguu` rejected uploads from the Colab IP | `tmpfiles.org` works; its API returns a page, the signed `/dl/` link must be parsed from the HTML |

## Verified run (2026-12-21, free T4)

- model load 24 s, 3.5 GB GPU RAM
- 3 Bengali sentences (neutral / angry / whisper) → 16.1 s of 24 kHz audio, ≈ 0.3 s of audio per 1 s of generation after warm-up
- exported at −16 LUFS, 192 kbps mp3
- output files: `voice.wav`, `voice.mp3`, `voice.srt`, `segments.json`, `voice_timing.json`

## Your own voice

Record 5 clips (3–10 s each, quiet room, normal voice, one emotion per clip), name them
`neutral / sad / angry / whisper / excited` and upload to `/content/refs/` (or
`MyDrive/voice_clone/refs/`). Cell 4 resamples to mono 24 kHz, trims silence and normalises loudness.

## Regenerating the notebook

Edit the cell strings in `build_notebook.py`, then:

```bash
python3 build_notebook.py
```
