---
license: cc-by-nc-4.0
license_name: cc-by-nc-4.0-tts-mit-g2p
base_model: mehdi-hf/pocket-tts-farsi-v2
base_model_relation: quantized
language: fa
library_name: onnx
tags:
  - persian
  - tts
  - text-to-speech
  - onnx
  - voice-cloning
  - cpu
pipeline_tag: text-to-speech
---

**English** | [فارسی](README_FA.md)

# pocket-tts-farsi-v2 — ONNX edition (no PyTorch)

An ONNX conversion of [`mehdi-hf/pocket-tts-farsi-v2`](https://huggingface.co/mehdi-hf/pocket-tts-farsi-v2) —
Persian **text-to-speech with voice cloning**, fully offline on **CPU**, with **no PyTorch dependency**.

This package is the output of the [persian_tts](https://github.com/nimaone/persian_tts) project.
The weights are a **pure format conversion** of the original model — no weights were modified.

## Why this version?

| | ONNX (this package) | Original (PyTorch) |
|---|---|---|
| Dependencies | `requirements.txt` of persian_tts: onnxruntime, numpy, scipy, soundfile, sentencepiece, fastapi, … | torch, transformers, pocket-tts |
| Install size (Windows) | ~250MB at runtime (~400MB with `requirements.txt`) | ~1.2GB |
| GPU required | No | No |
| Startup | Fast | Slower |
| Accuracy | waveform diff **7.5e-4** vs reference (inaudible) | reference |
| Speed (2.8s of audio, CPU) | 3283ms | 3423ms |

## Package contents

```
flow_lm_step.onnx (+.data)        unified FlowLM graph — three modes in one graph (voice/prompt/generation)
mimi_encoder.onnx (+.data)        reference voice -> latent
mimi_decoder_step_kv.onnx (+.data) latent -> audio (1920 samples per step)
g2p_encoder.onnx                  G2P: T5 encoder stage
g2p_decoder.onnx (+.data)         G2P: decoder (greedy loop runs host-side)
weights.npz                       host constants: LUT table, speaker_proj, normalize stats
decode_state_init.npz             initial decoder state template
manifest.json                     input/output spec for every graph
tokenizer_ph.model                phoneme tokenizer (unmodified copy from the base model repo)
normalize_fa.py                   Persian text normalizer (unmodified copy from the base model repo)
```

> `tokenizer_ph.model` and `normalize_fa.py` are unmodified copies from the base
> model repo `mehdi-hf/pocket-tts-farsi-v2`. The engine loads them from this
> package; a copy in `model/v2/` (the torch path) takes precedence when present.

## Usage

Download and run with the ONNX engine from the persian_tts project:

```bash
git clone https://github.com/nimaone/persian_tts
cd persian_tts

# Python 3.11 to 3.14 (onnxruntime has no wheels for 3.15)
python -m venv env
./env/Scripts/python.exe -m pip install -r requirements.txt

# download this package (graphs, weights, tokenizer and text normalizer, ~469MB)
./env/Scripts/python.exe -m pip install -U "huggingface_hub[cli]"
./env/Scripts/hf.exe download Nimaone/pocket-tts-farsi-v2-onnx --local-dir model/onnx
# pulled an older copy before? run the same command again — only new files are fetched

# run
./env/Scripts/python.exe scripts/tts_onnx.py "سلام، حال شما چطور است؟"
```

## License and credits

> **Important — non-commercial use only:** the original TTS model is released under
> **CC-BY-NC-4.0**, and this restriction carries over to any format conversion of it,
> including this ONNX package. Commercial use requires a license from the original author.

| Component | Original model | Author | License |
|---|---|---|---|
| Persian TTS + voice cloning | [`mehdi-hf/pocket-tts-farsi-v2`](https://huggingface.co/mehdi-hf/pocket-tts-farsi-v2) | `mallahyari` — training code/pipeline: [`mallahyari/pocket-tts`](https://github.com/mallahyari/pocket-tts) | **CC-BY-NC-4.0** |
| Persian G2P (grapheme-to-phoneme) | [`mehdi-hf/Homo-GE2PE-Persian-HF`](https://huggingface.co/mehdi-hf/Homo-GE2PE-Persian-HF) | repackaging of [`MahtaFetrat/Homo-GE2PE-Persian`](https://huggingface.co/MahtaFetrat/Homo-GE2PE-Persian) by **Elnaz Rahmati** et al. | MIT |
| Base library and architecture | [`pocket-tts`](https://pypi.org/project/pocket-tts/) | [Kyutai](https://kyutai.org) | MIT |

**This package contains a derivative of a CC-BY-NC-4.0 work** and, per the terms of that
license, is redistributed under the same license with attribution to the original author.
The G2P portion remains under MIT.

**All model credit belongs to the original authors** — this repository only provides the
format conversion (PyTorch -> ONNX) and a lightweight runtime.
